"""A reader transfer cannot end a Claude request that is still running."""

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from telegram_bot.core.services import tail_runner
from telegram_bot.core.services.claude import StreamEvent


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["prompt", "tool", "terminal"])
async def test_handoff_preserves_pending_claude_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    monkeypatch.setattr(tail_runner, "POLL_INTERVAL", 0.005)
    monkeypatch.setattr(tail_runner, "CLAUDE_TERMINAL_SETTLE_SEC", 0.02)
    path = tmp_path / "session.jsonl"
    state = SimpleNamespace(provider="claude", session_id="s", session_name="topic", offset=0)
    handoff = asyncio.Event()
    cancel = asyncio.Event()
    published: list[tuple[str, str, str | None]] = []

    def append(role: str, content: object, reason: str | None = None) -> None:
        row = {
            "sessionId": "s",
            "uuid": "u" if role == "user" else "a",
            "type": role,
            "message": {"role": role, "content": content, "stop_reason": reason},
        }
        with path.open("a") as out:
            out.write(json.dumps(row) + "\n")

    def publish(event: StreamEvent) -> bool:
        if event.type == "turn_start" and not handoff.is_set():
            # Runtime lookup initially lost the race. Ownership becomes
            # visible before the old reader finishes draining its queue.
            handoff.set()
            return False
        if event.type in {"result_message", "turn_end"}:
            published.append((event.type, event.content, event.turn_id))
        if event.type == "turn_end":
            cancel.set()
        return True

    async def read(signal: asyncio.Event) -> None:
        reader = tail_runner.TailRunner(
            channel_key=(-1001, 42),
            state=state,
            output_path=path,
            on_event=publish,
            cancel_event=cancel,
            save_state=lambda: None,
            tmux_alive=lambda _: True,
            existence_deadline=time.monotonic() + 2,
            handoff_event=signal,
        )
        await asyncio.wait_for(reader.run(), timeout=2)

    append("user", "question")
    if phase == "tool":
        append("assistant", [{"type": "tool_use", "name": "Read"}], "tool_use")
    answer = [{"type": "text", "text": "answer"}]
    if phase == "terminal":
        append("assistant", answer, "end_turn")
    await read(handoff)
    assert not published
    assert state.offset == 0
    if phase != "terminal":
        append("assistant", answer, "end_turn")
    await read(asyncio.Event())
    assert published == [("result_message", "answer", "claude:s:u"), ("turn_end", "", "claude:s:u")]


def test_empty_fragment_needs_matching_native_completion() -> None:
    parser = tail_runner.ClaudeTranscriptParser()
    parser.parse(
        json.dumps({"type": "user", "uuid": "u", "sessionId": "s", "message": {"content": "hi"}})
    )
    part = {
        "type": "assistant",
        "uuid": "a",
        "parentUuid": "u",
        "sessionId": "s",
        "message": {"content": [{"type": "thinking"}], "stop_reason": "end_turn"},
    }
    assert not parser.parse(json.dumps(part))[0]
    assert parser.has_unfinished_completion
    end = {"type": "system", "subtype": "turn_duration", "sessionId": "s", "parentUuid": "foreign"}
    assert not parser.parse(json.dumps(end))[0]
    events, _ = parser.parse(json.dumps({**end, "parentUuid": "a"}))
    assert [(e.type, e.turn_id) for e in events] == [
        ("result_message", "claude:s:u"),
        ("turn_end", "claude:s:u"),
    ]
    assert not parser.parse(json.dumps({**end, "parentUuid": "a"}))[0]
