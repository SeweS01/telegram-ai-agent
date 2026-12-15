"""Regression cases for managed transcript progress and recovery."""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from telegram_bot.core.services.claude import StreamEvent
from telegram_bot.core.services.runtime_dispatch import ChannelInputResult
from telegram_bot.core.services.tail_runner import TailRunner
from telegram_bot.core.services.tmux_manager import TmuxManager, TmuxSessionState
from telegram_bot.core.services.tmux_state import parse_state_entry

KEY = (-1001, 42)


def receipt(turn="current", input_id="input"):
    return ChannelInputResult(
        "binding", input_id, "RUNNING", "ENTER_SENT", input_id, provider_turn_id=turn
    )


def managed(tmp_path):
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="test",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=KEY[0],
        runner_version="codex-tui-v1",
        provider="codex",
    )
    prior = manager._runtime_receipt_payload(receipt("old", "previous"))
    prior.update(ambiguous_event_keys=["uncertain"], delivery_uncertain=True)
    state.runtime_receipts = [prior, manager._runtime_receipt_payload(receipt())]
    manager._sessions[KEY] = state
    manager.wire_runtime_dispatch_guard(SimpleNamespace(manages=lambda key: True))
    return manager, state


def records(*messages):
    def row(kind, **fields):
        return json.dumps(dict(type=kind, payload=fields))

    return [
        row("turn_context", turn_id="foreign"),
        row("event_msg", type="agent_message", message="private"),
        row("event_msg", type="task_complete", turn_id="foreign"),
        row("turn_context", turn_id="current"),
        row("response_item", type="function_call", name="read", arguments="{}"),
        *(row("event_msg", type="agent_message", message=m, phase="commentary") for m in messages),
    ]


def transcript(lines):
    return "".join(line + "\n" for line in lines).encode()


async def deliver(manager, state, lines, publish):
    path = Path(state.session_dir) / "test.jsonl"
    path.write_bytes(transcript(lines))
    runner = TailRunner(
        channel_key=KEY,
        state=state,
        output_path=path,
        on_event=lambda event: manager._runtime_owned_event(KEY, event, publish),
        cancel_event=asyncio.Event(),
        save_state=lambda: None,
        tmux_alive=lambda _: True,
        existence_deadline=0,
    )
    runner._rehydrate_parser()
    await runner._process_lines(runner._read_new_lines())
    runner._event_queue.put_nowait(None)
    await runner._sender_loop()


@pytest.mark.asyncio
async def test_exact_foreign_turn_skipped_without_pinning_or_exposing_output(tmp_path):
    manager, state = managed(tmp_path)
    publish = AsyncMock(return_value=True)
    lines = records("first")
    await deliver(manager, state, lines, publish)
    assert state.offset == len(transcript(lines))
    assert all(call.args[0].turn_id == "current" for call in publish.await_args_list)
    assert state.runtime_receipts[0]["ambiguous_event_keys"] == ["uncertain"]


@pytest.mark.asyncio
async def test_only_new_progress_after_pinned_replay_and_reload(tmp_path):
    manager, state = managed(tmp_path)
    state.runtime_receipts.append(manager._runtime_receipt_payload(receipt(None, "pending")))
    publish = AsyncMock(return_value=True)
    lines = records("first", "same")
    await deliver(manager, state, lines, publish)
    assert state.offset == 0
    restored = parse_state_entry(json.loads(json.dumps(asdict(state)))).state
    manager._sessions[KEY] = restored
    restored.runtime_receipts[-1]["provider_turn_id"] = "other"
    await deliver(manager, restored, records("first", "same", "same", "new"), publish)
    events = [c.args[0] for c in publish.await_args_list]
    assert [e.content for e in events if e.type == "text"] == ["first", "same", "same", "new"]
    assert sum(e.type == "status" for e in events) == 1
    assert sum(e.type == "turn_start" for e in events) == 1
    assert restored.offset == len(transcript(records("first", "same", "same", "new")))
    assert "first" not in json.dumps(restored.runtime_receipts)


@pytest.mark.asyncio
async def test_watchdog_drains_instead_of_cancelling_or_racing_sender(tmp_path, monkeypatch):
    manager, _state = managed(tmp_path)
    path = tmp_path / "log"
    path.write_text("pending")
    monkeypatch.setattr(manager, "_tmux_alive", lambda _: True)
    monkeypatch.setattr(manager, "_transcript_path_for_state", lambda _: path)
    manager._recovery_on_event_factory = lambda key: AsyncMock()
    cancel = asyncio.Event()
    drain = manager._register_tail_control(KEY, cancel)
    manager._wait_for_tail_exit = AsyncMock()
    manager._start_recovery_tail = AsyncMock(return_value=True)
    await manager._check_transcript_tail_health(KEY, now=1)
    await manager._check_transcript_tail_health(KEY, now=60)
    assert drain.is_set() and not cancel.is_set()
    manager._start_recovery_tail.assert_not_awaited()
    manager._cancel_events.pop(KEY)
    await manager._check_transcript_tail_health(KEY, now=70)
    manager._start_recovery_tail.assert_awaited_once()


@pytest.mark.asyncio
async def test_inflight_submission_protects_unmatched_turn(tmp_path):
    manager, _state = managed(tmp_path)

    async def submit(*args, **kwargs):
        publish = AsyncMock()
        assert await manager._runtime_owned_event(KEY, ev, publish) is False
        publish.assert_not_awaited()
        return receipt("next", "new")

    manager._runtime_dispatch_guard.submit_input = submit
    ev = StreamEvent("text", "update", turn_id="next")
    await manager.submit_runtime_channel_input(
        KEY, source_event_id="new", actor_id=1, prompt="hello"
    )
    send = AsyncMock(return_value=True)
    await manager._runtime_owned_event(KEY, ev, send)
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_progress_retries_without_repeating_other_messages_or_final(tmp_path):
    manager, state = managed(tmp_path)
    published = []
    lines = [
        *records("first", "retry", "last"),
        json.dumps(
            {
                "type": "event_msg",
                "payload": {"type": "agent_message", "phase": "final_answer", "message": "done"},
            }
        ),
        json.dumps(
            {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "current"}}
        ),
    ]

    async def publish(event):
        if event.type in {"text", "result_message"}:
            published.append(event.content)
        return event.content != "retry" or published.count("retry") > 1

    await deliver(manager, state, lines, publish)
    assert state.offset == len(transcript(lines[:6]))
    assert state.runtime_receipts[1]["delivery_failed"]
    await deliver(manager, state, lines, publish)
    assert published == ["first", "retry", "last", "done", "retry"]
    assert state.offset == len(transcript(lines))
    assert len(state.runtime_receipts) == 1
    assert not manager.is_processing(KEY)


@pytest.mark.asyncio
async def test_unknown_progress_is_not_replayed_or_confused_with_new_equal_text(tmp_path):
    manager, state = managed(tmp_path)
    event = StreamEvent("text", "update", turn_id="current", transcript_position=(100, 1))
    with pytest.raises(asyncio.CancelledError):
        await manager._runtime_owned_event(
            KEY, event, AsyncMock(side_effect=asyncio.CancelledError())
        )
    restored = parse_state_entry(json.loads(json.dumps(asdict(state)))).state
    manager._sessions[KEY] = restored
    publish = AsyncMock(return_value=True)
    await manager._runtime_owned_event(KEY, event, publish)
    publish.assert_not_awaited()
    event.transcript_position = (200, 1)
    await manager._runtime_owned_event(KEY, event, publish)
    publish.assert_awaited_once()
    assert restored.runtime_receipts[1]["delivery_uncertain"]


@pytest.mark.asyncio
async def test_legacy_uncertain_progress_stays_suppressed(tmp_path):
    manager, state = managed(tmp_path)
    event = StreamEvent("text", "legacy", turn_id="current")
    with pytest.raises(OSError):
        await manager._runtime_owned_event(KEY, event, AsyncMock(side_effect=OSError()))
    event.transcript_position = (150, 0)
    publish = AsyncMock(return_value=True)
    await manager._runtime_owned_event(KEY, event, publish)
    publish.assert_not_awaited()
    assert state.runtime_receipts[1]["delivery_uncertain"]
