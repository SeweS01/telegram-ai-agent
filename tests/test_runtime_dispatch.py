import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from telegram_bot.core.handlers.streaming import ensure_exec_mode_ready, send_to_tmux_if_active
from telegram_bot.core.services.claude import StreamEvent
from telegram_bot.core.services.runtime_dispatch import (
    ChannelInputResult,
    DispatchDecision,
    DispatchResult,
    RuntimeDispatchError,
    RuntimeDispatchGuard,
)
from telegram_bot.core.services.tail_runner import TailRunner
from telegram_bot.core.services.tmux_manager import TmuxManager, TmuxSessionState
from telegram_bot.core.services.tmux_state import parse_state_entry


@pytest.mark.asyncio
async def test_runtime_dispatch_bypasses_channels_outside_managed_chat(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "missing.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    result = await guard.prepare((-1002, 42))

    assert result.decision is DispatchDecision.ALLOW


@pytest.mark.asyncio
async def test_runtime_dispatch_decodes_recycle_and_rejects_deny(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    guard._request = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "ok": True,
            "decision": "RECYCLE_REQUIRED",
            "desired": {"provider": "codex", "model": "gpt-new"},
        }
    )
    result = await guard.prepare((-1001, 42), resume_session_id="saved-session")
    assert result.decision is DispatchDecision.RECYCLE_REQUIRED
    assert result.desired_provider == "codex"
    assert result.desired_model == "gpt-new"
    assert result.resume_allowed is False
    assert guard._request.await_args.args[0]["resume_session_id"] == "saved-session"

    guard._request = AsyncMock(  # type: ignore[method-assign]
        return_value={"ok": True, "decision": "DENY", "reason": "unsafe"}
    )
    with pytest.raises(RuntimeDispatchError, match="unsafe"):
        await guard.prepare((-1001, 42))


@pytest.mark.asyncio
async def test_runtime_dispatch_maps_claude_code_to_upstream_engine(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    guard._request = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "ok": True,
            "decision": "START_REQUIRED",
            "desired": {"provider": "claude_code", "model": "deepseek-flash"},
        }
    )

    result = await guard.prepare((-1001, 42))

    assert result.desired_provider == "claude"
    assert result.desired_model == "deepseek-flash"


@pytest.mark.asyncio
async def test_runtime_channel_input_transfers_exact_event_and_replays_status(
    tmp_path: Path,
) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    guard._request = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {
                "ok": True,
                "binding_id": "binding-42",
                "input_id": "ci-1",
                "state": "DEFERRED",
                "delivery_state": "NOT_ATTEMPTED",
                "source_event_id": "-1001:42:700",
            },
            {
                "ok": True,
                "binding_id": "binding-42",
                "input_id": "ci-1",
                "state": "QUEUED",
                "delivery_state": "ENTER_SENT",
                "source_event_id": "-1001:42:700",
            },
        ]
    )

    receipt = await guard.submit_input(
        (-1001, 42),
        source_event_id="-1001:42:700",
        actor_id=9001,
        input_text="exact prompt",
        metadata={"kind": "text"},
    )
    assert receipt == ChannelInputResult(
        binding_id="binding-42",
        input_id="ci-1",
        state="DEFERRED",
        delivery_state="NOT_ATTEMPTED",
        source_event_id="-1001:42:700",
    )
    submitted = guard._request.await_args_list[0].args[0]
    assert submitted["action"] == "submit_channel_input"
    assert submitted["chat_id"] == -1001
    assert submitted["thread_id"] == 42
    assert submitted["actor_id"] == 9001
    assert submitted["source_event_id"] == "-1001:42:700"
    assert submitted["input"] == "exact prompt"

    assert receipt is not None
    status = await guard.input_status(receipt)
    assert status.state == "QUEUED"
    assert status.delivery_state == "ENTER_SENT"


@pytest.mark.asyncio
async def test_runtime_channel_input_rejects_foreign_receipt(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    guard._request = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "ok": True,
            "binding_id": "binding-42",
            "input_id": "ci-foreign",
            "state": "QUEUED",
            "delivery_state": "ENTER_SENT",
            "source_event_id": "-1001:42:other",
        }
    )

    with pytest.raises(RuntimeDispatchError, match="foreign"):
        await guard.submit_input(
            (-1001, 42),
            source_event_id="-1001:42:700",
            actor_id=9001,
            input_text="exact prompt",
        )


@pytest.mark.asyncio
async def test_runtime_channel_input_bypasses_unmanaged_chat(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "missing.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    assert (
        await guard.submit_input(
            (-1002, 42),
            source_event_id="-1002:42:1",
            actor_id=9001,
            input_text="unmanaged",
        )
        is None
    )


@pytest.mark.asyncio
async def test_active_managed_topic_never_uses_legacy_send_direct() -> None:
    receipt = ChannelInputResult(
        binding_id="binding-42",
        input_id="ci-1",
        state="DEFERRED",
        delivery_state="NOT_ATTEMPTED",
        source_event_id="-1001:42:700",
    )
    manager = SimpleNamespace(
        is_active=lambda _key: True,
        is_tailing=lambda _key: True,
        is_processing=lambda _key: True,
        get_topic_config=lambda: None,
        runtime_manages=lambda _key: True,
        submit_runtime_channel_input=AsyncMock(return_value=receipt),
        send_direct=AsyncMock(return_value=True),
    )
    source = SimpleNamespace(
        message_id=700,
        chat=SimpleNamespace(id=-1001),
        from_user=SimpleNamespace(id=9001),
        answer=AsyncMock(),
    )

    handled = await send_to_tmux_if_active((-1001, 42), "exact prompt", source, manager)

    assert handled is True
    manager.submit_runtime_channel_input.assert_awaited_once_with(
        (-1001, 42),
        source_event_id="-1001:42:700",
        actor_id=9001,
        prompt="exact prompt",
    )
    manager.send_direct.assert_not_awaited()
    source.answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_runtime_status_retains_exact_provider_turn_and_result(tmp_path: Path) -> None:
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=10,
    )
    guard._request = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "ok": True,
            "binding_id": "binding-42",
            "input_id": "ci-1",
            "state": "COMPLETED",
            "delivery_state": "ENTER_SENT",
            "source_event_id": "-1001:42:700",
            "provider_turn_id": "provider-telegram",
            "result_sha256": "sha256:result",
        }
    )
    status = await guard.input_status(
        ChannelInputResult(
            "binding-42",
            "ci-1",
            "RUNNING",
            "ENTER_SENT",
            "-1001:42:700",
        )
    )
    assert status.provider_turn_id == "provider-telegram"
    assert status.result_sha256 == "sha256:result"


@pytest.mark.asyncio
async def test_managed_tail_publishes_only_receipt_owned_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = (-1001, 42)
    path = tmp_path / "rollout.jsonl"
    rows = []
    for turn, answer in (("caz-owned", "CAZ-only"), ("telegram-owned", "Telegram-only")):
        rows.extend(
            [
                {"type": "turn_context", "payload": {"turn_id": turn}},
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "agent_message",
                        "phase": "final_answer",
                        "message": answer,
                    },
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "task_complete",
                        "turn_id": turn,
                        "last_agent_message": answer,
                    },
                },
            ]
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manager = TmuxManager(tmp_path / "sessions")
    manager._sessions[key] = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
        transcript_path=str(path),
    )
    receipt = ChannelInputResult(
        "binding-1",
        "ci-telegram",
        "RUNNING",
        "ENTER_SENT",
        "-1001:42:700",
        provider_turn_id="telegram-owned",
    )
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            submit_input=AsyncMock(return_value=receipt),
            wait_timeout_seconds=10,
        )
    )
    monkeypatch.setattr(manager, "_save_state", lambda: None)

    async def bounded_tail(self: TailRunner) -> tuple[str, str | None]:
        await self._process_lines(self._read_new_lines())
        while not self._event_queue.empty():
            event = self._event_queue.get_nowait()
            if hasattr(event, "type"):
                await self._on_event(event)
        return "", "session"

    monkeypatch.setattr(TailRunner, "run", bounded_tail)
    results: list[tuple[str | None, str]] = []

    async def publish(event: object) -> None:
        if getattr(event, "type", None) == "result_message":
            results.append((getattr(event, "turn_id", None), getattr(event, "content", "")))

    await manager.send_stream(
        key,
        "Telegram question",
        publish,
        source_event_id="-1001:42:700",
        source_actor_id=9001,
    )
    assert results == [("telegram-owned", "Telegram-only")]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "UNKNOWN"])
async def test_active_managed_topic_reports_non_success_receipt(state: str, tmp_path: Path) -> None:
    receipt = ChannelInputResult(
        "binding-42",
        "ci-1",
        state,
        "AMBIGUOUS" if state == "UNKNOWN" else "REJECTED",
        "-1001:42:700",
    )
    routes = TmuxManager(tmp_path / "sessions")
    routes._sessions[(-1001, 42)] = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    routes._remember_runtime_receipt((-1001, 42), receipt)
    manager = SimpleNamespace(
        publish_runtime_terminal=routes.publish_runtime_terminal,
        is_active=lambda _key: True,
        is_tailing=lambda _key: True,
        is_processing=lambda _key: True,
        get_topic_config=lambda: None,
        runtime_manages=lambda _key: True,
        submit_runtime_channel_input=AsyncMock(return_value=receipt),
        send_direct=AsyncMock(),
    )
    source = SimpleNamespace(
        message_id=700,
        chat=SimpleNamespace(id=-1001),
        from_user=SimpleNamespace(id=9001),
        answer=AsyncMock(),
    )
    assert await send_to_tmux_if_active((-1001, 42), "question", source, manager)
    manager.send_direct.assert_not_awaited()
    source.answer.assert_awaited_once()


def test_runtime_receipt_route_is_persisted_without_prompt_text(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    manager._sessions[key] = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(manages=lambda _key: True, wait_timeout_seconds=1)
    )
    manager._remember_runtime_receipt(
        key,
        ChannelInputResult(
            "binding-1",
            "ci-1",
            "DEFERRED",
            "NOT_ATTEMPTED",
            "-1001:42:700",
        ),
    )

    raw = json.loads((tmp_path / "sessions" / "state.json").read_text(encoding="utf-8"))
    entry = raw["-1001:42"]
    assert "prompt" not in json.dumps(entry)
    parsed = parse_state_entry(entry)
    assert parsed.state is not None
    assert parsed.state.runtime_receipts[0]["input_id"] == "ci-1"
    assert parsed.state.runtime_receipts[0]["source_event_id"] == "-1001:42:700"


@pytest.mark.asyncio
async def test_runtime_receipt_without_exact_turn_cannot_authorize_output(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    state.runtime_receipts = [
        manager._runtime_receipt_payload(
            ChannelInputResult(
                "binding-1",
                "ci-1",
                "RUNNING",
                "ENTER_SENT",
                "-1001:42:700",
            )
        )
    ]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(
                return_value=ChannelInputResult(
                    "binding-1",
                    "ci-1",
                    "RUNNING",
                    "ENTER_SENT",
                    "-1001:42:700",
                )
            ),
            wait_timeout_seconds=1,
        )
    )
    publish = AsyncMock()

    acknowledged = await manager._runtime_owned_event(
        key,
        StreamEvent("result_message", "foreign", turn_id="caz-owned"),
        publish,
    )

    assert acknowledged is False
    publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_runtime_terminal_watcher_notifies_once_and_removes_route(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    pending = ChannelInputResult(
        "binding-1",
        "ci-1",
        "DEFERRED",
        "NOT_ATTEMPTED",
        "-1001:42:700",
    )
    terminal = ChannelInputResult(
        "binding-1",
        "ci-1",
        "UNKNOWN",
        "AMBIGUOUS",
        "-1001:42:700",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(pending)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=terminal),
            wait_timeout_seconds=1,
        )
    )
    publish = AsyncMock(return_value=None)
    manager._runtime_event_callbacks[key] = publish
    sleeper = asyncio.create_task(asyncio.sleep(60))
    manager._runtime_receipt_tasks["ci-1"] = sleeper

    entered, finish = asyncio.Event(), asyncio.Event()

    async def publish_once(_event: StreamEvent) -> None:
        entered.set()
        await finish.wait()

    publish.side_effect = publish_once
    watcher = asyncio.create_task(manager._watch_runtime_receipt(key, "ci-1"))
    await asyncio.wait_for(entered.wait(), 2)
    competing = AsyncMock()
    await manager.publish_runtime_terminal(key, terminal, competing)
    finish.set()
    await watcher
    await manager.publish_runtime_terminal(key, terminal, competing)
    competing.assert_not_awaited()

    publish.assert_awaited_once()
    assert state.runtime_receipts == []
    await asyncio.sleep(0)
    assert sleeper.cancelled()


@pytest.mark.asyncio
async def test_late_exact_status_hands_pinned_tail_to_recovery(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    pending = ChannelInputResult("binding-1", "ci-1", "DEFERRED", "NOT_ATTEMPTED", "-1001:42:700")
    exact = ChannelInputResult(
        "binding-1",
        "ci-1",
        "COMPLETED",
        "ENTER_SENT",
        "-1001:42:700",
        provider_turn_id="own-turn",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(pending)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=exact),
            wait_timeout_seconds=1,
        )
    )
    active_tail = asyncio.Event()
    manager._cancel_events[key] = active_tail

    async def finish_tail(_key: object) -> None:
        manager._cancel_events.pop(key, None)

    manager._wait_for_tail_exit = AsyncMock(side_effect=finish_tail)  # type: ignore[method-assign]
    manager.ensure_recovery_tail = AsyncMock(return_value=True)  # type: ignore[method-assign]

    await manager._watch_runtime_receipt(key, "ci-1")

    assert active_tail.is_set()
    manager._wait_for_tail_exit.assert_awaited_once_with(key)
    manager.ensure_recovery_tail.assert_awaited_once_with(key)
    assert state.runtime_receipts[0]["provider_turn_id"] == "own-turn"


@pytest.mark.asyncio
async def test_late_exact_status_gracefully_hands_off_registered_tail(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    pending = ChannelInputResult("binding-1", "ci-1", "DEFERRED", "NOT_ATTEMPTED", "-1001:42:700")
    exact = ChannelInputResult(
        "binding-1",
        "ci-1",
        "COMPLETED",
        "ENTER_SENT",
        "-1001:42:700",
        provider_turn_id="own-turn",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(pending)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=exact),
            wait_timeout_seconds=1,
        )
    )
    active_tail = asyncio.Event()
    handoff = manager._register_tail_control(key, active_tail)

    async def finish_handoff(_key: object, _event: object) -> None:
        manager._cancel_events.pop(key, None)
        manager._forget_tail_handoff(key, active_tail)

    manager._wait_for_receipt_handoff_exit = AsyncMock(  # type: ignore[method-assign]
        side_effect=finish_handoff
    )
    manager.ensure_recovery_tail = AsyncMock(return_value=True)  # type: ignore[method-assign]

    await manager._watch_runtime_receipt(key, "ci-1")

    assert handoff.is_set()
    assert not active_tail.is_set()
    manager._wait_for_receipt_handoff_exit.assert_awaited_once_with(key, active_tail)
    manager.ensure_recovery_tail.assert_awaited_once_with(key)
    assert state.runtime_receipts[0]["provider_turn_id"] == "own-turn"


@pytest.mark.asyncio
async def test_acknowledged_retry_clears_only_same_failed_event(tmp_path: Path) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    receipt = ChannelInputResult(
        "binding-1",
        "ci-1",
        "COMPLETED",
        "ENTER_SENT",
        "-1001:42:700",
        provider_turn_id="own-turn",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(receipt)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=receipt),
            wait_timeout_seconds=1,
        )
    )
    result = StreamEvent("result_message", "answer", turn_id="own-turn")

    assert await manager._runtime_owned_event(key, result, AsyncMock(return_value=False)) is False
    assert state.runtime_receipts[0]["delivery_failed"] is True
    await manager._runtime_owned_event(key, result, AsyncMock(return_value=None))
    assert state.runtime_receipts[0]["delivery_failed"] is False
    await manager._runtime_owned_event(
        key,
        StreamEvent("turn_end", "", turn_id="own-turn"),
        AsyncMock(return_value=None),
    )
    assert state.runtime_receipts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "publication_error",
    [
        pytest.param(OSError("delivery outcome unknown"), id="exception"),
        pytest.param(asyncio.CancelledError(), id="interruption"),
    ],
)
async def test_ambiguous_delivery_survives_reload_without_automatic_retry(
    tmp_path: Path, publication_error: BaseException
) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    receipt = ChannelInputResult(
        "binding-1",
        "ci-1",
        "COMPLETED",
        "ENTER_SENT",
        "-1001:42:700",
        provider_turn_id="own-turn",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(receipt)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=receipt),
            wait_timeout_seconds=1,
        )
    )
    result = StreamEvent("result_message", "answer", turn_id="own-turn")

    with pytest.raises(type(publication_error)):
        await manager._runtime_owned_event(
            key,
            result,
            AsyncMock(side_effect=publication_error),
        )

    payload = state.runtime_receipts[0]
    assert payload["delivery_uncertain"] is True
    assert payload["delivery_failed"] is False
    assert len(payload["ambiguous_event_keys"]) == 1
    assert payload["unacked_event_keys"] == []

    parsed = parse_state_entry(json.loads(json.dumps(asdict(state))))
    assert parsed.error is None
    assert parsed.state is not None
    state = parsed.state
    manager._sessions[key] = state

    replay = AsyncMock(return_value=None)
    assert await manager._runtime_owned_event(key, result, replay) is None
    replay.assert_not_awaited()

    later = AsyncMock(return_value=None)
    await manager._runtime_owned_event(
        key,
        StreamEvent("result_message", "later", turn_id="own-turn"),
        later,
    )
    await manager._runtime_owned_event(
        key,
        StreamEvent("turn_end", "", turn_id="own-turn"),
        later,
    )
    assert len(state.runtime_receipts) == 1
    assert state.runtime_receipts[0]["delivery_uncertain"] is True
    assert len(state.runtime_receipts[0]["ambiguous_event_keys"]) == 1


@pytest.mark.asyncio
async def test_ensure_exec_mode_waits_then_recycles_before_allowing_prompt() -> None:
    manager = SimpleNamespace(
        prepare_runtime_dispatch=AsyncMock(
            side_effect=[
                DispatchResult(DispatchDecision.WAIT, retry_after_seconds=0.001),
                DispatchResult(
                    DispatchDecision.RECYCLE_REQUIRED,
                    desired_provider="codex",
                    desired_model="gpt-new",
                    resume_allowed=True,
                ),
            ]
        ),
        runtime_dispatch_wait_timeout_seconds=10.0,
        recycle=AsyncMock(return_value=True),
        has_session_state=lambda _key: True,
        is_active=lambda _key: True,
    )
    source = SimpleNamespace(message_id=7, answer=AsyncMock())

    ready = await ensure_exec_mode_ready(
        (-1001, 42),
        SimpleNamespace(),
        manager,
        SimpleNamespace(),
        source,
    )

    assert ready is True
    manager.recycle.assert_awaited_once_with(
        (-1001, 42),
        ANY,
        model_override="gpt-new",
        provider_override="codex",
        fresh_start=False,
    )
    source.answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_exec_mode_resumes_retired_saved_session() -> None:
    manager = SimpleNamespace(
        prepare_runtime_dispatch=AsyncMock(
            return_value=DispatchResult(
                DispatchDecision.START_REQUIRED,
                desired_provider="codex",
                desired_model="gpt-new",
                resume_allowed=True,
            )
        ),
        runtime_dispatch_wait_timeout_seconds=10.0,
        recycle=AsyncMock(return_value=True),
        has_session_state=lambda _key: True,
        is_active=lambda _key: True,
    )
    source = SimpleNamespace(message_id=8, answer=AsyncMock())

    ready = await ensure_exec_mode_ready(
        (-1001, 42),
        SimpleNamespace(),
        manager,
        SimpleNamespace(),
        source,
    )

    assert ready is True
    manager.recycle.assert_awaited_once_with(
        (-1001, 42),
        ANY,
        model_override="gpt-new",
        provider_override="codex",
        fresh_start=False,
    )


@pytest.mark.asyncio
async def test_ensure_exec_mode_starts_fresh_when_saved_session_account_changed() -> None:
    manager = SimpleNamespace(
        prepare_runtime_dispatch=AsyncMock(
            return_value=DispatchResult(
                DispatchDecision.START_REQUIRED,
                desired_provider="codex",
                desired_model="gpt-new",
                resume_allowed=False,
            )
        ),
        runtime_dispatch_wait_timeout_seconds=10.0,
        recycle=AsyncMock(return_value=True),
        has_session_state=lambda _key: True,
        is_active=lambda _key: True,
    )
    source = SimpleNamespace(message_id=9, answer=AsyncMock())

    ready = await ensure_exec_mode_ready(
        (-1001, 42),
        SimpleNamespace(),
        manager,
        SimpleNamespace(),
        source,
    )

    assert ready is True
    manager.recycle.assert_awaited_once_with(
        (-1001, 42),
        ANY,
        model_override="gpt-new",
        provider_override="codex",
        fresh_start=True,
    )


@pytest.mark.asyncio
async def test_runtime_recycle_switches_provider_without_reusing_foreign_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = TmuxManager(tmp_path / "sessions")
    channel_key = (-1001, 42)
    old_session_id = "01a14985-de09-7190-bc15-4c4c258f60b0"
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path / "sessions" / "cc-n1001-42"),
        session_id=old_session_id,
        mode="free",
        cwd=str(tmp_path),
        mcp_config=str(tmp_path / "old-mcp.json"),
        chat_id=-1001,
        offset=123,
        runner_version="codex-tui-v1",
        provider="codex",
        model="gpt-old",
        transcript_path=str(tmp_path / "codex-rollout.jsonl"),
        base_mcp_config=str(tmp_path / "base-mcp.json"),
    )
    manager._sessions[channel_key] = state
    monkeypatch.setattr(manager, "close_buffer", AsyncMock())
    monkeypatch.setattr(manager, "_spawn_tmux", AsyncMock())
    monkeypatch.setattr(
        manager,
        "_ensure_runtime_mcp_config",
        Mock(return_value=str(tmp_path / "runtime-mcp.json")),
    )
    session_manager = SimpleNamespace(
        build_tmux_startup_args=Mock(return_value=["claude", "--session-id", "new"]),
        clear_provider_session=AsyncMock(),
    )

    recycled = await manager.recycle(
        channel_key,
        session_manager,
        provider_override="claude",
        model_override="deepseek-flash",
    )

    assert recycled is True
    current = manager._sessions[channel_key]
    assert current.provider == "claude"
    assert current.model == "deepseek-flash"
    assert current.runner_version == "claude-tui-v1"
    assert current.session_id is not None
    assert current.session_id != old_session_id
    assert current.transcript_path is None
    session_manager.build_tmux_startup_args.assert_called_once_with(
        mode="free",
        mcp_config=str(tmp_path / "runtime-mcp.json"),
        session_id_new=current.session_id,
        model="deepseek-flash",
    )
    manager._spawn_tmux.assert_awaited_once_with(
        name="cc-n1001-42",
        session_dir=tmp_path / "sessions" / "cc-n1001-42",
        cwd=str(tmp_path),
        startup_cmd=["claude", "--session-id", "new"],
        channel_key=channel_key,
        provider="claude",
    )
    session_manager.clear_provider_session.assert_awaited_once_with(channel_key)


@pytest.mark.asyncio
async def test_runtime_recycle_fresh_start_drops_same_provider_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = TmuxManager(tmp_path / "sessions")
    channel_key = (-1001, 42)
    old_session_id = "01a14985-de09-7190-bc15-4c4c258f60b0"
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path / "sessions" / "cc-n1001-42"),
        session_id=old_session_id,
        mode="free",
        cwd=str(tmp_path),
        mcp_config=str(tmp_path / "old-mcp.json"),
        chat_id=-1001,
        offset=123,
        runner_version="codex-tui-v1",
        provider="codex",
        model="gpt-old",
        transcript_path=str(tmp_path / "codex-rollout.jsonl"),
        base_mcp_config=str(tmp_path / "base-mcp.json"),
    )
    manager._sessions[channel_key] = state
    monkeypatch.setattr(manager, "close_buffer", AsyncMock())
    monkeypatch.setattr(manager, "_spawn_tmux", AsyncMock())
    monkeypatch.setattr(
        manager,
        "_ensure_runtime_mcp_config",
        Mock(return_value=str(tmp_path / "runtime-mcp.json")),
    )
    monkeypatch.setattr(manager, "_transcript_path_for_state", Mock(return_value=None))
    session_manager = SimpleNamespace(clear_provider_session=AsyncMock())

    recycled = await manager.recycle(
        channel_key,
        session_manager,
        provider_override="codex",
        model_override="gpt-new",
        fresh_start=True,
    )

    assert recycled is True
    current = manager._sessions[channel_key]
    assert current.session_id is None
    assert current.transcript_path is None
    assert current.offset == 0
    assert current.model == "gpt-new"
    manager._spawn_tmux.assert_awaited_once()
    startup_cmd = manager._spawn_tmux.await_args.kwargs["startup_cmd"]
    assert "resume" not in startup_cmd
    session_manager.clear_provider_session.assert_awaited_once_with(channel_key)


def test_claude_runtime_metadata_selects_isolated_transcript_root(tmp_path: Path) -> None:
    manager = TmuxManager(tmp_path / "sessions")
    session_id = "01a14985-de09-4190-bc15-4c4c258f60b0"
    session_dir = tmp_path / "sessions" / "cc-n1001-42"
    session_dir.mkdir(parents=True)
    config_dir = tmp_path / "runtime" / "claude-config" / "deepseek_default"
    metadata = session_dir / "provider.runtime.json"
    metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": "claude_code",
                "session_id": session_id,
                "config_dir": str(config_dir),
            }
        ),
        encoding="utf-8",
    )
    metadata.chmod(0o600)
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(session_dir),
        session_id=session_id,
        mode="free",
        cwd="/srv/projects/photo-app",
        mcp_config="",
        chat_id=-1001,
        provider="claude",
        transcript_path=None,
    )

    path = manager._transcript_path_for_state(state)

    assert path == (config_dir / "projects" / "-srv-projects-photo-app" / f"{session_id}.jsonl")
    assert state.transcript_path == str(path)


def test_claude_runtime_metadata_rejects_wrong_session(tmp_path: Path) -> None:
    manager = TmuxManager(tmp_path / "sessions")
    session_id = "01a14985-de09-4190-bc15-4c4c258f60b0"
    session_dir = tmp_path / "sessions" / "cc-n1001-42"
    session_dir.mkdir(parents=True)
    metadata = session_dir / "provider.runtime.json"
    metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": "claude_code",
                "session_id": "11a14985-de09-4190-bc15-4c4c258f60b0",
                "config_dir": str(tmp_path / "untrusted"),
            }
        ),
        encoding="utf-8",
    )
    metadata.chmod(0o600)
    known_path = tmp_path / "known.jsonl"
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(session_dir),
        session_id=session_id,
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        provider="claude",
        transcript_path=str(known_path),
    )

    assert manager._transcript_path_for_state(state) == known_path


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ambiguous", "rejected", "accepted"])
async def test_status_refresh_during_publication(tmp_path: Path, outcome: str) -> None:
    manager = TmuxManager(tmp_path / "sessions")
    key = (-1001, 42)
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    manager._sessions[key] = state
    receipt = ChannelInputResult(
        "b", "input", "COMPLETED", "ENTER_SENT", "event", provider_turn_id="turn"
    )
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=receipt),
            wait_timeout_seconds=1,
        )
    )
    manager._remember_runtime_receipt(key, receipt)
    started, release = asyncio.Event(), asyncio.Event()

    async def publish(_event: StreamEvent) -> bool:
        started.set()
        await release.wait()
        if outcome == "ambiguous":
            raise OSError("unknown outcome")
        return outcome == "accepted"

    event = StreamEvent("result_message", "body", turn_id="turn")
    task = asyncio.create_task(manager._runtime_owned_event(key, event, publish))
    await asyncio.wait_for(started.wait(), 2)
    manager._remember_runtime_receipt(key, receipt)
    release.set()
    if outcome == "ambiguous":
        with pytest.raises(OSError):
            await task
    else:
        await task
    restored = parse_state_entry(json.loads(json.dumps(asdict(state)))).state
    assert restored is not None
    item = restored.runtime_receipts[0]
    assert bool(item["ambiguous_event_keys"]) == (outcome == "ambiguous")
    assert bool(item["unacked_event_keys"]) == (outcome == "rejected")
    assert bool(item["acknowledged_event_keys"]) == (outcome == "accepted")
    await manager._runtime_owned_event(
        key, StreamEvent("turn_end", "", turn_id="turn"), AsyncMock(return_value=True)
    )
    assert bool(state.runtime_receipts) == (outcome != "accepted")


@pytest.mark.asyncio
async def test_first_managed_input_discovers_file_before_correlation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id=None,
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    manager._sessions[key] = state
    queued = ChannelInputResult("b", "input", "QUEUED", "ENTER_SENT", "event")
    guard = SimpleNamespace(
        manages=lambda _key: True,
        submit_input=AsyncMock(return_value=queued),
        wait_timeout_seconds=1,
    )
    manager.wire_runtime_dispatch_guard(guard)
    order = []

    async def locate(*args: object, **kwargs: object) -> None:
        order.append("discover")
        state.session_id = "fresh"
        state.transcript_path = str(tmp_path / "fresh.jsonl")

    async def wait(_receipt: ChannelInputResult) -> ChannelInputResult:
        order.append("wait")
        return queued

    monkeypatch.setattr(manager, "_save_state", lambda: None)
    monkeypatch.setattr(manager, "_locate_codex_transcript_after_send", locate)
    monkeypatch.setattr(manager, "wait_runtime_channel_delivery", wait)
    monkeypatch.setattr(
        "telegram_bot.core.services.tmux_manager.CODEX_ADAPTER.capture_tui_transcript_snapshot",
        lambda: object(),
    )
    legacy = AsyncMock()
    monkeypatch.setattr(manager, "_safe_send_outcome", legacy)
    callback = AsyncMock()
    await manager.send_stream(key, "first", callback, source_event_id="event", source_actor_id=2)
    callback.assert_not_awaited()
    assert order == ["discover", "wait"]
    guard.submit_input.assert_awaited_once()
    legacy.assert_not_awaited()


@pytest.mark.asyncio
async def test_runtime_steered_watcher_retains_parent_without_second_publication(
    tmp_path: Path,
) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    pending = ChannelInputResult(
        "binding-1",
        "ci-1",
        "FOLLOWUP",
        "ENTER_SENT",
        "-1001:42:700",
    )
    terminal = ChannelInputResult(
        "binding-1",
        "ci-1",
        "STEERED",
        "ENTER_SENT",
        "-1001:42:700",
    )
    state.runtime_receipts = [manager._runtime_receipt_payload(pending)]
    manager._sessions[key] = state
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _key: True,
            input_status=AsyncMock(return_value=terminal),
            wait_timeout_seconds=1,
        )
    )
    publish = AsyncMock(return_value=None)
    manager._runtime_event_callbacks[key] = publish
    parent = ChannelInputResult(
        "binding-1", "ci-parent", "RUNNING", "ENTER_SENT", "-1001:42:699", provider_turn_id="parent"
    )
    state.runtime_receipts.insert(0, manager._runtime_receipt_payload(parent))
    await asyncio.wait_for(manager._watch_runtime_receipt(key, "ci-1"), 2)
    manager._remember_runtime_receipt(key, terminal)
    assert [r["input_id"] for r in state.runtime_receipts] == ["ci-parent"]
    publish.assert_not_awaited()


def _control_manager(tmp_path: Path) -> TmuxManager:
    manager = TmuxManager(tmp_path / "sessions")
    manager._sessions[(-1001, 42)] = TmuxSessionState(
        session_name="managed",
        session_dir=str(tmp_path),
        session_id="original",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["DEFERRED", "QUEUED"])
async def test_controls_during_pending_delivery(tmp_path: Path, monkeypatch, kind: str) -> None:
    manager = _control_manager(tmp_path)
    key = (-1001, 42)
    receipt = ChannelInputResult("b", "input", kind, "NOT_ATTEMPTED", "event")
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _: True,
            submit_input=AsyncMock(return_value=receipt),
            wait_timeout_seconds=21600,
        )
    )
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def wait(_receipt):
        waiting.set()
        await release.wait()
        return receipt

    monkeypatch.setattr(manager, "wait_runtime_channel_delivery", wait)
    clear, cancel = AsyncMock(return_value=True), AsyncMock()
    monkeypatch.setattr(manager, "_clear_context_unlocked", clear)
    monkeypatch.setattr(manager, "_cancel_unlocked", cancel)
    sender = asyncio.create_task(
        manager.send_stream(
            key,
            "text",
            AsyncMock(),
            source_event_id="event",
            source_actor_id=2,
        )
    )
    ack = AsyncMock()
    async with asyncio.timeout(2):
        await waiting.wait()
        assert not manager._get_channel_lock(key).locked()
        await manager.cancel(key, acknowledge=ack)
        await manager.clear_context(key, object(), acknowledge=ack)
        assert ack.await_count == 2
        release.set()
        await sender
    clear.assert_awaited_once()
    cancel.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["shutdown", "replacement", "busy"])
async def test_no_late_control(tmp_path: Path, monkeypatch, case: str) -> None:
    manager = _control_manager(tmp_path)
    key = (-1001, 42)
    clear = AsyncMock()
    monkeypatch.setattr(manager, "_clear_context_unlocked", clear)

    async def ack():
        if case == "shutdown":
            manager.begin_shutdown()
        elif case == "replacement":
            state = manager._sessions[key]
            manager._commit_state(state, state)

    if case == "busy":
        await manager._get_channel_lock(key).acquire()
    async with asyncio.timeout(2):
        with pytest.raises(RuntimeError):
            await manager.clear_context(key, object(), acknowledge=ack)
    clear.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [True, False])
async def test_unknown_warning_survives_reload_until_writer_resolves(
    tmp_path: Path, completed: bool
) -> None:
    key = (-1001, 42)
    manager = TmuxManager(tmp_path / "sessions")
    state = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path),
        session_id="session",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
    )
    manager._sessions[key] = state
    pending = ChannelInputResult(
        "binding-1", "ci-1", "UNKNOWN", "AMBIGUOUS", "source-1", recovery_pending=True
    )
    manager._remember_runtime_receipt(key, pending)
    warn = AsyncMock(return_value=True)
    await manager.publish_runtime_terminal(key, pending, warn)
    assert state.runtime_receipts[0]["terminal_notice_sent"]
    restored = parse_state_entry(json.loads(json.dumps(asdict(state)))).state
    assert restored is not None
    manager._sessions[key] = restored
    await manager.publish_runtime_terminal(key, pending, warn)
    warn.assert_awaited_once()
    guard = RuntimeDispatchGuard(
        socket_path=tmp_path / "runtime.sock",
        agent_instance_id="agent-1",
        managed_chat_id=-1001,
        wait_timeout_seconds=1,
    )
    response = dict(asdict(pending), ok=True)
    guard._request = AsyncMock(return_value=response)  # type: ignore[method-assign]
    assert (await guard.input_status(pending)).recovery_pending
    response.update(recovery_pending=False)
    if completed:
        response.update(state="COMPLETED", provider_turn_id="own")
    manager.wire_runtime_dispatch_guard(guard)
    manager._runtime_event_callbacks[key] = warn
    manager.ensure_recovery_tail = AsyncMock(return_value=True)  # type: ignore[method-assign]
    await manager._watch_runtime_receipt(key, "ci-1")
    warn.assert_awaited_once()
    if completed:
        manager.ensure_recovery_tail.assert_awaited_once_with(key)
        sent = AsyncMock(return_value=True)
        for event in [
            StreamEvent("result_message", "foreign", turn_id="other"),
            StreamEvent("result_message", "response", turn_id="own"),
            StreamEvent("result_message", "response", turn_id="own"),
            StreamEvent("turn_end", "", turn_id="own"),
        ]:
            await manager._runtime_owned_event(key, event, sent)
        assert [c.args[0].content for c in sent.await_args_list] == ["response", ""]
    assert restored.runtime_receipts == []


@pytest.mark.asyncio
async def test_cold_start_uses_runtime_provider_over_stale_local_session(monkeypatch) -> None:
    manager = SimpleNamespace(
        prepare_runtime_dispatch=AsyncMock(
            return_value=DispatchResult(
                DispatchDecision.START_REQUIRED,
                desired_provider="claude",
                desired_model="deepseek-flash",
            )
        ),
        runtime_dispatch_wait_timeout_seconds=10.0,
        has_session_state=lambda _key: False,
        is_active=lambda _key: False,
        start_session=AsyncMock(return_value=True),
    )
    local = SimpleNamespace(
        mode="default", cwd="/work", mcp_config="", chat_id=-1001, engine="codex", model="old"
    )
    monkeypatch.setattr(
        "telegram_bot.core.handlers.streaming.choose_available_engine",
        lambda engine: "claude" if engine == "claude" else None,
    )
    assert await ensure_exec_mode_ready(
        (-1001, 42),
        SimpleNamespace(get_topic=lambda _: SimpleNamespace(exec_mode="tmux", engine="codex")),
        manager,
        SimpleNamespace(_get_session=lambda _: local),
        SimpleNamespace(message_id=7, answer=AsyncMock()),
    )
    kwargs = manager.start_session.await_args.kwargs
    assert (kwargs["provider"], kwargs["model"]) == ("claude", "deepseek-flash")


def test_restore_never_resurrects_retired_managed_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = TmuxManager(tmp_path)
    key = (-1001, 42)
    transcript = tmp_path / "old.jsonl"
    transcript.touch()
    manager._sessions[key] = TmuxSessionState(
        session_name="cc-n1001-42",
        session_dir=str(tmp_path / "cc-n1001-42"),
        session_id="01a14985-de09-7190-bc15-4c4c258f60b0",
        mode="free",
        cwd=str(tmp_path),
        mcp_config="",
        chat_id=-1001,
        runner_version="codex-tui-v1",
        provider="codex",
        transcript_path=str(transcript),
    )
    manager._save_state()
    manager = TmuxManager(tmp_path)
    monkeypatch.setattr(manager, "runtime_manages", lambda channel: channel == key)
    monkeypatch.setattr(manager, "_tmux_alive", lambda _: False)
    module = "telegram_bot.core.services.tmux_recovery."
    monkeypatch.setattr(module + "sanitized_tmux_environment", lambda **_: {})
    spawn = Mock()
    monkeypatch.setattr(module + "spawn_tmux_sync", spawn)
    assert manager.restore_all(Mock()) == {}
    assert manager.has_session_state(key)
    assert not manager.is_active(key)
    spawn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["DEFERRED", "QUEUED"])
async def test_long_delay_notice_is_once_and_does_not_consume_failure(
    tmp_path: Path, monkeypatch, kind: str
) -> None:
    manager = _control_manager(tmp_path)
    key = (-1001, 42)
    pending = ChannelInputResult("b", "input", kind, "NOT_ATTEMPTED", "event")
    terminal = ChannelInputResult("b", "input", "UNKNOWN", "AMBIGUOUS", "event")
    monkeypatch.setattr(manager, "_ensure_runtime_receipt_watcher", Mock())
    monkeypatch.setattr("telegram_bot.core.services.tmux_manager._RUNTIME_DELAY_NOTICE_SEC", 0)
    manager._remember_runtime_receipt(key, pending)
    publish = AsyncMock(return_value=True)
    manager._runtime_event_callbacks[key] = publish
    manager.wire_runtime_dispatch_guard(
        SimpleNamespace(
            manages=lambda _: True,
            input_status=AsyncMock(side_effect=[pending, pending, terminal]),
        )
    )
    await manager._watch_runtime_receipt(key, "input")
    events = [call.args[0].content for call in publish.await_args_list]
    assert len(events) == 2
    assert "Runtime" not in events[0] and kind not in events[0]
    assert "UNKNOWN" in events[1]
    assert not manager._sessions[key].runtime_receipts
