"""Optional fail-closed dispatch adapter for ai-agent-runtime.

Preflight sends channel identity only. For a Runtime-managed topic, exact input
ownership is then transferred to Runtime so Telegram Agent cannot become a
concurrent second tmux writer.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import struct
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from telegram_bot.core.types import ChannelKey

_HEADER = struct.Struct("!I")
_MAX_FRAME_SIZE = 1024 * 1024
_RUNTIME_PROVIDER_TO_ENGINE = {
    "codex": "codex",
    "claude_code": "claude",
}


class DispatchDecision(StrEnum):
    ALLOW = "ALLOW"
    START_REQUIRED = "START_REQUIRED"
    RECYCLE_REQUIRED = "RECYCLE_REQUIRED"
    WAIT = "WAIT"


class RuntimeDispatchError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DispatchResult:
    decision: DispatchDecision
    retry_after_seconds: float = 0.5
    reason: str | None = None
    desired_provider: str | None = None
    desired_model: str | None = None
    resume_allowed: bool = False


@dataclass(frozen=True, slots=True)
class ChannelInputResult:
    binding_id: str
    input_id: str
    state: str
    delivery_state: str
    source_event_id: str
    provider_turn_id: str | None = None
    result_sha256: str | None = None
    detail: str | None = None
    recovery_pending: bool = False


class RuntimeDispatchGuard:
    """Version-qualified local socket client for pre-dispatch authorization."""

    def __init__(
        self,
        *,
        socket_path: Path,
        agent_instance_id: str,
        managed_chat_id: int,
        wait_timeout_seconds: float,
    ) -> None:
        if not socket_path.is_absolute():
            raise ValueError("Runtime dispatch socket path must be absolute")
        if not agent_instance_id:
            raise ValueError("Runtime AgentInstance id is required")
        if managed_chat_id >= 0:
            raise ValueError("Runtime managed chat id must be a Telegram supergroup id")
        if wait_timeout_seconds <= 0:
            raise ValueError("Runtime dispatch wait timeout must be positive")
        self.socket_path = socket_path
        self.agent_instance_id = agent_instance_id
        self.managed_chat_id = managed_chat_id
        self.wait_timeout_seconds = wait_timeout_seconds

    def manages(self, channel_key: ChannelKey) -> bool:
        return channel_key[0] == self.managed_chat_id and channel_key[1] is not None

    async def prepare(
        self,
        channel_key: ChannelKey,
        *,
        resume_session_id: str | None = None,
    ) -> DispatchResult:
        if not self.manages(channel_key):
            return DispatchResult(DispatchDecision.ALLOW)
        thread_id = channel_key[1]
        if thread_id is None:
            return DispatchResult(DispatchDecision.ALLOW)
        payload = {
            "protocol_major": 1,
            "protocol_minor": 1,
            "action": "prepare_dispatch",
            "request_id": str(uuid.uuid4()),
            "agent_instance_id": self.agent_instance_id,
            "chat_id": channel_key[0],
            "thread_id": thread_id,
        }
        if resume_session_id is not None:
            payload["resume_session_id"] = resume_session_id
        response = await self._request(payload)
        if response.get("ok") is not True:
            error = response.get("error")
            detail = error.get("detail") if isinstance(error, dict) else None
            raise RuntimeDispatchError(
                str(detail) if isinstance(detail, str) else "Runtime rejected dispatch"
            )
        raw_decision = response.get("decision")
        if raw_decision == "DENY":
            reason = response.get("reason")
            raise RuntimeDispatchError(
                str(reason) if isinstance(reason, str) else "Runtime denied dispatch"
            )
        try:
            decision = DispatchDecision(str(raw_decision))
        except ValueError as exc:
            raise RuntimeDispatchError("Runtime returned an invalid dispatch decision") from exc
        retry_ms = response.get("retry_after_ms", 500)
        if not isinstance(retry_ms, int) or isinstance(retry_ms, bool) or retry_ms < 50:
            retry_ms = 500
        reason = response.get("reason")
        desired = response.get("desired")
        runtime_provider = desired.get("provider") if isinstance(desired, dict) else None
        desired_provider = (
            _RUNTIME_PROVIDER_TO_ENGINE.get(runtime_provider)
            if isinstance(runtime_provider, str)
            else None
        )
        desired_model = desired.get("model") if isinstance(desired, dict) else None
        resume_allowed = response.get("resume_allowed") is True
        if not isinstance(desired_provider, str) or not desired_provider:
            raise RuntimeDispatchError("Runtime returned an invalid desired provider")
        if not isinstance(desired_model, str) or not desired_model:
            raise RuntimeDispatchError("Runtime returned an invalid desired model")
        return DispatchResult(
            decision=decision,
            retry_after_seconds=min(float(retry_ms) / 1000.0, 5.0),
            reason=str(reason) if isinstance(reason, str) else None,
            desired_provider=desired_provider,
            desired_model=desired_model,
            resume_allowed=resume_allowed,
        )

    async def submit_input(
        self,
        channel_key: ChannelKey,
        *,
        source_event_id: str,
        actor_id: int,
        input_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> ChannelInputResult | None:
        """Transfer exact prompt ownership to Runtime or bypass unmanaged chats."""

        if not self.manages(channel_key):
            return None
        thread_id = channel_key[1]
        if thread_id is None:
            return None
        if not source_event_id or not input_text or isinstance(actor_id, bool):
            raise RuntimeDispatchError("Telegram source identity is incomplete")
        response = await self._request(
            {
                "protocol_major": 1,
                "protocol_minor": 2,
                "action": "submit_channel_input",
                "request_id": str(uuid.uuid4()),
                "agent_instance_id": self.agent_instance_id,
                "chat_id": channel_key[0],
                "thread_id": thread_id,
                "actor_id": actor_id,
                "source_kind": "TELEGRAM",
                "source_event_id": source_event_id,
                "input": input_text,
                "allow_followup": True,
                "metadata": metadata or {},
            }
        )
        if response.get("ok") is not True:
            error = response.get("error")
            detail = error.get("detail") if isinstance(error, dict) else None
            raise RuntimeDispatchError(
                str(detail) if isinstance(detail, str) else "Runtime rejected channel input"
            )
        required = ("binding_id", "input_id", "state", "delivery_state", "source_event_id")
        if any(not isinstance(response.get(key), str) or not response[key] for key in required):
            raise RuntimeDispatchError("Runtime returned an invalid channel input receipt")
        if response["source_event_id"] != source_event_id:
            raise RuntimeDispatchError("Runtime returned a foreign channel input receipt")
        return ChannelInputResult(
            binding_id=str(response["binding_id"]),
            input_id=str(response["input_id"]),
            state=str(response["state"]),
            delivery_state=str(response["delivery_state"]),
            source_event_id=str(response["source_event_id"]),
            recovery_pending=response.get("recovery_pending") is True,
            provider_turn_id=(
                str(response["provider_turn_id"])
                if isinstance(response.get("provider_turn_id"), str)
                and response["provider_turn_id"]
                else None
            ),
            result_sha256=(
                str(response["result_sha256"])
                if isinstance(response.get("result_sha256"), str) and response["result_sha256"]
                else None
            ),
            detail=(
                str(response["detail"])
                if isinstance(response.get("detail"), str) and response["detail"]
                else None
            ),
        )

    async def input_status(self, receipt: ChannelInputResult) -> ChannelInputResult:
        response = await self._request(
            {
                "protocol_major": 1,
                "protocol_minor": 2,
                "action": "channel_input_status",
                "request_id": str(uuid.uuid4()),
                "binding_id": receipt.binding_id,
                "input_id": receipt.input_id,
            }
        )
        if response.get("ok") is not True:
            raise RuntimeDispatchError("Runtime channel input status failed")
        if (
            response.get("binding_id") != receipt.binding_id
            or response.get("input_id") != receipt.input_id
            or response.get("source_event_id") != receipt.source_event_id
        ):
            raise RuntimeDispatchError("Runtime returned a foreign channel input status")
        state = response.get("state")
        delivery_state = response.get("delivery_state")
        if not isinstance(state, str) or not isinstance(delivery_state, str):
            raise RuntimeDispatchError("Runtime returned an invalid channel input status")
        return ChannelInputResult(
            binding_id=receipt.binding_id,
            input_id=receipt.input_id,
            state=state,
            delivery_state=delivery_state,
            source_event_id=receipt.source_event_id,
            recovery_pending=response.get("recovery_pending") is True,
            provider_turn_id=(
                str(response["provider_turn_id"])
                if isinstance(response.get("provider_turn_id"), str)
                and response["provider_turn_id"]
                else None
            ),
            result_sha256=(
                str(response["result_sha256"])
                if isinstance(response.get("result_sha256"), str) and response["result_sha256"]
                else None
            ),
            detail=(
                str(response["detail"])
                if isinstance(response.get("detail"), str) and response["detail"]
                else None
            ),
        )

    async def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
        if not encoded or len(encoded) > _MAX_FRAME_SIZE:
            raise RuntimeDispatchError("Runtime dispatch request is too large")
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.socket_path),
                timeout=5.0,
            )
        except (OSError, TimeoutError) as exc:
            raise RuntimeDispatchError("Runtime dispatch socket is unavailable") from exc
        try:
            writer.write(_HEADER.pack(len(encoded)))
            writer.write(encoded)
            await asyncio.wait_for(writer.drain(), timeout=5.0)
            header = await asyncio.wait_for(reader.readexactly(_HEADER.size), timeout=10.0)
            (size,) = _HEADER.unpack(header)
            if size == 0 or size > _MAX_FRAME_SIZE:
                raise RuntimeDispatchError("Runtime returned an invalid frame")
            raw = await asyncio.wait_for(reader.readexactly(size), timeout=10.0)
            decoded = json.loads(raw)
            if not isinstance(decoded, dict) or decoded.get("protocol_major") != 1:
                raise RuntimeDispatchError("Runtime returned an invalid protocol response")
            return decoded
        except (OSError, TimeoutError, asyncio.IncompleteReadError, json.JSONDecodeError) as exc:
            raise RuntimeDispatchError("Runtime dispatch request failed") from exc
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
