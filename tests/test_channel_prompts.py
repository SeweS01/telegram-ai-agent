from datetime import datetime

import pytest

from telegram_bot.core.handlers.photo import _format_media_prompt
from telegram_bot.core.services.forward_batcher import (
    ForwardedMessage,
    SenderInfo,
    _format_batch_prompt,
)
from telegram_bot.core.services.providers import CodexAdapter


@pytest.mark.parametrize("kind", ["photo", "document"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("comment", [None, ["first", "second"]])
def test_file_prompts_have_no_synthetic_terminal_break(
    kind: str, count: int, comment: list[str] | None
) -> None:
    items = [
        dict(
            type=kind,
            path=f"/tmp/{n}.txt",
            name=f"{n}.txt",
            mime="text/plain",
            caption="example" if n else "",
        )
        for n in range(count)
    ]
    prompt = _format_media_prompt(items, comment)
    assert prompt == prompt.strip()
    assert all(f"/tmp/{n}.txt" in prompt for n in range(count))
    if comment:
        assert "first\nsecond" in prompt
    if count > 1:
        assert "\n\n2. " in prompt


@pytest.mark.parametrize("comment", [None, ["note"]])
def test_forward_batch_ends_with_content(comment: list[str] | None) -> None:
    message = ForwardedMessage(SenderInfo("example"), datetime(2026, 1, 1), "line\n\n  paragraph")
    prompt = _format_batch_prompt([message, message], comment)
    assert prompt == prompt.strip()
    assert prompt.count("line\n\n  paragraph") == 2


def test_transcript_requires_exact_prepared_prompt() -> None:
    prompt = "  hello  \r\n\r\n  world\n"
    assert CodexAdapter._prompts_match("hello\n\n  world", prompt)
    assert not CodexAdapter._prompts_match("hello\n\nworld", prompt)
    assert not CodexAdapter._prompts_match("/clear", " /clear ")
