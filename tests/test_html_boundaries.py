import html

import pytest

from telegram_bot.core.utils.telegram_html import split_html_message


@pytest.mark.parametrize("n", [819, 820, 821, 2000])
def test_ampersands_decode_per_message(n: int) -> None:
    chunks = split_html_message("&" * n)
    assert "".join(map(html.unescape, chunks)) == "&" * n
    assert all(0 < len(c) <= 4096 for c in chunks)


@pytest.mark.parametrize("entity", ["&", "&quot;", "&lt;", "&gt;", "&#128161;", "&#x1F4A1;"])
@pytest.mark.parametrize("offset", [4029, 4030, 4031, 4032])
def test_entity_near_chunk_edge(entity: str, offset: int) -> None:
    text = "a" * offset + entity + "z" * (4092 - offset)
    chunks = split_html_message(text)
    assert "".join(map(html.unescape, chunks)) == html.unescape(text)
    assert all(0 < len(c) <= 4096 for c in chunks)
