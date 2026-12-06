"""Lost placeholders never move text across blocks.

Ported from upstream d660e553 and adapted to translate_chunk_with_fallback.
"""
import re

import pytest

from src.core.epub import xhtml_translator as xt
from src.core.epub.tag_classifier import is_block_boundary_markup
from src.core.epub.translation_metrics import TranslationMetrics

PLACEHOLDER = re.compile(r"\[id\d+\]")
JUNK = "NOTE DU TRADUCTEUR, TRÈS LONGUE: "


def _upper_outside_placeholders(text: str) -> str:
    return "".join(part if PLACEHOLDER.fullmatch(part) else part.upper()
                   for part in re.split(r"(\[id\d+\])", text))


def careless_llm(block_texts, calls):
    """A fake request that drops every placeholder of any multi-block chunk.

    Its multi-block reply is also padded, so proportional reinsertion lands
    in the wrong place. A single-block request is translated faithfully
    (upper-cased, placeholders kept).
    """
    async def request(text, *args, **kwargs):
        clean = PLACEHOLDER.sub("", text)
        if sum(block in clean for block in block_texts) < 2:
            return _upper_outside_placeholders(text)
        calls["multi_block"] += 1
        return JUNK + clean.upper()
    return request


class TestIsBlockBoundaryMarkup:
    @pytest.mark.parametrize("markup", [
        "<p>", "</p>", '<p class="x">', "</em></p><p>", "<h2>", "</h3>",
        "<li>", "</td><td>", "<th>", "<blockquote>", "<dt>", "</dd>",
        "<pre>", "<figcaption>", "</tr>", "<html:p>", '<p data-b="3">',
        "</div>\n<div>",
    ])
    def test_block_markup(self, markup):
        assert is_block_boundary_markup(markup)

    @pytest.mark.parametrize("markup", [
        "<em>", "</strong>", '<a href="#n1">', "<span>", "<br/>", "<sup>1</sup>",
        "<emphasis>", "</strikethrough>", "<fb2-keep/>", "<!-- p -->", "",
    ])
    def test_inline_markup(self, markup):
        assert not is_block_boundary_markup(markup)


async def _translate_chunk(monkeypatch, chunk, tag_map, request):
    monkeypatch.setattr(xt, "generate_translation_request", request)
    monkeypatch.setattr("src.config.EPUB_TOKEN_ALIGNMENT_ENABLED", True)
    stats = TranslationMetrics()
    result = await xt.translate_chunk_with_fallback(
        chunk_text=chunk,
        local_tag_map=tag_map,
        global_indices=list(range(len(tag_map))),
        source_language="English",
        target_language="French",
        model_name="fake",
        llm_client=object(),
        stats=stats,
        max_retries=1,
    )
    return result, stats


@pytest.mark.asyncio
async def test_each_block_keeps_its_own_text(monkeypatch):
    calls = {"multi_block": 0}
    chunk = "[id0]First paragraph here.[id1]Second one with [id2]emphasis[id3] inside.[id4]"
    tag_map = {"[id0]": "<p>", "[id1]": "</p><p>", "[id2]": "<em>", "[id3]": "</em>", "[id4]": "</p>"}
    block_texts = ["First paragraph here.", "Second one with emphasis inside."]

    result, stats = await _translate_chunk(
        monkeypatch, chunk, tag_map, careless_llm(block_texts, calls),
    )

    assert result.succeeded is True
    between = result.split("[id0]", 1)[1].split("[id1]", 1)[0]
    assert between == "FIRST PARAGRAPH HERE."
    assert "[id2]EMPHASIS[id3]" in result
    assert JUNK not in result
    assert calls["multi_block"] == 1
    assert stats.processed_chunks == 1


@pytest.mark.asyncio
async def test_single_block_chunk_is_not_split(monkeypatch):
    async def drops_placeholders(text, *args, **kwargs):
        return PLACEHOLDER.sub("", text).upper()

    chunk = "[id0]Only one [id1]block[id2] here.[id3]"
    tag_map = {"[id0]": "<p>", "[id1]": "<em>", "[id2]": "</em>", "[id3]": "</p>"}

    result, stats = await _translate_chunk(
        monkeypatch, chunk, tag_map, drops_placeholders,
    )

    assert stats.token_alignment_used == 1
    assert stats.processed_chunks == 1


@pytest.mark.asyncio
async def test_inline_only_chunk_is_not_split(monkeypatch):
    async def drops_placeholders(text, *args, **kwargs):
        return PLACEHOLDER.sub("", text).upper()

    chunk = "Some [id0]inline[id1] text."
    tag_map = {"[id0]": "<em>", "[id1]": "</em>"}

    result, stats = await _translate_chunk(
        monkeypatch, chunk, tag_map, drops_placeholders,
    )

    assert stats.token_alignment_used == 1
