"""
Keep italics through the EPUB Plain Text Mode pipeline.

Ported from upstream 8016d1a3 and 44b20ade (upstream issue #352) and adapted
to the fork: the option is scoped in translate_file, the plain path runs in
EpubTranslationAdapter._translate_plain_text, and the fork re-translates an
interrupted file from the start, so upstream's checkpoint-flag tests have no
counterpart here.
"""
import pytest
from lxml import etree

import src.core.common.plain_text_pipeline as plain_pipeline
from src.core.adapters.translate_file import scope_format_prompt_options
from src.core.common.emphasis_markers import remove_markers
from src.core.epub.epub_translation_adapter import EpubTranslationAdapter
from src.core.epub.translator import _log_emphasis_summary, _precount_chunks_plain_text
from src.prompts.prompts import (
    PLAIN_TEXT_KEEP_EMPHASIS_OPTION,
    generate_translation_prompt,
)

XHTML_NS = "http://www.w3.org/1999/xhtml"
KEEP = {'plain_text_mode': True, PLAIN_TEXT_KEEP_EMPHASIS_OPTION: True}


# ---------------------------------------------------------------------------
# strip_hallucinated_markup
# ---------------------------------------------------------------------------
class TestStripHallucinatedMarkup:
    def test_default_path_unchanged(self):
        source = "He said hello."
        assert plain_pipeline.strip_hallucinated_markup(
            "Il a dit <i>bonjour</i><sup>1</sup>.", source) == "Il a dit bonjour1."

    def test_default_path_disarmed_by_markers_in_source(self):
        # Without the option, any '<' in the source disarms the strip.
        source = "He said <i>hello</i>."
        out = "Il a dit <i>bonjour</i><sup>1</sup>."
        assert plain_pipeline.strip_hallucinated_markup(out, source) == out

    def test_keeps_bare_markers_and_strips_other_tags(self):
        source = "He said <i>hello</i> and <em>left</em>."
        out = "Il a dit <i>bonjour</i><sup>1</sup> et <b>est</b> <em>parti</em>."
        assert plain_pipeline.strip_hallucinated_markup(out, source, keep_emphasis=True) == (
            "Il a dit <i>bonjour</i>1 et est <em>parti</em>.")

    def test_markers_with_attributes_are_not_markers(self):
        source = "A <i>word</i>."
        out = 'Un <i class="x">mot</i>.'
        assert plain_pipeline.strip_hallucinated_markup(out, source, keep_emphasis=True) == (
            "Un mot</i>.")

    def test_real_angle_bracket_in_source_still_disarms(self):
        source = "if a < b then <i>swap</i>"
        out = "si a < b alors <i>échange</i><sup>2</sup>"
        assert plain_pipeline.strip_hallucinated_markup(out, source, keep_emphasis=True) == out

    def test_no_tag_in_translation_is_untouched(self):
        assert plain_pipeline.strip_hallucinated_markup(
            "rien", "<i>nothing</i>", keep_emphasis=True) == "rien"


# ---------------------------------------------------------------------------
# Oversized paragraphs split by sentence
# ---------------------------------------------------------------------------
def test_sentence_split_keeps_closer_with_its_sentence():
    paragraph = ("He said <i>Hello there. How are you?</i> Then he left. "
                 "<em>Fine.</em> End of it all here, finally.")
    pieces = plain_pipeline.build_plain_segments([paragraph], 20, keep_emphasis=True)
    assert len(pieces) > 1 and all(p['partial'] for p in pieces)
    joined = " ".join(p['text'] for p in pieces)
    assert "you?</i> Then" in joined
    assert "Fine.</em> End" in joined
    assert not any(p['text'].startswith("</") for p in pieces)
    # Nothing but whitespace moved.
    assert joined.split() == paragraph.split()


def test_sentence_split_default_path_unchanged():
    paragraph = "One sentence here. </i> Two more words here. Three is the last one."
    assert (plain_pipeline.build_plain_segments([paragraph], 10)
            == plain_pipeline.build_plain_segments([paragraph], 10, keep_emphasis=False))


# ---------------------------------------------------------------------------
# Scoping: only the EPUB plain path ever sees the option
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("file_type", ["docx", "txt", "srt", "md", "fb2"])
def test_format_scope_drops_the_key_outside_epub(file_type):
    options = dict(KEEP)
    scoped = scope_format_prompt_options(file_type, options)
    assert PLAIN_TEXT_KEEP_EMPHASIS_OPTION not in scoped
    assert scoped['plain_text_mode'] is True
    # The caller's own options are not mutated.
    assert options[PLAIN_TEXT_KEEP_EMPHASIS_OPTION] is True


def test_format_scope_keeps_the_key_for_epub_plain_mode_only():
    assert scope_format_prompt_options("epub", dict(KEEP))[PLAIN_TEXT_KEEP_EMPHASIS_OPTION] is True
    placeholder = scope_format_prompt_options("epub", {PLAIN_TEXT_KEEP_EMPHASIS_OPTION: True})
    assert PLAIN_TEXT_KEEP_EMPHASIS_OPTION not in placeholder


def test_format_scope_without_the_key_returns_the_same_dict():
    options = {'plain_text_mode': True}
    assert scope_format_prompt_options("docx", options) is options


ARGS = ("Some text.", "", "English", "French")


def test_prompt_gains_the_italics_rule_only_with_the_option():
    with_key = generate_translation_prompt(
        *ARGS, has_placeholders=False, prompt_options=dict(KEEP))
    without = generate_translation_prompt(
        *ARGS, has_placeholders=False, prompt_options={'plain_text_mode': True})
    assert "# ITALICS MARKERS" in with_key[0]
    assert "# ITALICS MARKERS" not in without[0]
    assert with_key[1] == without[1]


def test_prompt_ignores_the_option_in_placeholder_mode():
    with_key = generate_translation_prompt(
        *ARGS, has_placeholders=True, prompt_options={PLAIN_TEXT_KEEP_EMPHASIS_OPTION: True})
    without = generate_translation_prompt(*ARGS, has_placeholders=True, prompt_options={})
    assert with_key == without


def test_docx_prompt_is_byte_identical_with_the_option_sent():
    scoped = scope_format_prompt_options("docx", dict(KEEP))
    with_key = generate_translation_prompt(*ARGS, has_placeholders=False, prompt_options=scoped)
    without = generate_translation_prompt(
        *ARGS, has_placeholders=False, prompt_options={'plain_text_mode': True})
    assert with_key == without


# ---------------------------------------------------------------------------
# End to end through translate_plain_text
# ---------------------------------------------------------------------------
BODY = (
    f'<html xmlns="{XHTML_NS}"><body>'
    "<p>He was <i>very</i> tired.</p>"
    "<p>She read <em>Dune</em> again.</p>"
    "<p><i>The whole line is italic.</i></p>"
    "<p>Plain line with no emphasis.</p>"
    "</body></html>"
)
TRANSLATIONS = {
    "He was <i>very</i> tired.": "Il était <i>très</i> fatigué.",
    "She read <em>Dune</em> again.": "Elle a relu <em>Dune</em>.",
    "The whole line is italic.": "Toute la ligne est en italique.",
    "Plain line with no emphasis.": "Ligne simple sans emphase.",
}


def _install_llm(monkeypatch, translate):
    seen = []

    async def fake_request(main_content, *args, **kwargs):
        seen.append(main_content)
        return "\n\n".join(translate(p) for p in main_content.split("\n\n"))

    monkeypatch.setattr(plain_pipeline, "generate_translation_request", fake_request)
    return seen


def _body(root):
    return root.find(f"{{{XHTML_NS}}}body")


async def _translate(root, prompt_options, max_tokens=2000, log_callback=None):
    return await EpubTranslationAdapter()._translate_plain_text(
        doc_root=root, source_language="English", target_language="French",
        model_name="m", llm_client=None, max_tokens_per_chunk=max_tokens,
        log_callback=log_callback, context_manager=None, prompt_options=prompt_options,
        stats_callback=None, check_interruption_callback=None, bilingual_flag=False,
        file_href="chapter.xhtml",
    )


async def _run(prompt_options, max_tokens=2000):
    root = etree.fromstring(BODY)
    logs = []
    success, stats = await _translate(
        root, prompt_options, max_tokens, lambda key, msg: logs.append((key, msg)))
    assert success
    paragraphs = [etree.tostring(p, encoding="unicode", with_tail=False)
                  for p in _body(root)]
    return paragraphs, logs, stats.emphasis


def _inner(p_markup):
    return p_markup[p_markup.index(">") + 1:p_markup.rindex("<")]


@pytest.mark.asyncio
async def test_end_to_end_markers_kept(monkeypatch):
    seen = _install_llm(monkeypatch, lambda p: TRANSLATIONS[p])
    paragraphs, logs, totals = await _run(dict(KEEP))

    # The whole-line span travels without markers.
    assert seen == ["\n\n".join(TRANSLATIONS)]
    inner = [_inner(p) for p in paragraphs]
    assert inner[0] == "Il était <i>très</i> fatigué."
    assert inner[1] == "Elle a relu <em>Dune</em>."
    assert inner[2] == "<i>Toute la ligne est en italique.</i>"
    assert inner[3] == "Ligne simple sans emphase."
    assert totals == {"source_spans": 3, "kept_spans": 3, "recovered_spans": 0, "rejected_paragraphs": 0}
    assert ("plain_text_emphasis",
            "Italics: 3/3 spans kept, 0 paragraph(s) fell back to plain") in logs


@pytest.mark.asyncio
async def test_end_to_end_broken_markers_fall_back_to_plain(monkeypatch):
    broken = {**TRANSLATIONS, "He was <i>very</i> tired.": "Il était <i>très fatigué."}
    _install_llm(monkeypatch, lambda p: broken[p])
    paragraphs, logs, totals = await _run(dict(KEEP))

    assert _inner(paragraphs[0]) == "Il était très fatigué."
    assert _inner(paragraphs[1]) == "Elle a relu <em>Dune</em>."
    assert totals == {"source_spans": 3, "kept_spans": 2, "recovered_spans": 0, "rejected_paragraphs": 1}


@pytest.mark.asyncio
async def test_end_to_end_hallucinated_tags_are_stripped(monkeypatch):
    noisy = {
        **TRANSLATIONS,
        "Plain line with no emphasis.": "Ligne <b>simple</b> sans emphase<sup>1</sup>.",
        "She read <em>Dune</em> again.": "Elle a relu <em>Dune</em> <sup>2</sup>.",
    }
    _install_llm(monkeypatch, lambda p: noisy[p])
    paragraphs, _, totals = await _run(dict(KEEP))

    assert _inner(paragraphs[1]) == "Elle a relu <em>Dune</em> 2."
    assert _inner(paragraphs[3]) == "Ligne simple sans emphase1."
    assert totals["kept_spans"] == 3


@pytest.mark.asyncio
async def test_end_to_end_option_off_is_plain(monkeypatch):
    seen = _install_llm(monkeypatch, lambda p: "T " + p)
    paragraphs, logs, totals = await _run({'plain_text_mode': True})

    assert "<i>" not in seen[0] and "<em>" not in seen[0]
    assert all("<i>" not in p and "<em>" not in p for p in paragraphs)
    assert totals == {}
    assert not any(key == "plain_text_emphasis" for key, _ in logs)


# ---------------------------------------------------------------------------
# Precount consistency
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [False, True])
async def test_precount_matches_segments_sent(monkeypatch, keep):
    long_italic = " ".join(f"Sentence <i>number {k}</i> goes on." for k in range(12))
    body = (f'<html xmlns="{XHTML_NS}"><body>'
            + "".join(f"<p>Short <em>para</em> {k}.</p>" for k in range(15))
            + f"<p>{long_italic}</p></body></html>")
    max_tokens = 40

    counted = _precount_chunks_plain_text(etree.fromstring(body), max_tokens, keep_emphasis=keep)

    seen = _install_llm(monkeypatch, lambda p: p)
    options = dict(KEEP) if keep else {'plain_text_mode': True}
    await _translate(etree.fromstring(body), options, max_tokens)

    assert counted == len(seen) > 1
    assert any("<i>" in text for text in seen) is keep


# ---------------------------------------------------------------------------
# Glossary and residue scans ignore the markers
# ---------------------------------------------------------------------------
def test_glossary_matches_a_term_split_by_markers():
    from src.core.translator import _build_chunk_glossary_block

    options = {'glossary_terms': {"Lord Kar": "Seigneur Kar"}}
    chunk = "Then Lord <i>Kar</i> spoke."
    assert _build_chunk_glossary_block(chunk, options) == ""
    block = _build_chunk_glossary_block(chunk, {**options, **KEEP})
    assert "Seigneur Kar" in block


@pytest.mark.asyncio
async def test_markers_do_not_trigger_a_residue_retry(monkeypatch):
    import src.core.translator as translator

    calls = []

    async def fake_request(*args, **kwargs):
        calls.append(args)
        return None

    monkeypatch.setattr(translator, "generate_translation_request", fake_request)
    source = "<i>Dune</i>, <i>Emma</i>, <i>Ulysses</i>, <i>Kim</i>, <i>Ivanhoe</i>"
    answer = "<i>デューン</i>、<i>エマ</i>、<i>ユリシーズ</i>、<i>キム</i>、<i>アイヴァンホー</i>"
    assert remove_markers(answer) == "デューン、エマ、ユリシーズ、キム、アイヴァンホー"

    common = dict(main_content=source, source_language="English", target_language="Japanese",
                  log_callback=None, has_placeholders=False, placeholder_format=None,
                  )
    # Without the option the markers read as leftover English words.
    await translator._retry_on_source_residue(answer, prompt_options={}, **common)
    assert len(calls) == 1
    calls.clear()
    kept = await translator._retry_on_source_residue(
        answer, prompt_options=dict(KEEP), **common)
    assert calls == [] and kept == answer


# ---------------------------------------------------------------------------
# Book-level summary
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("totals, expected", [
    ({"source_spans": 7, "kept_spans": 5, "rejected_paragraphs": 1},
     "Italics kept: 5/7 spans (1 paragraphs fell back to plain)"),
    ({"source_spans": 7, "kept_spans": 6, "recovered_spans": 2, "rejected_paragraphs": 0},
     "Italics kept: 6/7 spans (2 recovered from Markdown *...*, 0 paragraphs fell back to plain)"),
    ({}, None),
])
def test_book_summary_line(totals, expected):
    logs = []
    _log_emphasis_summary(totals, lambda key, msg: logs.append((key, msg)))
    assert logs == ([] if expected is None else [("plain_text_emphasis_summary", expected)])
