"""
Plain-text translation pipeline used by Plain Text Mode.

Skips placeholder preservation and HTML chunking entirely. Paragraphs are
grouped into token-budgeted segments that remember which source paragraph
indices they cover, translated with has_placeholders=False, then written back
to those exact indices. Empty source paragraphs (image-only blocks) are never
sent to the LLM and keep their slot; a paragraph larger than the token budget
is split into sentence pieces that all collapse back into its single slot
(issue #203: count-only realignment shifted every paragraph after an empty or
oversized block).

Used by the EPUB and DOCX adapters when prompt_options['plain_text_mode'] is True.
"""
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.common.cjk_punctuation import (
    PARAGRAPH_BREAK_PATTERN,
    reattach_closing_punctuation,
)
from src.core.chunking.decorative_separator import is_decorative_separator
from src.core.chunking.token_chunker import TokenChunker
from src.core.common.emphasis_markers import (
    is_bare_marker,
    remove_markers,
    strip_markers,
)
from src.core.common.parallel import aclosing, iter_ordered_concurrent
from src.core.common.resume_context import (
    EMPTY_RESUME_CONTEXT,
    newest_chunk,
    resume_context_from_chunk_data,
    resume_context_from_seed,
)
from src.core.common.source_residue import detect_blocking_residue, residue_log_message
from src.core.context.analysis import analyze_unit_context
from src.core.context.commit import commit_pending_context, save_committed_context
from src.core.epub.translation_metrics import TranslationMetrics
from src.core.llm.exceptions import RateLimitError
from src.core.post_processor import clean_translated_text
from src.core.translator import generate_translation_request, previous_context_tail
from src.utils.db_addressing import (
    apply_db_addressing_to_session,
    sync_markdown_addressing_to_db,
)
from src.utils.relationship_sync import (
    apply_relationship_graph_to_session,
    resolve_relationship_reasoning_mode,
    sync_markdown_relationships_to_db,
)

PARAGRAPH_SEPARATOR = "\n\n"
_RESPLIT_REGEX = re.compile(r"\n{2,}")
# A blank line inside one source paragraph (code in a <pre> block).
_INNER_BLANK_LINE_REGEX = re.compile(r"\n[ \t]*\n")
_MARKUP_TAG_REGEX = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*?)?/?>")
# Closing emphasis markers at the start of a sentence piece (keep_emphasis).
_LEADING_CLOSERS_REGEX = re.compile(r"\A((?:</(?:i|em)>)+)\s*", re.IGNORECASE)


def plain_text_keep_emphasis(prompt_options: Optional[Dict[str, Any]]) -> bool:
    """True when EPUB Plain Text Mode should carry <i>/<em> as literal markers.

    The option only means something together with plain_text_mode; the
    format gate (EPUB only) is applied in translate_file.
    """
    from src.prompts.prompts import PLAIN_TEXT_KEEP_EMPHASIS_OPTION
    options = prompt_options or {}
    return bool(options.get("plain_text_mode")) and (
        options.get(PLAIN_TEXT_KEEP_EMPHASIS_OPTION) is True)


def strip_hallucinated_markup(translated: str, source: str, keep_emphasis: bool = False) -> str:
    """Remove HTML-like tags the model invented in Plain Text Mode.

    Plain Text Mode never sends markup to the LLM, so a tag in the output is
    model noise (e.g. small models wrap ordinals or footnote numbers in
    <sup>...</sup>). Only the tags are dropped; their inner text is kept.
    Chunks whose source legitimately contains '<' (code samples inside <pre>
    blocks) are left untouched to avoid damaging real content.

    With keep_emphasis the source carries <i>/<em> markers on purpose: they do
    not count as a '<' of the source, and bare markers in the translation are
    kept (validated per paragraph at rebuild); every other tag still goes.
    """
    if not keep_emphasis:
        if "<" not in translated or "<" in source:
            return translated
        return _MARKUP_TAG_REGEX.sub("", translated)
    if "<" not in translated or "<" in strip_markers(source):
        return translated
    return _MARKUP_TAG_REGEX.sub(
        lambda m: m.group(0) if is_bare_marker(m.group(0)) else "", translated)


def _reattach_leading_closers(sentences: List[str]) -> List[str]:
    """Move closing emphasis markers that open a sentence onto the one before.

    The sentence splitter cuts right after the terminator, so
    "<i>Hello.</i> Next" becomes "<i>Hello." + "</i> Next"; rejoined with a
    space that puts the space inside the span. The closer belongs to the
    sentence it closes.
    """
    out: List[str] = []
    for sentence in sentences:
        match = _LEADING_CLOSERS_REGEX.match(sentence)
        if match and out:
            out[-1] += match.group(1)
            sentence = sentence[match.end():]
            if not sentence:
                continue
        out.append(sentence)
    return out


def _split_translated_back_to_paragraphs(translated_text: str) -> List[str]:
    """Split a translated blob into paragraphs (tolerates 2+ newlines)."""
    return [p.strip() for p in _RESPLIT_REGEX.split(translated_text) if p.strip()]


def _reconcile_paragraph_counts(
    translated_paragraphs: List[str],
    expected_count: int,
) -> List[Optional[str]]:
    """
    Best-effort alignment when the LLM merged or split paragraphs inside one
    segment. The blast radius is the segment, never the whole document.

    - translated == expected: return as-is
    - translated < expected: pad with None, which _reassemble resolves to the
      source paragraph (an empty string would erase the paragraph)
      (ported from upstream dde993ee)
    - translated > expected: merge surplus into the last slot
    """
    got = len(translated_paragraphs)
    if got == expected_count:
        return translated_paragraphs
    if got < expected_count:
        return translated_paragraphs + [None] * (expected_count - got)
    head = translated_paragraphs[:expected_count - 1]
    tail = " ".join(translated_paragraphs[expected_count - 1:])
    return head + [tail]


def build_plain_segments(
    paragraphs: List[str],
    max_tokens_per_chunk: int,
    paragraph_kinds: Optional[List[str]] = None,
    chapter_mode: bool = False,
    keep_emphasis: bool = False,
) -> List[Dict[str, Any]]:
    """
    Group source paragraphs into translation segments that track their indices.

    keep_emphasis: the paragraphs carry emphasis markers; an oversized one is
    split so that a closing marker stays with the sentence it closes. A span
    can still straddle two pieces; the joined paragraph is validated at
    rebuild time.

    Each segment is {'indices': [int, ...], 'text': str, 'partial': bool}:
    - whole-paragraph segments cover consecutive non-empty paragraphs joined
      with PARAGRAPH_SEPARATOR ('partial' False, one index per paragraph);
    - an oversized paragraph yields several sentence-piece segments that share
      the same single index ('partial' True).

    Empty/whitespace-only paragraphs are skipped here and restored by index at
    reassembly time.
    """
    from src.core.chunking.chapter_detector import ChapterRange, find_chapter_ranges

    chunker = TokenChunker(max_tokens=max_tokens_per_chunk)
    sep_tokens = chunker.count_tokens(PARAGRAPH_SEPARATOR)
    chapter_ranges = (
        find_chapter_ranges(paragraphs, paragraph_kinds)
        if chapter_mode
        else []
    )
    if not chapter_ranges:
        chapter_ranges = [ChapterRange(0, len(paragraphs))]

    chapter_by_index: Dict[int, Tuple[int, str]] = {}
    chapter_starts = set()
    for chapter_index, chapter_range in enumerate(chapter_ranges):
        chapter_starts.add(chapter_range.start)
        for paragraph_index in range(chapter_range.start, chapter_range.end):
            chapter_by_index[paragraph_index] = (
                chapter_index,
                chapter_range.title,
            )

    segments: List[Dict[str, Any]] = []
    cur_indices: List[int] = []
    cur_texts: List[str] = []
    cur_tokens = 0
    pending_separator_indices: List[int] = []
    pending_separator_texts: List[str] = []

    def flush():
        nonlocal cur_indices, cur_texts, cur_tokens
        if cur_indices:
            chapter_index, chapter_title = chapter_by_index.get(
                cur_indices[0], (0, "")
            )
            segments.append({
                'indices': cur_indices,
                'text': PARAGRAPH_SEPARATOR.join(cur_texts),
                'partial': False,
                'chapter_index': chapter_index,
                'chapter_title': chapter_title,
            })
            cur_indices, cur_texts, cur_tokens = [], [], 0

    for idx, paragraph in enumerate(paragraphs):
        if chapter_mode and idx in chapter_starts and cur_indices:
            flush()

        text = paragraph or ""
        if not text.strip():
            continue
        if chapter_mode and is_decorative_separator(text):
            if cur_indices:
                cur_indices.append(idx)
                cur_texts.append(text)
                cur_tokens += (
                    chunker.count_tokens(text)
                    + (sep_tokens if len(cur_indices) > 1 else 0)
                )
            else:
                pending_separator_indices.append(idx)
                pending_separator_texts.append(text)
            continue
        if pending_separator_texts:
            text = PARAGRAPH_SEPARATOR.join(pending_separator_texts + [text])
            text_indices = pending_separator_indices + [idx]
            pending_separator_indices = []
            pending_separator_texts = []
        else:
            text_indices = [idx]

        tokens = chunker.count_tokens(text)

        if (len(text_indices) == 1 and tokens <= chunker.max_tokens
                and _INNER_BLANK_LINE_REGEX.search(text.strip())):
            # A paragraph that itself holds blank lines (a <pre> block kept
            # verbatim) cannot share a segment: the segment's answer is split
            # on blank lines, so it would always break the paragraph count
            # and lose its own blank lines. Alone in a 'partial' segment, its
            # answer goes back into its single slot untouched.
            # (Ported from upstream dde993ee.)
            flush()
            chapter_index, chapter_title = chapter_by_index.get(idx, (0, ""))
            segments.append({
                'indices': text_indices,
                'text': text,
                'partial': True,
                'chapter_index': chapter_index,
                'chapter_title': chapter_title,
            })
            continue

        if tokens > chunker.max_tokens:
            flush()
            if len(text_indices) > 1:
                chapter_index, chapter_title = chapter_by_index.get(idx, (0, ""))
                segments.append({
                    'indices': text_indices,
                    'text': text,
                    'partial': False,
                    'chapter_index': chapter_index,
                    'chapter_title': chapter_title,
                })
                continue
            sentences = chunker.split_paragraph_into_sentences(text)
            if keep_emphasis:
                sentences = _reattach_leading_closers(sentences)
            if len(sentences) > 1:
                pieces = chunker._chunk_units(sentences, separator=" ")
            else:
                pieces = [text]
            chapter_index, chapter_title = chapter_by_index.get(idx, (0, ""))
            for piece in pieces:
                segments.append({
                    'indices': text_indices,
                    'text': piece,
                    'partial': True,
                    'chapter_index': chapter_index,
                    'chapter_title': chapter_title,
                })
            continue

        potential = cur_tokens + tokens + (sep_tokens if cur_indices else 0)
        if cur_indices and potential > chunker.max_tokens:
            flush()
        cur_indices.extend(text_indices)
        cur_texts.append(text)
        cur_tokens = cur_tokens + tokens + (sep_tokens if len(cur_indices) > 1 else 0)

    flush()
    if pending_separator_texts and segments:
        segments[-1]['indices'].extend(pending_separator_indices)
        segments[-1]['text'] = (
            f"{segments[-1]['text']}{PARAGRAPH_SEPARATOR}"
            f"{PARAGRAPH_SEPARATOR.join(pending_separator_texts)}"
        )
    return segments


def _reassemble(
    segments: List[Dict[str, Any]],
    translated_parts: List[str],
    source_paragraphs: List[str],
) -> List[str]:
    """
    Write each segment's translation back to the source indices it covers.

    Empty source slots keep their original (empty) value; pieces of an
    oversized paragraph are concatenated in order into its single slot. A slot
    the model's answer did not cover keeps its source paragraph.
    """
    out: List[Optional[str]] = [None] * len(source_paragraphs)
    partial_pieces: Dict[int, List[str]] = {}

    for segment, translated in zip(segments, translated_parts):
        text = translated or ""
        if segment['partial']:
            partial_pieces.setdefault(segment['indices'][0], []).append(text.strip())
        else:
            parts = _split_translated_back_to_paragraphs(text)
            parts = _reconcile_paragraph_counts(parts, len(segment['indices']))
            for k, idx in enumerate(segment['indices']):
                out[idx] = parts[k]

    for idx, pieces in partial_pieces.items():
        out[idx] = " ".join(p for p in pieces if p)

    return [
        slot if slot is not None else source_paragraphs[i]
        for i, slot in enumerate(out)
    ]


def reattach_paragraph_closing_punctuation(translated: str, source: str) -> str:
    """Move CJK closing punctuation that opens a paragraph back to the one before.

    A model that answers "こんにちは\\n\\n。お元気ですか？" puts the "。" of the
    first paragraph at the start of the second one once the blob is split on
    blank lines. Full-width closing punctuation never opens a paragraph (see
    src/common/cjk_punctuation.py), so it is moved back before the break. A
    source with a paragraph that does start with such a mark disarms it.
    (Ported from upstream c7a7acc0.)
    """
    return reattach_closing_punctuation(translated, PARAGRAPH_BREAK_PATTERN, source)


async def translate_paragraphs_plain(
    paragraphs: List[str],
    source_language: str,
    target_language: str,
    model_name: str,
    llm_client: Any,
    max_tokens_per_chunk: int,
    log_callback: Optional[Callable] = None,
    stats_callback: Optional[Callable] = None,
    context_manager: Optional[Any] = None,
    check_interruption_callback: Optional[Callable] = None,
    prompt_options: Optional[Dict] = None,
    parallel_workers: int = 1,
    checkpoint_manager: Optional[Any] = None,
    translation_id: Optional[str] = None,
    global_chunk_offset: int = 0,
    paragraph_kinds: Optional[List[str]] = None,
    continuation_base_id: Optional[str] = None,
    keep_emphasis: bool = False,
) -> Tuple[List[str], TranslationMetrics, bool]:
    """
    Translate a list of plain-text paragraphs without placeholder preservation.

    Args:
        paragraphs: source paragraphs (one string per block)
        source_language, target_language: language names
        model_name, llm_client: LLM config
        max_tokens_per_chunk: chunking budget
        log_callback, stats_callback: callbacks (stats_callback receives
            file-local stats via TranslationMetrics.to_dict(); callers that
            aggregate across files are responsible for adding their global
            offset to completed_chunks).
        context_manager: AdaptiveContextManager (Ollama)
        check_interruption_callback: returns True to abort
        prompt_options: prompt customization (text_cleanup, glossary, etc.)
        parallel_workers: number of chunks translated concurrently (already
            resolved against the provider by the caller). When 1, behavior is
            identical to the legacy sequential loop, including previous-chunk
            context chaining; > 1 drops that chaining.
        checkpoint_manager, translation_id: optional persistence for context
            snapshots in EPUB/DOCX Plain Text Mode.
        global_chunk_offset: index offset used when an EPUB has several files.
        keep_emphasis: the paragraphs carry literal <i>/<em> markers (EPUB
            Plain Text Mode with plain_text_keep_emphasis). The markers are let
            through the post-processing and ignored by the residue check and
            the context analysis; every other tag the model adds is still
            stripped. Only the EPUB adapter passes it.

    Returns:
        (translated_paragraphs, stats, was_interrupted)
    """
    stats = TranslationMetrics()

    source = list(paragraphs)
    if not source or all(not (p or "").strip() for p in source):
        if stats_callback:
            stats_callback(stats.to_dict())
        return source, stats, False

    chapter_mode = bool((prompt_options or {}).get('chapter_mode'))
    segments = build_plain_segments(
        source,
        max_tokens_per_chunk,
        paragraph_kinds=paragraph_kinds,
        chapter_mode=chapter_mode,
        keep_emphasis=keep_emphasis,
    )

    if chapter_mode and log_callback:
        chapter_count = len({
            segment.get('chapter_index', 0) for segment in segments
        })
        log_callback(
            "chapter_mode_ready",
            f"Chapter-aware mode prepared {chapter_count} chapter(s) as "
            f"{len(segments)} translation unit(s) with "
            f"{max_tokens_per_chunk} source tokens per unit.",
        )
    elif log_callback:
        log_callback(
            "plain_text_chunks_created",
            f"Plain Text Mode created {len(segments)} translation unit(s) "
            f"with {max_tokens_per_chunk} source tokens per unit.",
        )

    # Chunk dicts mirror split_text_into_chunks() output; context comes from
    # the neighboring segments.
    chunks: List[Dict[str, str]] = []
    for i, segment in enumerate(segments):
        same_previous_chapter = (
            i > 0
            and segments[i - 1].get('chapter_index')
            == segment.get('chapter_index')
        )
        same_next_chapter = (
            i < len(segments) - 1
            and segments[i + 1].get('chapter_index')
            == segment.get('chapter_index')
        )
        if i > 0 and (not chapter_mode or same_previous_chapter):
            context_before = segments[i - 1]['text'].split(PARAGRAPH_SEPARATOR)[-1]
        else:
            context_before = ""
        if i < len(segments) - 1 and (not chapter_mode or same_next_chapter):
            context_after = segments[i + 1]['text'].split(PARAGRAPH_SEPARATOR)[0]
        else:
            context_after = ""
        chunks.append({
            'context_before': context_before,
            'main_content': segment['text'],
            'context_after': context_after,
            'chapter_index': segment.get('chapter_index', 0),
            'chapter_title': segment.get('chapter_title', ''),
        })

    stats.total_chunks = len(chunks)
    if stats_callback:
        stats_callback(stats.to_dict())

    novel_context_file = prompt_options.get('novel_context_file') if prompt_options else None
    auto_update_context = prompt_options.get('auto_update_context', False) if prompt_options else False

    if prompt_options is None:
        prompt_options = {}
    relationship_mode = resolve_relationship_reasoning_mode(prompt_options)

    context_session = None
    checkpoint_context_data_by_index: Dict[int, Dict] = {}
    completed_translations_by_index: Dict[int, str] = {}
    failed_editor_drafts_by_index: Dict[int, str] = {}
    continuation_reused_indices = set()
    continuation_context_seed = None
    if continuation_base_id and checkpoint_manager and translation_id:
        previous_checkpoint = checkpoint_manager.load_checkpoint(
            continuation_base_id
        )
        previous_chunks = (
            previous_checkpoint.get('chunks', [])
            if previous_checkpoint
            else []
        )
        if previous_chunks:
            from src.core.continuation import latest_context_seed, seed_matching_prefix
            prefix = seed_matching_prefix(
                checkpoint_manager=checkpoint_manager,
                translation_id=translation_id,
                previous_chunks=previous_chunks,
                new_source_units=[
                    chunk.get('main_content', '') for chunk in chunks
                ],
                total_units=global_chunk_offset + len(chunks),
                offset=global_chunk_offset,
                log_callback=log_callback,
                label="unit",
            )
            continuation_reused_indices = set(range(prefix))
            continuation_context_seed = latest_context_seed(previous_chunks)

    if checkpoint_manager and translation_id and hasattr(checkpoint_manager, "db"):
        for row in checkpoint_manager.db.get_chunks(translation_id) or []:
            row_index = row.get("chunk_index")
            row_data = row.get("chunk_data") or {}
            if (
                isinstance(row_index, int)
                and row.get("status") in {"completed", "partial"}
                and row.get("translated_text")
            ):
                completed_translations_by_index[row_index] = row.get(
                    "translated_text"
                )
            if (
                isinstance(row_index, int)
                and global_chunk_offset
                <= row_index
                < global_chunk_offset + len(chunks)
                and row.get("status") in ("completed", "partial", "failed", "editor_retry")
                and row_data.get("context_snapshot")
            ):
                checkpoint_context_data_by_index[
                    row_index - global_chunk_offset
                ] = dict(row_data)
            if (
                isinstance(row_index, int)
                and global_chunk_offset <= row_index < global_chunk_offset + len(chunks)
                and row.get("status") in {"failed", "editor_retry"}
                and row.get("translated_text")
                and row_data.get("editor_validation")
            ):
                failed_editor_drafts_by_index[
                    row_index - global_chunk_offset
                ] = row.get("translated_text")

    if novel_context_file or auto_update_context:
        from src.config import NOVEL_CONTEXTS_DIR
        from src.utils.novel_context import (
            open_novel_context_session,
            should_update_novel_context_for_index,
        )
        try:
            resume = EMPTY_RESUME_CONTEXT
            if (
                checkpoint_manager
                and translation_id
                and hasattr(checkpoint_manager, "db")
                and global_chunk_offset > 0
            ):
                previous_row = newest_chunk(
                    row
                    for row in (
                        checkpoint_manager.db.get_chunks(translation_id) or []
                    )
                    if row.get("status") in ("completed", "partial", "failed")
                    and row.get("chunk_index", -1) < global_chunk_offset
                    and (row.get("chunk_data") or {}).get("context_snapshot")
                )
                if previous_row is not None:
                    resume = resume_context_from_chunk_data(
                        previous_row.get("chunk_data")
                    )
            if not resume.snapshot and continuation_context_seed:
                resume = resume_context_from_seed(continuation_context_seed)
            resume_snapshot = resume.snapshot
            resume_dialogue_state = resume.dialogue_state
            resume_dialogue_scene_key = resume.dialogue_scene_key
            used_continuation_context_seed = resume.from_continuation_seed
            context_session = open_novel_context_session(
                prompt_options=prompt_options,
                novel_contexts_dir=NOVEL_CONTEXTS_DIR,
                input_filename=prompt_options.get('input_filename', ''),
                fallback_name="plaintext",
                resume_snapshot=resume_snapshot,
                resume_dialogue_state=resume_dialogue_state,
                resume_dialogue_scene_key=resume_dialogue_scene_key,
                log_callback=log_callback,
            )
            if (
                used_continuation_context_seed
                and context_session
                and log_callback
            ):
                log_callback(
                    "continuation_context_seed",
                    "Add New Content: continuing context from previous "
                    "job chunk "
                    f"{continuation_context_seed.get('chunk_index')} "
                    "snapshot.",
                )
            if (
                context_session
                and checkpoint_manager
                and translation_id
                and hasattr(checkpoint_manager, "db")
            ):
                if relationship_mode != "off":
                    sync_markdown_relationships_to_db(
                        translation_id=translation_id,
                        db=checkpoint_manager.db,
                        context_or_dynamic_state=context_session.content,
                        target_language=target_language,
                        chunk_index=global_chunk_offset,
                        trigger_source="job_context_load",
                        log_callback=log_callback,
                    )
                    apply_relationship_graph_to_session(
                        context_session,
                        translation_id,
                        checkpoint_manager.db,
                    )
            if (
                context_session
                and checkpoint_manager
                and translation_id
                and hasattr(checkpoint_manager, "db")
                and prompt_options.get("use_db_directed_addressing", True)
            ):
                sync_markdown_addressing_to_db(
                    translation_id=translation_id,
                    db=checkpoint_manager.db,
                    context_or_dynamic_state=context_session.content,
                    target_language=target_language,
                    chunk_index=global_chunk_offset,
                    trigger_source="job_context_load",
                    log_callback=log_callback,
                )
                apply_db_addressing_to_session(
                    context_session,
                    translation_id,
                    checkpoint_manager.db,
                )
        except Exception as e:
            if log_callback:
                log_callback("novel_context_error", f"Error loading novel context '{novel_context_file}': {str(e)}")

    workers = max(1, int(parallel_workers))
    if auto_update_context and context_session:
        if workers > 1 and log_callback:
            log_callback(
                "novel_context_workers_override",
                "Warning: Auto-updating novel context requires sequential translation. Forcing parallel workers to 1.",
            )
        workers = 1
    sequential = workers == 1

    # Index-addressed results so out-of-order completion still reassembles in
    # source order.
    translated_parts: List[Optional[str]] = [None] * len(chunks)
    if continuation_reused_indices and checkpoint_manager and translation_id:
        seeded_rows = {
            row.get("chunk_index"): row
            for row in checkpoint_manager.db.get_chunks(translation_id) or []
        }
        for local_index in continuation_reused_indices:
            seeded = seeded_rows.get(global_chunk_offset + local_index) or {}
            translated_parts[local_index] = seeded.get("translated_text")
            if seeded.get("chunk_data"):
                checkpoint_context_data_by_index[local_index] = dict(
                    seeded.get("chunk_data") or {}
                )
        stats.processed_chunks = len(continuation_reused_indices)
        if stats_callback:
            stats_callback(stats.to_dict())
    previous_translation_context = ""
    failed_indices = set()
    review_required_indices = set()
    baseline_review_required = stats.review_required_chunks
    reused_context_data_by_index: Dict[int, Dict] = {}
    pending_addressing_by_index: Dict[int, Dict] = {}
    pending_relationships_by_index: Dict[int, Dict] = {}

    if (
        sequential and checkpoint_manager and translation_id
        and (
            (prompt_options or {}).get("reflection_mode")
            or (prompt_options or {}).get("auto_update_context")
        )
    ):
        from src.utils.narrator_voice import bootstrap_narrator_voice
        await bootstrap_narrator_voice(
            db=checkpoint_manager.db,
            translation_id=translation_id,
            chunks=checkpoint_manager.db.get_chunks(translation_id) or [],
            target_language=target_language,
            model_name=str((prompt_options or {}).get("editor_model") or model_name),
            llm_client=(prompt_options or {}).get("_editor_llm_client") or llm_client,
            file_type=str((prompt_options or {}).get("file_type") or "txt"),
        )

    # Calls whose translation was taken from an untagged raw reply. Reported
    # in the log (TranslationMetrics has no field for it yet).
    # (Ported from upstream 36cf9e12.)
    raw_fallback_calls = 0

    def _without_markers(text: str) -> str:
        # Emphasis markers are latin "words" on both sides, not leftover
        # source text, and they split names the context lookups match on.
        return remove_markers(text) if keep_emphasis else text

    def _count_raw_fallback():
        nonlocal raw_fallback_calls
        raw_fallback_calls += 1

    async def _translate_chunk(i, analyze_context=True):
        """Translate one chunk. Reads previous_translation_context only in
        sequential mode (parallel runs have no stable previous chunk)."""
        if log_callback:
            log_callback("unit_start", f"Translating unit {i+1}/{len(chunks)}")
        main_content = chunks[i].get('main_content', '')
        if not main_content.strip():
            return ('empty', main_content)
        if i > 0 and sequential and checkpoint_manager and translation_id and (
            (prompt_options or {}).get("reflection_mode")
            or (prompt_options or {}).get("auto_update_context")
        ):
            from src.utils.narrator_voice import bootstrap_narrator_voice
            await bootstrap_narrator_voice(
                db=checkpoint_manager.db,
                translation_id=translation_id,
                chunks=checkpoint_manager.db.get_chunks(translation_id) or [],
                target_language=target_language,
                model_name=str((prompt_options or {}).get("editor_model") or model_name),
                llm_client=(prompt_options or {}).get("_editor_llm_client") or llm_client,
                file_type=str((prompt_options or {}).get("file_type") or "txt"),
            )

        should_analyze_context = (
            analyze_context
            and auto_update_context
            and context_session
            and should_update_novel_context_for_index(i, prompt_options)
        )
        if should_analyze_context:
            reused_context_data_by_index.pop(i, None)
            analysis = await analyze_unit_context(
                context_session=context_session,
                db=getattr(checkpoint_manager, "db", None) if checkpoint_manager else None,
                translation_id=translation_id or "",
                llm_client=llm_client,
                model_name=model_name,
                source_text=_without_markers(main_content),
                source_language=source_language,
                target_language=target_language,
                local_index=i,
                total_units=len(chunks),
                global_index=global_chunk_offset + i,
                scene_key=chunks[i].get("chapter_index"),
                relationship_mode=relationship_mode,
                prompt_options=prompt_options,
                log_callback=log_callback,
            )
            if analysis.addressing:
                pending_addressing_by_index[i] = analysis.addressing
            if analysis.relationships:
                pending_relationships_by_index[i] = analysis.relationships
        elif i in checkpoint_context_data_by_index:
            reused_context_data_by_index[i] = dict(
                checkpoint_context_data_by_index[i]
            )
        elif analyze_context and auto_update_context and context_session:
            context_session.remember_source(main_content)

        unit_prompt_options = dict(prompt_options or {})
        unit_prompt_options.setdefault("source_language", source_language)
        unit_prompt_options.setdefault("target_language", target_language)
        from src.core.context import attach_draft_prompt_context
        voice_db = getattr(checkpoint_manager, "db", None) if checkpoint_manager else None
        voice_chunk_index = global_chunk_offset + i
        unit_prompt_options.update({
            "_checkpoint_db": voice_db,
            "chunk_index": voice_chunk_index,
            "chapter_index": chunks[i].get("chapter_index"),
            "scene_key": str(chunks[i].get("scene_key") or ""),
        })
        attach_draft_prompt_context(
            unit_prompt_options,
            translation_id=translation_id or "",
            db=voice_db,
            context_session=context_session,
            source_text=_without_markers(main_content),
            source_language=source_language,
            target_language=target_language,
            chunk_index=voice_chunk_index,
            stored_dialogue_attribution=chunks[i].get("dialogue_attribution"),
            nearby_source=(
                chunks[i].get('context_before', ''),
                chunks[i].get('context_after', ''),
            ),
            log_callback=log_callback,
        )

        translated = failed_editor_drafts_by_index.pop(i, None)
        if translated and log_callback:
            log_callback(
                "editor_draft_retry",
                f"Retrying Senior Editor for preserved draft of chunk {i + 1}/{len(chunks)}.",
            )
        if not translated:
            translated = await generate_translation_request(
                main_content=main_content,
                context_before=chunks[i].get('context_before', ''),
                context_after=chunks[i].get('context_after', ''),
                previous_translation_context=(
                    previous_translation_context
                    if (
                        sequential
                        and (
                            not chapter_mode
                            or i == 0
                            or chunks[i - 1].get('chapter_index')
                            == chunks[i].get('chapter_index')
                        )
                    )
                    else ""
                ),
                source_language=source_language,
                target_language=target_language,
                model=model_name,
                llm_client=llm_client,
                log_callback=log_callback,
                has_placeholders=False,
                prompt_options=unit_prompt_options,
                context_manager=context_manager,
                placeholder_format=None,
                on_raw_fallback=_count_raw_fallback,
            )
        # Plain mode has no placeholders to validate, so a truncated answer
        # (or a runaway one) would otherwise be written as the translation.
        # Treat it like a failed call: the segment keeps its source text, is
        # counted, and stays retryable. An empty answer is left to the
        # paragraph-count repair. Checked before the editor pass, which would
        # only polish a broken draft. (Ported from upstream 3713b911.)
        if translated is not None and translated.strip():
            from src.core.epub.text_survival import text_survival_problem
            problem = text_survival_problem(main_content, translated)
            if problem:
                if log_callback:
                    log_callback(
                        "plain_text_chunk_rejected",
                        f"Chunk {i + 1}/{len(chunks)}: rejected translation, {problem}"
                    )
                return ('done', None)
        if translated and (prompt_options or {}).get("reflection_mode"):
            from src.core.translator import (
                ReflectionValidationError,
                run_chunk_reflection_pass,
            )

            try:
                translated = await run_chunk_reflection_pass(
                    source_chunk=main_content,
                    draft_translation=translated,
                    target_language=target_language,
                    model_name=model_name,
                    llm_client=llm_client,
                    novel_context=(prompt_options or {}).get("novel_context", ""),
                    custom_instructions=(prompt_options or {}).get("custom_instructions", ""),
                    glossary_block=(prompt_options or {}).get("glossary_block", ""),
                    log_callback=log_callback,
                    context_session=context_session,
                    prompt_options=unit_prompt_options,
                )
            except ReflectionValidationError as exc:
                return ('editor_failed', exc)
        return ('done', translated)

    def _fill_remaining_with_source():
        for j in range(len(chunks)):
            if translated_parts[j] is None:
                translated_parts[j] = chunks[j].get('main_content', '')

    def _save_chunk_checkpoint(
        i,
        chunk_succeeded,
        editor_error=None,
        *,
        quality_status="passed",
        execution_failure_class=None,
    ):
        if not (
            checkpoint_manager
            and translation_id
            and hasattr(checkpoint_manager, 'db')
        ):
            return
        chunk_data = dict(reused_context_data_by_index.get(i) or {})
        if not chunk_data and context_session:
            chunk_data['context_snapshot'] = context_session.snapshot()
            chunk_data['dialogue_attribution'] = (
                context_session.dialogue_attribution
            )
        if chunk_data.get('context_snapshot'):
            checkpoint_context_data_by_index[i] = dict(chunk_data)
        preserved_draft = getattr(editor_error, "draft_translation", "")
        diagnostics = getattr(editor_error, "diagnostics", None)
        if diagnostics:
            chunk_data["editor_validation"] = diagnostics
        chunk_data["quality_status"] = quality_status
        if execution_failure_class:
            chunk_data["execution_failure_class"] = execution_failure_class
        else:
            chunk_data.pop("execution_failure_class", None)
        chunk_data.pop("editor_retry_pending", None)
        checkpoint_manager.db.save_chunk(
            translation_id=translation_id,
            chunk_index=global_chunk_offset + i,
            original_text=chunks[i].get('main_content', ''),
            translated_text=preserved_draft or translated_parts[i],
            chunk_data=chunk_data,
            status='completed' if chunk_succeeded else 'failed',
        )

    def _commit_context_state(i):
        db = getattr(checkpoint_manager, "db", None) if checkpoint_manager else None
        committed = commit_pending_context(
            context_session=context_session,
            db=db,
            translation_id=translation_id or "",
            chunk_index=global_chunk_offset + i,
            addressing=pending_addressing_by_index.pop(i, None),
            relationships=pending_relationships_by_index.pop(i, None),
            target_language=target_language,
            source_language=source_language,
            relationship_mode=relationship_mode,
            use_db_addressing=prompt_options.get("use_db_directed_addressing", True),
            log_callback=log_callback,
        )
        if committed:
            save_committed_context(
                context_session,
                log_callback=log_callback,
            )

    pending = [
        index for index in range(len(chunks))
        if index not in continuation_reused_indices
    ]
    rate_limit_error = None
    processed = 0

    # Continuous concurrency with in-order delivery (see iter_ordered_concurrent).
    # aclosing() closes the generator at block exit, so a break or a
    # raise cancels every in-flight request instead of leaving it running.
    async with aclosing(iter_ordered_concurrent(
        pending, workers, _translate_chunk, check_interruption_callback
    )) as _ordered_results:
        async for i, result in _ordered_results:
            main_content = chunks[i].get('main_content', '')
            chunk_succeeded = False
            value = None

            if isinstance(result, RateLimitError):
                rate_limit_error = result
                break

            if isinstance(result, Exception):
                if log_callback:
                    log_callback(
                        "plain_text_chunk_failed",
                        f"Chunk {i + 1}/{len(chunks)} failed ({result}) - keeping original text"
                    )
                translated_parts[i] = main_content
                failed_indices.add(i)
                stats.failed_chunks = len(failed_indices)
            else:
                kind, value = result
                if kind == 'empty':
                    translated_parts[i] = value
                    stats.successful_first_try += 1
                    chunk_succeeded = True
                elif kind == 'editor_failed':
                    preserved = getattr(value, "draft_translation", "")
                    translated_parts[i] = clean_translated_text(preserved, target_language=target_language) or main_content
                    review_required_indices.add(i)
                    stats.review_required_chunks = (
                        baseline_review_required + len(review_required_indices)
                    )
                    _save_chunk_checkpoint(
                        i, True, value, quality_status="review_required",
                    )
                    if log_callback:
                        log_callback(
                            "plain_text_editor_review_required",
                            f"Chunk {i + 1}/{len(chunks)} was translated and preserved with Senior Editor review findings.",
                        )
                    stats.record_processed()
                    if stats_callback:
                        stats_callback(stats.to_dict())
                    processed += 1
                    continue
                elif value is None:
                    if log_callback:
                        log_callback(
                            "plain_text_chunk_failed",
                            f"Chunk {i + 1}/{len(chunks)} failed - keeping original text"
                        )
                    translated_parts[i] = main_content
                    failed_indices.add(i)
                    stats.failed_chunks = len(failed_indices)
                else:
                    quality_status = getattr(value, "quality_status", "passed")
                    if _INNER_BLANK_LINE_REGEX.search(main_content.strip()):
                        # Verbatim block (see build_plain_segments): its
                        # layout is the content, so no whitespace clean-up.
                        cleaned = value.strip('\r\n')
                    else:
                        cleaned = clean_translated_text(value, target_language=target_language)
                    cleaned = strip_hallucinated_markup(
                        cleaned, chunks[i].get('main_content', ''), keep_emphasis)
                    cleaned = reattach_paragraph_closing_punctuation(
                        cleaned, chunks[i].get('main_content', ''))
                    translated_parts[i] = cleaned
                    # Text left in the source language: the request already
                    # retried once, so keep the most translated answer but
                    # record the segment as failed, which is what makes a
                    # resume or a retry pass translate it again.
                    # (Ported from upstream c2330c52.)
                    residue = detect_blocking_residue(
                        _without_markers(main_content), _without_markers(cleaned),
                        source_language, target_language)
                    if residue is not None:
                        if log_callback:
                            log_callback(
                                "source_residue_kept",
                                f"⚠️ Chunk {i + 1}/{len(chunks)}: "
                                f"{residue_log_message(residue, source_language)} - "
                                "segment marked failed, it will be retried"
                            )
                        failed_indices.add(i)
                        stats.failed_chunks = len(failed_indices)
                    else:
                        completed_translations_by_index[
                            global_chunk_offset + i
                        ] = cleaned
                        stats.successful_first_try += 1
                        chunk_succeeded = True
                        if quality_status == "review_required":
                            review_required_indices.add(i)
                            stats.review_required_chunks = (
                                baseline_review_required + len(review_required_indices)
                            )
                        if sequential:
                            previous_translation_context = previous_context_tail(cleaned)

            if chunk_succeeded:
                _commit_context_state(i)
            _save_chunk_checkpoint(
                i,
                chunk_succeeded,
                editor_error=(value if not isinstance(result, Exception) else None),
                quality_status=(
                    getattr(value, "quality_status", "passed")
                    if chunk_succeeded else "not_checked"
                ),
                execution_failure_class=(None if chunk_succeeded else "translation"),
            )

            stats.record_processed()
            if stats_callback:
                stats_callback(stats.to_dict())
            processed += 1

    if raw_fallback_calls and log_callback:
        log_callback(
            "raw_fallback_summary",
            f"⚠️ {raw_fallback_calls} request(s) came back without translation tags "
            "and were saved from the raw response - check those passages"
        )

    if rate_limit_error is not None:
        # Keep source text for everything not yet translated, then propagate to
        # trigger the caller's pause/resume handling.
        _fill_remaining_with_source()
        raise rate_limit_error

    # Interruption: the scheduler stopped launching new chunks; keep source text
    # for the uncommitted tail and report the interruption.
    if processed < len(chunks) and check_interruption_callback and check_interruption_callback():
        if log_callback:
            log_callback(
                "plain_text_translation_interrupted",
                f"⏸️ Plain-text translation interrupted at chunk {processed + 1}/{len(chunks)}"
            )
        _fill_remaining_with_source()
        safe_parts = [p if p is not None else "" for p in translated_parts]
        return _reassemble(segments, safe_parts, source), stats, True

    if failed_indices:
        retry_targets = sorted(failed_indices)
        if log_callback:
            log_callback(
                "failed_chunk_retry_start",
                f"Retrying {len(retry_targets)} failed plain-text chunk(s) before final output...",
            )
        for i in retry_targets:
            if check_interruption_callback and check_interruption_callback():
                if log_callback:
                    log_callback(
                        "plain_text_translation_interrupted",
                        f"⏸️ Plain-text translation interrupted before retrying chunk {i + 1}/{len(chunks)}",
                    )
                _fill_remaining_with_source()
                safe_parts = [p if p is not None else "" for p in translated_parts]
                return _reassemble(segments, safe_parts, source), stats, True

            chunk_succeeded = False
            main_content = chunks[i].get('main_content', '')
            try:
                retry_result = await _translate_chunk(i, analyze_context=False)
            except RateLimitError:
                _fill_remaining_with_source()
                raise
            except Exception as exc:
                if log_callback:
                    log_callback(
                        "plain_text_chunk_failed",
                        f"Retry failed for chunk {i + 1}/{len(chunks)} ({exc}) - keeping original text",
                    )
                translated_parts[i] = main_content
                pending_addressing_by_index.pop(i, None)
                pending_relationships_by_index.pop(i, None)
                _save_chunk_checkpoint(i, False)
                continue

            kind, value = retry_result
            if kind == 'empty':
                translated_parts[i] = value
                chunk_succeeded = True
                failed_indices.discard(i)
                stats.failed_chunks = len(failed_indices)
            elif kind == 'editor_failed':
                preserved = getattr(value, "draft_translation", "")
                translated_parts[i] = clean_translated_text(preserved, target_language=target_language) or main_content
                review_required_indices.add(i)
                stats.review_required_chunks = (
                    baseline_review_required + len(review_required_indices)
                )
                failed_indices.discard(i)
                stats.failed_chunks = len(failed_indices)
                _save_chunk_checkpoint(
                    i, True, value, quality_status="review_required",
                )
                continue
            elif value is not None:
                quality_status = getattr(value, "quality_status", "passed")
                if _INNER_BLANK_LINE_REGEX.search(main_content.strip()):
                    cleaned = value.strip('\r\n')
                else:
                    cleaned = clean_translated_text(value, target_language=target_language)
                cleaned = strip_hallucinated_markup(
                    cleaned, chunks[i].get('main_content', ''), keep_emphasis)
                cleaned = reattach_paragraph_closing_punctuation(
                    cleaned, chunks[i].get('main_content', ''))
                translated_parts[i] = cleaned
                residue = detect_blocking_residue(
                    _without_markers(main_content), _without_markers(cleaned),
                    source_language, target_language)
                if residue is not None:
                    # Still source text after the retry: keep the answer, the
                    # chunk stays failed for a resume.
                    if log_callback:
                        log_callback(
                            "source_residue_kept",
                            f"⚠️ Chunk {i + 1}/{len(chunks)}: "
                            f"{residue_log_message(residue, source_language)} - "
                            "segment stays failed"
                        )
                else:
                    chunk_succeeded = True
                    failed_indices.discard(i)
                    stats.failed_chunks = len(failed_indices)
                    if quality_status == "review_required":
                        review_required_indices.add(i)
                        stats.review_required_chunks = (
                            baseline_review_required + len(review_required_indices)
                        )
                    if log_callback:
                        log_callback(
                            "failed_chunk_retry_success",
                            f"Failed plain-text chunk {i + 1}/{len(chunks)} translated successfully on retry.",
                        )
            else:
                translated_parts[i] = main_content

            if chunk_succeeded:
                _commit_context_state(i)
            else:
                pending_addressing_by_index.pop(i, None)
                pending_relationships_by_index.pop(i, None)
            _save_chunk_checkpoint(
                i,
                chunk_succeeded,
                editor_error=value,
                quality_status=(
                    getattr(value, "quality_status", "passed")
                    if chunk_succeeded else "not_checked"
                ),
                execution_failure_class=(None if chunk_succeeded else "translation"),
            )
            if stats_callback:
                stats_callback(stats.to_dict())

    # Any None left (shouldn't happen) falls back to empty string.
    safe_parts = [p if p is not None else "" for p in translated_parts]
    return _reassemble(segments, safe_parts, source), stats, False
