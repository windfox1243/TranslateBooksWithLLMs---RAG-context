"""
FB2 translation through the placeholder pipeline.

Pipeline (same machinery as DOCX and EPUB):
1. Parse the FB2 file and collect its translatable leaf blocks
   (:mod:`src.core.fb2.document`).
2. Join the blocks into an HTML-like string, replace its tags with
   placeholders (TagPreserver) and chunk it (HtmlChunker).
3. Translate the chunks with the checkpointed XHTML chunk loop (resume,
   interruption, progress, parallel workers, fallbacks). Every block is a
   ``<p>`` line, so the block-by-block fallback never moves text from one
   FB2 element into another.
4. Restore the tags, write each translated block back into the XML tree, set
   ``<lang>`` to the target language and save UTF-8.

Ported from upstream hydropix/TranslateBooksWithLLMs 75bd2c4b and adapted to
the fork's chunk loop (``_translate_all_chunks_with_checkpoint``).
"""

import os
from typing import Any, Callable, Dict, Optional

from .document import (
    Fb2Error,
    apply_translations,
    build_translation_html,
    parse_fb2,
    serialize_fb2,
    set_document_language,
    split_translated_html,
)


def _target_language_code(target_language: str) -> str:
    from src.core.epub.lang_support import get_language_code
    return get_language_code(target_language) or target_language


def _placeholder_prompt_options(prompt_options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Prompt options with Plain Text Mode turned off (FB2 needs placeholders)."""
    options = dict(prompt_options or {})
    options.pop('plain_text_mode', None)
    return options


def _load_resume_state(checkpoint_manager, translation_id, file_href, chunks,
                       global_tag_map, log: Callable[[str, str], None]):
    """The saved partial state of this file, when it still describes it.

    The fresh chunking is deterministic, so a state whose chunks or tag map
    differ was written for another file (or another chunk size) and is not
    replayed.
    """
    if not (checkpoint_manager and translation_id):
        return None
    state = checkpoint_manager.load_xhtml_partial_state(translation_id, file_href)
    if state is None:
        return None
    same_chunks = ([c.get('text') for c in state.chunks or []]
                   == [c.get('text') for c in chunks])
    if not same_chunks or state.global_tag_map != global_tag_map:
        log("fb2_resume_ignored",
            "⚠️ Checkpoint does not match this FB2 file; starting over")
        return None
    log("fb2_resume_detected",
        f"📂 Resuming FB2 translation from chunk "
        f"{state.current_chunk_index}/{len(state.chunks)}")
    return state


async def translate_fb2_file(
    input_filepath: str,
    output_filepath: str,
    source_language: str,
    target_language: str,
    model_name: str,
    llm_client: Any,
    max_tokens_per_chunk: int = 450,
    log_callback: Optional[Callable] = None,
    stats_callback: Optional[Callable] = None,
    prompt_options: Optional[Dict] = None,
    max_retries: int = 1,
    context_manager: Optional[Any] = None,
    check_interruption_callback: Optional[Callable] = None,
    checkpoint_manager: Optional[Any] = None,
    translation_id: Optional[str] = None,
    parallel_workers: int = 1,
    bilingual: bool = False,
    continuation_base_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate a complete FB2 file.

    Refinement is not done here (it is reported as unsupported for FB2
    input). Plain Text Mode is ignored: FB2 always goes through placeholders,
    which is what keeps its inline markup and note links.

    Args:
        input_filepath / output_filepath: Source FB2 and the FB2 to write.
        source_language / target_language / model_name: Translation settings.
        llm_client: LLM client to use (owned by the caller).
        max_tokens_per_chunk: Chunk size budget.
        log_callback / stats_callback / check_interruption_callback: Job hooks.
        prompt_options: Prompt options (Plain Text Mode is dropped).
        max_retries: Max translation retries per chunk.
        context_manager: Adaptive context manager (optional).
        checkpoint_manager / translation_id: Partial state for resume.
        parallel_workers: Concurrent chunks.
        bilingual: Keep each body text block and add its translation after it.
        continuation_base_id: Forwarded to the chunk loop for job chains.

    Returns:
        Dict with success, stats, output_path (and interrupted when stopped).
        ``success`` is False when a chunk kept its source text, so the job is
        reported as partial and stays resumable.
    """
    from src.core.epub.container import TranslationContainer
    from src.core.epub.html_chunker import HtmlChunker
    from src.core.epub.translation_metrics import TranslationMetrics
    from src.core.epub.xhtml_translator import _translate_all_chunks_with_checkpoint

    def log(event: str, message: str) -> None:
        if log_callback:
            log_callback(event, message)

    with open(input_filepath, 'rb') as f:
        raw = f.read()
    try:
        document = parse_fb2(raw)
    except Fb2Error as e:
        raise ValueError(f"Could not read the FB2 file: {e}") from e
    log("fb2_parsed", f"FB2 ({document.source_encoding}): "
                      f"{len(document.blocks)} text blocks to translate")

    file_href = os.path.basename(input_filepath)
    container = TranslationContainer()
    preserver = container.tag_preserver

    html = build_translation_html(document.blocks)
    text, global_tag_map = preserver.preserve_tags(html) if document.blocks else ('', {})
    placeholder_format = (preserver.placeholder_format.prefix,
                          preserver.placeholder_format.suffix)
    chunks = HtmlChunker(max_tokens=max_tokens_per_chunk).chunk_html_with_placeholders(
        text, global_tag_map)
    log("chunks_created", f"Created {len(chunks)} chunks")

    translated_chunks = []
    start_index = 0
    failed_chunk_indices = []
    stats = TranslationMetrics()
    resume_state = _load_resume_state(checkpoint_manager, translation_id,
                                      file_href, chunks, global_tag_map, log)
    if resume_state is not None:
        translated_chunks = list(resume_state.translated_chunks)
        start_index = resume_state.current_chunk_index
        failed_chunk_indices = list(resume_state.failed_chunk_indices or [])
        if resume_state.stats:
            stats = TranslationMetrics.from_dict(resume_state.stats)
    stats.total_chunks = len(chunks)

    if chunks:
        translated_chunks, stats, interrupted = await _translate_all_chunks_with_checkpoint(
            chunks=chunks,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            llm_client=llm_client,
            max_retries=max_retries,
            context_manager=context_manager,
            placeholder_format=placeholder_format,
            log_callback=log_callback,
            stats_callback=stats_callback,
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            file_href=file_href,
            file_path=input_filepath,
            check_interruption_callback=check_interruption_callback,
            start_chunk_index=start_index,
            translated_chunks=translated_chunks,
            global_tag_map=global_tag_map,
            stats=stats,
            prompt_options=_placeholder_prompt_options(prompt_options),
            global_total_chunks=len(chunks),
            global_completed_chunks=len(translated_chunks),
            parallel_workers=parallel_workers,
            failed_chunk_indices=failed_chunk_indices,
            continuation_base_id=continuation_base_id,
        )
        if interrupted:
            log("fb2_interrupted", "FB2 translation interrupted - state saved")
            return {'success': False, 'stats': stats.to_dict(), 'output_path': None,
                    'interrupted': True}

        restored = preserver.restore_tags(''.join(translated_chunks), global_tag_map)
        failed_blocks = apply_translations(document, split_translated_html(restored),
                                           bilingual=bilingual)
        if failed_blocks:
            log("fb2_blocks_kept",
                f"⚠️ {len(failed_blocks)} of {len(document.blocks)} FB2 blocks could not "
                f"be rebuilt from the translation and keep their source text")
    else:
        log("no_content", "No content to translate")

    if not set_document_language(document.root, _target_language_code(target_language)):
        log("fb2_no_lang", "⚠️ No <title-info><lang> element; language not updated")

    with open(output_filepath, 'wb') as f:
        f.write(serialize_fb2(document))
    log("file_saved", f"FB2 saved to {output_filepath}")

    success = stats.failed_chunks == 0
    if success and checkpoint_manager and translation_id:
        # Every chunk is translated: the partial state has nothing left to
        # resume. A state that still lists failed chunks is kept, so a resume
        # retries them instead of starting over.
        try:
            checkpoint_manager.delete_xhtml_partial_state(translation_id, file_href)
        except Exception:
            pass

    return {
        'success': success,
        'stats': stats.to_dict(),
        'output_path': output_filepath,
    }
