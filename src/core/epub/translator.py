"""
EPUB translation orchestration using generic orchestrator

This module coordinates the translation pipeline for EPUB files using the
unified generic orchestrator approach:
1. Extract EPUB to temp directory
2. Parse each XHTML file
3. Translate each document using GenericTranslationOrchestrator
4. Save the modified EPUB

Refactored to use the same pattern as DOCX for consistency and maintainability.
"""
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import unquote

import aiofiles
from lxml import etree

from src.config import (
    ADAPTIVE_CONTEXT_INITIAL_THINKING,
    API_ENDPOINT,
    ATTRIBUTION_ENABLED,
    DEFAULT_MODEL,
    EPUB_SCRIPT_NORMALIZATION_ENABLED,
    EPUB_TRANSLATE_METADATA_ENABLED,
    GENERATOR_NAME,
    GENERATOR_SOURCE,
    MAX_TOKENS_PER_CHUNK,
    MAX_TRANSLATION_ATTEMPTS,
    NAMESPACES,
    THINKING_MODELS,
)
from src.utils.security import safe_extract_zip

from ..common.translation_orchestrator import GenericTranslationOrchestrator
from ..context_optimizer import (
    CONTEXT_STEP,
    INITIAL_CONTEXT_SIZE,
    MAX_CONTEXT_SIZE,
    AdaptiveContextManager,
)
from ..post_processor import clean_residual_tag_placeholders
from .cjk_typography import apply_script_normalization_to_epub_directory
from .epub_translation_adapter import EpubTranslationAdapter
from .html_utils import is_text_free_chunk
from .lang_support import apply_target_language_to_xhtml_directory, get_language_code
from .metadata_translator import translate_opf_metadata
from .package_locator import find_opf_file
from .rtl_support import apply_rtl_to_epub_directory, is_rtl_language


async def translate_epub_file(
    input_filepath: str,
    output_filepath: str,
    source_language: Optional[str] = None,
    target_language: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    cli_api_endpoint: str = API_ENDPOINT,
    log_callback: Optional[Callable] = None,
    stats_callback: Optional[Callable] = None,
    check_interruption_callback: Optional[Callable] = None,
    llm_provider: str = "ollama",
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openrouter_api_key: Optional[str] = None,
    mistral_api_key: Optional[str] = None,
    deepseek_api_key: Optional[str] = None,
    poe_api_key: Optional[str] = None,
    nim_api_key: Optional[str] = None,
    context_window: int = 2048,
    auto_adjust_context: bool = True,
    min_chunk_size: int = 5,
    checkpoint_manager=None,
    translation_id: Optional[str] = None,
    resume_from_index: int = 0,
    prompt_options: Optional[Dict] = None,
    max_tokens_per_chunk: int = MAX_TOKENS_PER_CHUNK,
    max_attempts: int = None,
    bilingual: bool = False,
    parallel_workers: int = 1,
    continuation_base_id: Optional[str] = None,
) -> bool:
    """
    Translate an EPUB file using LLM with generic orchestrator.

    This implementation uses the unified translation pipeline:
    1. Extract EPUB to temp directory
    2. Parse manifest and get content files
    3. For each XHTML file:
       - Create EpubTranslationAdapter
       - Create GenericTranslationOrchestrator
       - Translate using unified pipeline
    4. Save translated files
    5. Update metadata
    6. Repackage EPUB

    Args:
        input_filepath: Path to input EPUB
        output_filepath: Path to output EPUB
        source_language: Source language
        target_language: Target language
        model_name: LLM model name
        cli_api_endpoint: API endpoint
        log_callback: Logging callback
        stats_callback: Statistics callback
        check_interruption_callback: Interruption check callback
        llm_provider: LLM provider (ollama/gemini/openai/openrouter/mistral/deepseek/poe)
        gemini_api_key: Gemini API key
        openai_api_key: OpenAI API key
        openrouter_api_key: OpenRouter API key
        mistral_api_key: Mistral API key
        deepseek_api_key: DeepSeek API key
        poe_api_key: Poe API key
        nim_api_key: NVIDIA NIM API key
        context_window: Context window size for LLM
        auto_adjust_context: Auto-adjust context based on model
        min_chunk_size: Minimum chunk size
        checkpoint_manager: Checkpoint manager for resume functionality
        translation_id: ID of the translation job
        resume_from_index: Index to resume from (file index)
        prompt_options: Optional dict with prompt customization options
        max_tokens_per_chunk: Maximum tokens per chunk
        max_attempts: Maximum translation attempts per chunk
        bilingual: Enable bilingual translation mode
    """
    # Validate input file
    if not os.path.exists(input_filepath):
        err_msg = f"ERROR: Input EPUB file '{input_filepath}' not found."
        if log_callback:
            log_callback("epub_input_file_not_found", err_msg)
        return False

    # Use default MAX_TRANSLATION_ATTEMPTS if not provided
    if max_attempts is None:
        max_attempts = MAX_TRANSLATION_ATTEMPTS

    # Add bilingual option to prompt_options
    if bilingual:
        if prompt_options is None:
            prompt_options = {}
        prompt_options['bilingual'] = True

    # Determine initial context size based on model type
    is_known_thinking_model = any(tm in model_name.lower() for tm in THINKING_MODELS)
    if auto_adjust_context:
        if is_known_thinking_model:
            initial_context = ADAPTIVE_CONTEXT_INITIAL_THINKING
        else:
            initial_context = INITIAL_CONTEXT_SIZE
    else:
        initial_context = context_window

    from src.core.llm.runtime import build_draft_and_editor_clients
    prompt_options = dict(prompt_options or {})
    credentials = {
        "gemini_api_key": gemini_api_key,
        "openai_api_key": openai_api_key,
        "openrouter_api_key": openrouter_api_key,
        "mistral_api_key": mistral_api_key,
        "deepseek_api_key": deepseek_api_key,
        "poe_api_key": poe_api_key,
        "nim_api_key": nim_api_key,
    }
    llm_client, editor_llm_client, _, editor_spec = build_draft_and_editor_clients(
        draft_provider=llm_provider,
        draft_model=model_name,
        draft_endpoint=cli_api_endpoint,
        prompt_options=prompt_options,
        credentials=credentials,
        context_window=initial_context,
        log_callback=log_callback,
    )
    editor_provider = editor_spec.provider
    editor_model = editor_spec.model
    prompt_options.update({
        "_editor_llm_client": editor_llm_client,
        "editor_provider_resolved": editor_provider,
        "editor_model_resolved": editor_model,
        "llm_provider": llm_provider,
        "model": model_name,
        "translation_id": translation_id,
        "file_type": "epub",
    })

    # Resolve effective parallel workers (local providers are forced back to 1).
    # translate_file() already logged the effective count; this re-resolve is
    # idempotent and covers the direct-call path (CLI EPUB goes through here).
    from src.config import resolve_parallel_workers
    parallel_workers = resolve_parallel_workers(llm_provider, parallel_workers)

    # Create adaptive context manager
    context_manager = _create_context_manager(
        llm_provider=llm_provider,
        auto_adjust_context=auto_adjust_context,
        initial_context=initial_context,
        is_thinking_model=is_known_thinking_model,
        log_callback=log_callback
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # 1. Extract EPUB
            _extract_epub(input_filepath, temp_dir, log_callback)

            # 2. Parse manifest
            manifest_data = _parse_epub_manifest(temp_dir, log_callback)

            # Count chunks while every XHTML file still contains the original
            # source text. On resume, completed files are restored as target-
            # language XHTML below; counting after that restoration changes
            # token totals and shifts global checkpoint/context indices.
            plain_text_mode = bool(
                prompt_options and prompt_options.get('plain_text_mode')
            )
            chapter_mode = bool(
                prompt_options and prompt_options.get('chapter_mode')
            )
            source_chunk_counts = await _precount_chunks(
                manifest_data['content_files'],
                manifest_data['opf_dir'],
                max_tokens_per_chunk,
                log_callback,
                plain_text_mode=plain_text_mode,
                chapter_mode=chapter_mode,
                keep_emphasis=_keeps_emphasis(prompt_options),
            )

            # 2.5. Restore checkpoint if resuming
            restored_docs = {}
            if checkpoint_manager and translation_id and resume_from_index > 0:
                restored_docs = await _restore_checkpoint_files(
                    checkpoint_manager, translation_id, temp_dir,
                    resume_from_index, manifest_data['opf_dir'], log_callback
                )

            # 3. Translate all files using orchestrator
            results = await _process_all_content_files(
                content_files=manifest_data['content_files'],
                opf_dir=manifest_data['opf_dir'],
                temp_dir=temp_dir,
                source_language=source_language,
                target_language=target_language,
                model_name=model_name,
                llm_client=llm_client,
                max_tokens_per_chunk=max_tokens_per_chunk,
                max_attempts=max_attempts,
                context_manager=context_manager,
                translation_id=translation_id,
                resume_from_index=resume_from_index,
                checkpoint_manager=checkpoint_manager,
                log_callback=log_callback,
                stats_callback=stats_callback,
                check_interruption_callback=check_interruption_callback,
                prompt_options=prompt_options,
                restored_docs=restored_docs,
                parallel_workers=parallel_workers,
                precomputed_chunk_counts=source_chunk_counts,
                continuation_base_id=continuation_base_id,
            )

            # 4. Save translated files
            await _save_translated_files(
                parsed_xhtml_docs=results['parsed_docs'],
                log_callback=log_callback
            )

            # 4.5. Update NCX table-of-contents labels from translated XHTML
            # headings. This preserves <content src="..."> jump targets while
            # localizing the reader's side-panel TOC for EPUB2 books.
            _update_ncx_toc_labels_from_translated_docs(
                opf_dir=manifest_data['opf_dir'],
                parsed_xhtml_docs=results['parsed_docs'],
                log_callback=log_callback
            )

            # 4.6. Update the EPUB3 navigation document (nav.xhtml) TOC links
            # the same way. EPUB3 readers build their TOC from this document
            # rather than the NCX, so without this step the side-panel keeps the
            # source-language titles even though the body is translated.
            _update_nav_toc_labels_from_translated_docs(
                opf_dir=manifest_data['opf_dir'],
                opf_tree=manifest_data['opf_tree'],
                parsed_xhtml_docs=results['parsed_docs'],
                log_callback=log_callback
            )

            # 5. Update metadata
            _update_epub_metadata(
                opf_tree=manifest_data['opf_tree'],
                opf_path=manifest_data['opf_path'],
                target_language=target_language
            )

            # 5.5. Localize the packaging metadata (OPF dc:title/dc:description
            # and every NCX docTitle), which readers show on the library shelf
            # and in the book-information panel.
            #
            # Ordering rationale — DO NOT REORDER THIS AND STEP 6.6:
            #   - after 5 (_update_epub_metadata): that call appends the
            #     attribution signature to dc:description, and this pass has to
            #     strip it before sending and re-append it afterwards, so the
            #     signature must already be there.
            #   - BEFORE 6.6 (apply_script_normalization_to_epub_directory):
            #     both passes write the OPF, from two *different* trees — 6.6
            #     re-parses the OPF from disk. Writing our in-memory
            #     `manifest_data['opf_tree']` after 6.6 has written its own tree
            #     would silently revert 6.6's font-override meta removal and its
            #     page-progression-direction reset. Running first means 6.6
            #     re-reads a file that already carries the translated metadata,
            #     and its NCX xml:lang write preserves our docTitle for the same
            #     reason.
            #
            # Guarded like 6.6: metadata localization is a nice-to-have relative
            # to the translated text and must never fail an otherwise-successful
            # job. The module already swallows its own failures; this is the
            # belt-and-braces guard for anything it did not anticipate.
            if EPUB_TRANSLATE_METADATA_ENABLED:
                try:
                    await translate_opf_metadata(
                        opf_tree=manifest_data['opf_tree'],
                        opf_path=manifest_data['opf_path'],
                        opf_dir=manifest_data['opf_dir'],
                        source_language=source_language,
                        target_language=target_language,
                        llm_client=llm_client,
                        model_name=model_name,
                        log_callback=log_callback
                    )
                except Exception as e_meta:
                    if log_callback:
                        log_callback("epub_metadata_translation_failed",
                                     f"⚠️ Packaging metadata localization "
                                     f"failed and was skipped: {e_meta}")

            # 6. Apply RTL/LTR layout based on source and target languages
            # This handles RTL->RTL, LTR->RTL, RTL->LTR, and LTR->LTR transitions
            if log_callback:
                if is_rtl_language(target_language):
                    log_callback("epub_rtl_start", f"🔄 Applying RTL layout for {target_language}...")
                elif is_rtl_language(source_language):
                    log_callback("epub_rtl_start", f"🔄 Resetting to LTR layout (translating from {source_language})...")

            rtl_result = apply_rtl_to_epub_directory(temp_dir, target_language, source_language)

            if log_callback:
                if rtl_result.get('was_transition'):
                    # RTL -> LTR transition
                    log_callback("epub_ltr_applied",
                               f"✅ LTR reset applied: {rtl_result['css_removed']} files cleaned, "
                               f"text direction set to left-to-right")
                elif rtl_result['is_rtl']:
                    # Applied RTL styles
                    log_callback("epub_rtl_applied",
                               f"✅ RTL support applied: {rtl_result['css_injected']} files updated, "
                               f"OPF progression: {'RTL' if rtl_result['opf_updated'] else 'unchanged'}")

            # 6.5. Update <html lang="..."> on every XHTML to the target language
            # so that e-readers apply the correct hyphenation, dictionary and TTS.
            # Runs after RTL apply so it is the final authority on lang attributes.
            apply_target_language_to_xhtml_directory(
                temp_dir, target_language, log_callback=log_callback
            )

            # 6.6. Neutralize source-script (CJK) typography left over from the
            # original stylesheet/packaging (font stacks, indent, leading,
            # writing mode, reader-specific font-override metas).
            #
            # Ordering rationale:
            #   - after 5 (_update_epub_metadata): that call performs the
            #     pipeline's single OPF write; running later means our OPF
            #     edits are not overwritten.
            #   - after 5.5 (translate_opf_metadata), and this must not be
            #     swapped: that pass writes the *in-memory* opf_tree while this
            #     one re-parses the OPF from disk, so running it first would
            #     have its meta removal and progression reset overwritten. See
            #     the longer note at step 5.5.
            #   - after 6 (apply_rtl_to_epub_directory): that pass injects
            #     <style> blocks and may set page-progression-direction.
            #     Running later makes this pass the final authority on
            #     writing-mode and progression direction, and lets it
            #     neutralize anything the RTL pass injected.
            #   - after 6.5 (apply_target_language_to_xhtml_directory): that
            #     pass rewrites every XHTML root's lang attributes; running
            #     later avoids two passes re-serializing the same files in an
            #     interleaved way.
            #   - before 7 (_repackage_epub): obviously.
            #
            # Wrapped in its own try/except: this pass is cosmetic relative to
            # the translated text and must never fail an otherwise-successful
            # job, even on a failure its own internal per-file guards did not
            # anticipate (e.g. an OSError while walking the directory).
            if EPUB_SCRIPT_NORMALIZATION_ENABLED:
                try:
                    norm_result = apply_script_normalization_to_epub_directory(
                        temp_dir, source_language, target_language,
                        log_callback=log_callback
                    )
                    _log_script_normalization(norm_result, log_callback)
                except Exception as e_norm:
                    if log_callback:
                        log_callback("epub_script_norm_failed",
                                     f"⚠️ Source-script typography normalization "
                                     f"failed and was skipped: {e_norm}")

            # 7. Repackage EPUB. If translation was paused, write to a `[partial] `
            # filename so users can tell partial outputs from completed ones at a glance.
            from src.utils.file_utils import (
                find_partial_output_paths,
                get_partial_output_path,
            )
            if results.get('was_interrupted'):
                partial_path = get_partial_output_path(output_filepath)
                if log_callback:
                    log_callback("epub_partial_output_marked",
                                 f"💾 Partial EPUB will be saved as: {os.path.basename(partial_path)}")
                output_filepath = partial_path

            _repackage_epub(
                temp_dir=temp_dir,
                output_filepath=output_filepath,
                log_callback=log_callback)

            # On successful (non-interrupted) save, remove any leftover [partial ...]
            # siblings from previous interrupted runs targeting this same output.
            if not results.get('was_interrupted'):
                for stale in find_partial_output_paths(output_filepath):
                    try:
                        os.remove(stale)
                        if log_callback:
                            log_callback("epub_partial_cleanup",
                                         f"🗑️ Removed stale partial: {os.path.basename(stale)}")
                    except OSError as e:
                        if log_callback:
                            log_callback("epub_partial_cleanup_failed",
                                         f"⚠️ Could not remove stale partial {os.path.basename(stale)}: {e}")

            # 7. Final summary
            if log_callback:
                if results['failed_files']:
                    log_callback(
                        "epub_save_partial",
                        f"⚠️ EPUB saved with {results['failed_files']} incomplete file(s). "
                        "Resume the checkpoint to retry untranslated chunks.",
                    )
                else:
                    log_callback(
                        "epub_save_success",
                        f"✅ EPUB translation complete: {results['completed_files']} files translated",
                    )

                # Log layout status
                if is_rtl_language(target_language):
                    log_callback("epub_rtl_complete",
                               f"📖 EPUB ready for RTL reading: text direction is right-to-left")
                elif is_rtl_language(source_language):
                    log_callback("epub_ltr_complete",
                               f"📖 EPUB ready for LTR reading: text direction reset to left-to-right")

            return (
                not results.get('was_interrupted')
                and results.get('failed_files', 0) == 0
            )

        except Exception as e_epub:
            # Re-raise RateLimitError to trigger auto-pause
            from src.core.llm.exceptions import RateLimitError
            if isinstance(e_epub, RateLimitError):
                raise
            err_msg = f"MAJOR ERROR processing EPUB '{input_filepath}': {e_epub}"
            if log_callback:
                log_callback("epub_major_error", err_msg)
                import traceback
                log_callback("epub_major_error_traceback", traceback.format_exc())
            return False


# === Private Helper Functions ===

def _log_script_normalization(norm: dict, log_callback: Optional[Callable]) -> None:
    """Emit the user-visible log lines for step 6.6's result dict.

    Factored out of translate_epub_file (already long) rather than inlined at
    the call site. See apply_script_normalization_to_epub_directory's
    docstring for the exact keys of `norm`.
    """
    if not log_callback or not norm['applied']:
        return

    log_callback("epub_script_normalized",
                 f"🔤 Source-script typography neutralized: "
                 f"{norm['css_files_rewritten']} stylesheet(s), "
                 f"{norm['style_elements_rewritten']} <style> block(s), "
                 f"{norm['style_attributes_rewritten']} inline style(s)")

    if norm['progression_direction_reset']:
        log_callback("epub_script_norm_progression_reset",
                     "📖 Page progression reset to left-to-right")

    if norm['opf_metas_removed']:
        log_callback("epub_script_norm_opf_metas_removed",
                     f"🧹 Removed {norm['opf_metas_removed']} reader-specific "
                     f"font override(s)")

    if norm['embedded_font_bytes'] > 1_000_000:
        embedded_mb = norm['embedded_font_bytes'] / (1024 * 1024)
        log_callback("epub_script_norm_fonts_orphaned",
                     f"ℹ️ {embedded_mb:.1f} MB of source-script fonts remain "
                     f"embedded and are no longer referenced")

    if norm['encoding_fallbacks']:
        log_callback("epub_script_norm_encoding_fallback",
                     f"⚠️ {norm['encoding_fallbacks']} stylesheet(s) had their "
                     f"encoding guessed while reading")

    if norm['errors']:
        log_callback("epub_script_norm_errors",
                     f"⚠️ {norm['errors']} error(s) occurred while normalizing "
                     f"source-script typography")


def _extract_epub(input_filepath: str, temp_dir: str, log_callback: Optional[Callable] = None) -> None:
    """Extract EPUB to temporary directory."""
    if log_callback:
        log_callback("epub_extract_start", "Extracting EPUB...")

    with zipfile.ZipFile(input_filepath, 'r') as zip_ref:
        safe_extract_zip(zip_ref, temp_dir)


def _find_opf_file(temp_dir: str) -> Optional[str]:
    """Find the OPF file of an extracted EPUB (the one container.xml names)."""
    return find_opf_file(temp_dir)


def _resolve_content_path(opf_dir: str, content_href: str) -> str:
    """Resolve a manifest href to a filesystem path.

    EPUB hrefs are URLs: spaces and non-ASCII characters are commonly
    percent-encoded ("Chapter%201.xhtml"). They must be unquoted before
    joining, otherwise the file is reported missing and ships untranslated.
    """
    return os.path.normpath(os.path.join(opf_dir, unquote(content_href)))


def _get_content_files_from_spine(spine: etree._Element, manifest: etree._Element) -> list:
    """Extract content file hrefs from spine."""
    content_files = []
    for itemref in spine.findall('.//opf:itemref', namespaces=NAMESPACES):
        idref = itemref.get('idref')
        item = manifest.find(f'.//opf:item[@id="{idref}"]', namespaces=NAMESPACES)
        if item is not None:
            media_type = item.get('media-type')
            href = item.get('href')
            if media_type in ['application/xhtml+xml', 'text/html'] and href:
                content_files.append(href)
    return content_files


def _parse_epub_manifest(temp_dir: str, log_callback: Optional[Callable] = None) -> Dict:
    """
    Parse OPF manifest and extract metadata.

    Args:
        temp_dir: Temporary extraction directory
        log_callback: Optional logging callback

    Returns:
        Dictionary with keys: opf_path, opf_tree, opf_dir, content_files
    """
    # Find OPF file
    opf_path = _find_opf_file(temp_dir)
    if not opf_path:
        raise FileNotFoundError("CRITICAL ERROR: content.opf not found in EPUB.")

    # Parse OPF to get content files
    opf_tree = etree.parse(opf_path)
    opf_root = opf_tree.getroot()
    opf_dir = os.path.dirname(opf_path)

    manifest = opf_root.find('.//opf:manifest', namespaces=NAMESPACES)
    spine = opf_root.find('.//opf:spine', namespaces=NAMESPACES)
    if manifest is None or spine is None:
        raise ValueError("CRITICAL ERROR: manifest or spine missing in EPUB.")

    # Get content files from spine
    content_files = _get_content_files_from_spine(spine, manifest)

    # Manifest hrefs are attacker-controlled, like archive entry names: an
    # absolute href or one climbing out with '../' would make the engine read
    # a host file and write its "translation" back in place. Only documents
    # inside the extracted book are translated or refined.
    # (Ported from upstream fa14e26c.)
    from src.utils.security import is_within_directory

    contained = []
    for href in content_files:
        if is_within_directory(_resolve_content_path(opf_dir, href), temp_dir):
            contained.append(href)
        elif log_callback:
            log_callback(
                "epub_href_outside_book",
                f"Skipping manifest item outside the book: {href!r}",
            )
    content_files = contained

    if log_callback:
        log_callback("epub_files_found", f"Found {len(content_files)} content files to translate.")

    return {
        'opf_path': opf_path,
        'opf_tree': opf_tree,
        'opf_dir': opf_dir,
        'content_files': content_files
    }


def _create_llm_client(
    llm_provider: str,
    model_name: str,
    gemini_api_key: Optional[str],
    openai_api_key: Optional[str],
    openrouter_api_key: Optional[str],
    mistral_api_key: Optional[str],
    deepseek_api_key: Optional[str],
    poe_api_key: Optional[str],
    nim_api_key: Optional[str],
    cli_api_endpoint: str,
    initial_context: int,
    log_callback: Optional[Callable] = None
) -> Any:
    """Create LLM client with specified configuration."""
    from ..llm_client import create_llm_client

    llm_client = create_llm_client(
        llm_provider, gemini_api_key, cli_api_endpoint, model_name,
        openai_api_key, openrouter_api_key, mistral_api_key, deepseek_api_key,
        poe_api_key=poe_api_key,
        nim_api_key=nim_api_key,
        context_window=initial_context,
        log_callback=log_callback
    )

    if llm_client is None:
        if log_callback:
            log_callback("llm_client_error", "ERROR: Could not create LLM client.")

    return llm_client


def _create_context_manager(
    llm_provider: str,
    auto_adjust_context: bool,
    initial_context: int,
    is_thinking_model: bool,
    log_callback: Optional[Callable] = None
) -> Optional[AdaptiveContextManager]:
    """Create adaptive context manager if applicable."""
    context_manager = None
    if llm_provider == "ollama" and auto_adjust_context:
        context_manager = AdaptiveContextManager(
            initial_context=initial_context,
            context_step=CONTEXT_STEP,
            max_context=MAX_CONTEXT_SIZE,
            log_callback=log_callback
        )
        model_type = "thinking" if is_thinking_model else "standard"
        if log_callback:
            log_callback("context_adaptive",
                f"🎯 Adaptive context enabled for EPUB ({model_type} model): starting at {initial_context} tokens, "
                f"max={MAX_CONTEXT_SIZE}, step={CONTEXT_STEP}")

    return context_manager


async def _restore_checkpoint_files(
    checkpoint_manager,
    translation_id: str,
    temp_dir: str,
    resume_from_index: int,
    opf_dir: str,
    log_callback: Optional[Callable] = None
) -> Dict[str, etree._Element]:
    """
    Restore previously translated files from checkpoint.

    Args:
        checkpoint_manager: Checkpoint manager instance
        translation_id: Translation job ID
        temp_dir: Temporary directory
        resume_from_index: Index to resume from
        opf_dir: OPF directory
        log_callback: Logging callback

    Returns:
        Dictionary of file_path → doc_root for restored files
    """
    restored_docs = {}

    if log_callback:
        log_callback("epub_restore_checkpoint",
                    f"Restoring {resume_from_index} previously translated files from checkpoint...")

    restore_success = checkpoint_manager.restore_epub_files(
        translation_id=translation_id,
        work_dir=Path(temp_dir)
    )

    if not restore_success:
        if log_callback:
            log_callback("epub_restore_warning",
                         "Warning: Could not restore all files from checkpoint. Translation will continue from scratch.")
        return restored_docs

    # Parse restored files
    checkpoint_files_dir = checkpoint_manager.uploads_dir / translation_id / "translated_files"

    if not checkpoint_files_dir.exists():
        if log_callback:
            log_callback("epub_restore_no_files", "⚠️ No translated files found in checkpoint")
        return restored_docs

    restored_count = 0
    for saved_file in checkpoint_files_dir.rglob('*'):
        if not saved_file.is_file():
            continue

        # Get relative path from checkpoint storage
        rel_path = saved_file.relative_to(checkpoint_files_dir)
        rel_path_str = str(rel_path).replace('\\', '/')

        # Calculate absolute path in temp_dir
        file_path_abs = os.path.normpath(os.path.join(temp_dir, rel_path_str))

        # Fallback for old checkpoints
        if not os.path.exists(file_path_abs):
            file_path_abs = os.path.normpath(os.path.join(opf_dir, rel_path_str))
            if log_callback:
                log_callback("epub_restore_fallback",
                           f"🔄 Using fallback path for old checkpoint: {rel_path_str}")

        try:
            async with aiofiles.open(file_path_abs, 'r', encoding='utf-8') as f:
                restored_content = await f.read()

            parser = etree.XMLParser(encoding='utf-8', recover=True, remove_blank_text=False)
            doc_root = etree.fromstring(restored_content.encode('utf-8'), parser)
            restored_docs[file_path_abs] = doc_root
            restored_count += 1

            if log_callback:
                log_callback("epub_restore_file_parsed",
                           f"📄 Restored file {restored_count}: {rel_path_str}")
        except Exception as e:
            if log_callback:
                log_callback("epub_restore_parse_error",
                             f"⚠️ Warning: Could not parse restored file {rel_path_str}: {e}")

    if log_callback:
        log_callback("epub_restore_success",
                    f"✅ Successfully restored {len(restored_docs)} files from checkpoint")

    return restored_docs


async def _reparse_unmodified(file_path: str, fallback_root):
    """Parse ``file_path`` again as it is on disk, or return ``fallback_root``.

    Used to write a failed file back unmodified: the tree the pipeline worked
    on has been edited in place. If the file cannot be read again, the
    worked-on tree is still better than losing the file.
    """
    try:
        async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
            content = await f.read()
        parser = etree.XMLParser(encoding='utf-8', recover=True, remove_blank_text=False)
        return etree.fromstring(content.encode('utf-8'), parser)
    except Exception:
        return fallback_root


async def _translate_single_xhtml_file(
    file_path: str,
    content_href: str,
    source_language: str,
    target_language: str,
    model_name: str,
    llm_client: Any,
    max_tokens_per_chunk: int,
    max_attempts: int,
    context_manager: Optional[AdaptiveContextManager],
    log_callback: Optional[Callable],
    prompt_options: Optional[Dict],
    stats_callback: Optional[Callable] = None,
    checkpoint_manager: Optional[Any] = None,
    translation_id: Optional[str] = None,
    check_interruption_callback: Optional[Callable] = None,
    global_total_chunks: Optional[int] = None,
    global_completed_chunks: Optional[int] = None,
    parallel_workers: int = 1,
    continuation_base_id: Optional[str] = None,
) -> Tuple[Optional[etree._Element], bool, Any]:
    """
    Translate a single XHTML file using GenericTranslationOrchestrator.
    Now supports resume from partial state.

    Args:
        file_path: Path to XHTML file
        content_href: Content href (for logging)
        source_language: Source language
        target_language: Target language
        model_name: Model name
        llm_client: LLM client instance
        max_tokens_per_chunk: Max tokens per chunk
        max_attempts: Max translation attempts
        context_manager: Optional context manager
        log_callback: Logging callback
        prompt_options: Prompt options
        stats_callback: Optional stats callback
        checkpoint_manager: Optional checkpoint manager for partial state
        translation_id: Optional translation ID for checkpointing
        check_interruption_callback: Optional interruption check callback

    Returns:
        (doc_root, success, stats)
    """
    if not os.path.exists(file_path):
        if log_callback:
            log_callback("epub_file_not_found", f"WARNING: File '{content_href}' not found, skipped.")
        return None, False, None

    # === VÉRIFIER SI REPRISE DEPUIS ÉTAT PARTIEL ===
    resume_state = None
    if checkpoint_manager and translation_id:
        resume_state = checkpoint_manager.load_xhtml_partial_state(
            translation_id, content_href
        )

        if resume_state:
            if log_callback:
                log_callback("xhtml_resume_detected",
                    f"📂 Resuming '{content_href}' from chunk {resume_state.current_chunk_index}/{len(resume_state.chunks)}")

    try:
        # Parse XHTML file
        async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
            content = await f.read()

        parser = etree.XMLParser(encoding='utf-8', recover=True, remove_blank_text=False)
        doc_root = etree.fromstring(content.encode('utf-8'), parser)

        # Create adapter and orchestrator
        adapter = EpubTranslationAdapter()
        orchestrator = GenericTranslationOrchestrator(adapter)

        # Translate using generic pipeline WITH resume support
        success, stats = await orchestrator.translate(
            source=doc_root,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            llm_client=llm_client,
            max_tokens_per_chunk=max_tokens_per_chunk,
            log_callback=log_callback,
            context_manager=context_manager,
            max_retries=max_attempts,
            prompt_options=prompt_options,
            stats_callback=stats_callback,
            # NOUVEAUX PARAMÈTRES
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            file_href=content_href,
            check_interruption_callback=check_interruption_callback,
            resume_state=resume_state,
            global_total_chunks=global_total_chunks,
            global_completed_chunks=global_completed_chunks,
            parallel_workers=parallel_workers,
            continuation_base_id=continuation_base_id,
        )

        return doc_root, success, stats

    except etree.XMLSyntaxError as e:
        if log_callback:
            log_callback("epub_xml_error", f"XML error in '{content_href}': {e}")
        return None, False, None
    except Exception as e:
        # Re-raise RateLimitError to trigger auto-pause
        from src.core.llm.exceptions import RateLimitError
        if isinstance(e, RateLimitError):
            raise
        if log_callback:
            log_callback("epub_file_error", f"Error processing '{content_href}': {e}")
        return None, False, None


class ChunkPrecount(NamedTuple):
    """Chunk counts of the source book, before any file is translated.

    Attributes:
        total_chunks: Chunks of the whole book.
        chunks_per_file: Chunks per content file (0 for a missing or broken file).
        text_free_chunks: Chunks with no translatable character, which the
            chunk loop passes through without an LLM call (placeholder mode
            only; 0 in Plain Text Mode). The job verdict needs them to tell
            "nothing could be translated" from "some units needed no work".
            (Ported from upstream bec5fe93.)
    """

    total_chunks: int
    chunks_per_file: List[int]
    text_free_chunks: int = 0


async def _precount_chunks(
    content_files: list,
    opf_dir: str,
    max_tokens_per_chunk: int,
    log_callback: Optional[Callable] = None,
    plain_text_mode: bool = False,
    chapter_mode: bool = False,
    keep_emphasis: bool = False,
) -> ChunkPrecount:
    """
    Pre-count chunks across all XHTML files for accurate progress tracking.

    When plain_text_mode is True, counts chunks using the plain-text pipeline (paragraphs
    joined by \\n\\n then chunked by TokenChunker) instead of the HTML-aware chunker.
    keep_emphasis extracts the paragraphs with their italics markers, exactly as
    the plain path sends them, so the counts match what is sent.

    Returns:
        A ChunkPrecount (total_chunks, chunks_per_file, text_free_chunks).
    """
    from .epub_translation_adapter import EpubTranslationAdapter

    chunks_per_file = []
    total_chunks = 0
    text_free_chunks = 0

    if log_callback:
        log_callback("epub_precount_start", f"📊 Analyzing {len(content_files)} files for progress tracking...")

    for content_href in content_files:
        file_path = _resolve_content_path(opf_dir, content_href)
        if not os.path.exists(file_path):
            chunks_per_file.append(0)
            continue

        try:
            # Parse file
            async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
                content = await f.read()

            parser = etree.XMLParser(encoding='utf-8', recover=True, remove_blank_text=False)
            doc_root = etree.fromstring(content.encode('utf-8'), parser)

            if plain_text_mode:
                chunk_count = _precount_chunks_plain_text(
                    doc_root,
                    max_tokens_per_chunk,
                    chapter_mode=chapter_mode,
                    keep_emphasis=keep_emphasis,
                )
                chunks_per_file.append(chunk_count)
                total_chunks += chunk_count
                continue

            # Count chunks using adapter
            adapter = EpubTranslationAdapter()
            raw_content, context = adapter.extract_content(doc_root, None)

            if not raw_content or not raw_content.strip():
                chunks_per_file.append(0)
                continue

            text_with_placeholders, structure_map, placeholder_format = adapter.preserve_structure(
                raw_content, context, None
            )

            chunks = adapter.create_chunks(
                text_with_placeholders,
                structure_map,
                max_tokens_per_chunk,
                None,
                chapter_mode=chapter_mode,
            )

            chunk_count = len(chunks)
            chunks_per_file.append(chunk_count)
            total_chunks += chunk_count
            text_free_chunks += sum(
                1 for chunk in chunks
                if is_text_free_chunk(chunk.get('text', ''), placeholder_format)
            )

        except Exception:
            chunks_per_file.append(0)

    if log_callback:
        log_callback("epub_precount_complete",
                     f"📊 Found {total_chunks} total chunks across {len(content_files)} files")

    return ChunkPrecount(total_chunks, chunks_per_file, text_free_chunks)


def _log_emphasis_summary(totals, log_callback) -> None:
    """One book-level line for Plain Text Mode italics (files of this pass)."""
    if not (log_callback and totals and totals.get("source_spans")):
        return
    recovered = totals.get("recovered_spans", 0)
    recovered_note = f"{recovered} recovered from Markdown *...*, " if recovered else ""
    log_callback(
        "plain_text_emphasis_summary",
        f"Italics kept: {totals.get('kept_spans', 0)}/{totals['source_spans']} spans "
        f"({recovered_note}{totals.get('rejected_paragraphs', 0)} paragraphs "
        f"fell back to plain)")


def _keeps_emphasis(prompt_options) -> bool:
    """Plain Text Mode with the keep-italics option on."""
    from src.core.common.plain_text_pipeline import plain_text_keep_emphasis
    return plain_text_keep_emphasis(prompt_options)


def _precount_chunks_plain_text(
    doc_root,
    max_tokens_per_chunk: int,
    chapter_mode: bool = False,
    keep_emphasis: bool = False,
) -> int:
    """
    Count chunks for one XHTML file using the plain-text-mode pipeline.
    Returns 0 on any failure (matches the normal-path behavior).
    """
    try:
        from src.core.common.plain_text_pipeline import build_plain_segments

        from .plain_extractor import extract_plain_paragraphs

        body = doc_root.find('.//{http://www.w3.org/1999/xhtml}body')
        if body is None:
            body = doc_root.find('.//body')
        if body is None:
            return 0

        paragraphs, paragraph_tags, _, _ = extract_plain_paragraphs(
            body, keep_emphasis=keep_emphasis)
        if not paragraphs:
            return 0

        return len(build_plain_segments(
            paragraphs,
            max_tokens_per_chunk,
            paragraph_kinds=paragraph_tags,
            chapter_mode=chapter_mode,
            keep_emphasis=keep_emphasis,
        ))
    except Exception:
        return 0


def _global_stats_payload(total_chunks, completed_chunks, acc, file_stats=None,
                          skipped_chunks=0):
    """Build the EPUB global-stats dict emitted to the progress callback.

    Single source of the cross-file payload shape, shared by the resume-initial
    emit, the per-chunk wrapper, and the post-file emit (which previously each
    rebuilt this ~10-key dict by hand). ``completed_chunks`` / ``total_chunks``
    are computed by the caller (they differ per site); the cumulative counters
    come from ``acc`` (a TranslationMetrics) plus, when given, the current
    file's not-yet-merged ``file_stats`` dict. ``skipped_chunks`` is the
    precount's text-free chunk count, static for a book: the job verdict
    subtracts it before deciding that no unit at all was translated.
    """
    fs = file_stats or {}
    return {
        'total_chunks': total_chunks,
        'skipped_chunks': max(0, int(skipped_chunks or 0)),
        'completed_chunks': completed_chunks,
        'failed_chunks': acc.failed_chunks + fs.get('failed_chunks', 0),
        'token_alignment_used': acc.token_alignment_used + fs.get('token_alignment_used', 0),
        'fallback_used': acc.fallback_used + fs.get('fallback_used', 0),
        'placeholder_errors': acc.placeholder_errors + fs.get('placeholder_errors', 0),
        'processed_chunks': acc.processed_chunks + fs.get('processed_chunks', 0),
        'successful_after_retry': acc.successful_after_retry + fs.get('successful_after_retry', 0),
        'quality_warning_fired': acc.quality_warning_fired or fs.get('quality_warning_fired', False),
        'total_tokens': (acc.total_tokens_processed + acc.total_tokens_generated
                         + fs.get('total_tokens_processed', 0) + fs.get('total_tokens_generated', 0)),
    }


async def _process_all_content_files(
    content_files: list,
    opf_dir: str,
    temp_dir: str,
    source_language: str,
    target_language: str,
    model_name: str,
    llm_client: Any,
    max_tokens_per_chunk: int,
    max_attempts: int,
    context_manager: Optional[AdaptiveContextManager],
    translation_id: Optional[str],
    resume_from_index: int = 0,
    checkpoint_manager=None,
    log_callback: Optional[Callable] = None,
    stats_callback: Optional[Callable] = None,
    check_interruption_callback: Optional[Callable] = None,
    prompt_options: Optional[Dict] = None,
    restored_docs: Optional[Dict[str, etree._Element]] = None,
    parallel_workers: int = 1,
    precomputed_chunk_counts: Optional[Tuple] = None,
    continuation_base_id: Optional[str] = None,
) -> Dict:
    """
    Process all XHTML content files using GenericTranslationOrchestrator.

    Args:
        content_files: List of content file hrefs
        opf_dir: OPF directory path
        temp_dir: Temporary directory
        source_language: Source language
        target_language: Target language
        model_name: Model name
        llm_client: LLM client instance
        max_tokens_per_chunk: Max tokens per chunk
        max_attempts: Max translation attempts
        context_manager: Optional context manager
        translation_id: Optional translation ID
        resume_from_index: Index to resume from
        checkpoint_manager: Optional checkpoint manager
        log_callback: Optional logging callback        stats_callback: Optional stats callback
        check_interruption_callback: Optional interruption check callback
        prompt_options: Optional prompt options
        restored_docs: Restored documents from checkpoint

    Returns:
        Dictionary with processing results
    """
    from .translation_metrics import TranslationMetrics

    # Direct callers may omit the pre-count. The top-level EPUB path computes
    # it before restoring translated checkpoint files, so counts always refer
    # to the source-language documents.
    if precomputed_chunk_counts is None:
        plain_text_mode = bool(
            prompt_options and prompt_options.get('plain_text_mode')
        )
        chapter_mode = bool(
            prompt_options and prompt_options.get('chapter_mode')
        )
        precomputed_chunk_counts = await _precount_chunks(
            content_files,
            opf_dir,
            max_tokens_per_chunk,
            log_callback,
            plain_text_mode=plain_text_mode,
            chapter_mode=chapter_mode,
            keep_emphasis=_keeps_emphasis(prompt_options),
        )
    total_chunks, chunks_per_file = precomputed_chunk_counts[:2]
    chunks_per_file = list(chunks_per_file)
    skipped_chunks = getattr(precomputed_chunk_counts, 'text_free_chunks', 0)

    # The progress denominator is the translation chunk count. In-translation
    # refinement (CLI --refine) is a per-file polish pass reported via logs; it
    # no longer doubles the total.
    effective_total_chunks = total_chunks

    # Start with restored documents
    parsed_xhtml_docs: Dict[str, etree._Element] = restored_docs.copy() if restored_docs else {}
    total_files = len(content_files)
    completed_files = 0
    failed_files = 0
    was_interrupted = False

    # Accumulate translation statistics. On resume, rehydrate the cross-file
    # fallback counters from the checkpoint so the Fallbacks stat card does
    # not restart at zero (issue #180). Per-file metrics are still restored
    # from the partial XHTML state inside xhtml_translator.
    accumulated_stats = TranslationMetrics()
    if (checkpoint_manager and translation_id and resume_from_index > 0):
        try:
            job = checkpoint_manager.get_job(translation_id)
        except Exception:
            job = None
        if job:
            snapshot = (job.get('progress') or {}).get('epub_accumulated_stats')
            _restore_accumulated_stats(snapshot, accumulated_stats)

    # Track global chunk progress
    completed_chunks_global = 0
    for idx in range(resume_from_index):
        if idx < len(chunks_per_file):
            completed_chunks_global += chunks_per_file[idx]

    partial_file_completed = 0
    if (
        checkpoint_manager
        and translation_id
        and 0 <= resume_from_index < len(content_files)
    ):
        try:
            partial_state = checkpoint_manager.load_xhtml_partial_state(
                translation_id,
                content_files[resume_from_index],
            )
        except Exception:
            partial_state = None
        if partial_state:
            expected_count = (
                chunks_per_file[resume_from_index]
                if resume_from_index < len(chunks_per_file)
                else len(partial_state.chunks)
            )
            partial_file_completed = min(
                max(
                    0,
                    partial_state.current_chunk_index
                    - len(
                        getattr(
                            partial_state,
                            'failed_chunk_indices',
                            [],
                        )
                        or []
                    ),
                ),
                max(0, expected_count),
            )

    # Send initial stats if resuming (to update UI immediately). Forward the
    # restored fallback counters so the UI hydrates the Fallbacks card with
    # the work already done before the pause, including a partially completed
    # current XHTML file.
    if stats_callback and (resume_from_index > 0 or partial_file_completed > 0):
        stats_callback(_global_stats_payload(
            effective_total_chunks,
            completed_chunks_global + partial_file_completed,
            accumulated_stats,
            skipped_chunks=skipped_chunks,
        ))

    for file_idx, content_href in enumerate(content_files):
        # Check for interruption
        if check_interruption_callback and check_interruption_callback():
            was_interrupted = True
            if log_callback:
                log_callback("epub_translation_interrupted",
                             f"Translation interrupted at file {file_idx + 1}/{total_files}")
            break

        # Skip if already processed (resume)
        if file_idx < resume_from_index:
            completed_files += 1
            continue

        file_path = _resolve_content_path(opf_dir, content_href)
        chunks_in_this_file = chunks_per_file[file_idx] if file_idx < len(chunks_per_file) else 0

        if log_callback:
            log_callback("epub_file_translate_start",
                         f"Translating file {file_idx + 1}/{total_files}: {content_href} ({chunks_in_this_file} chunks)")

        # Create stats wrapper that reports global statistics
        # NOTE: completed_chunks_global represents chunks from ALL previous files (not including current)
        def file_stats_wrapper(file_stats_dict: Dict):
            """Convert file-level stats to global stats by merging with accumulated stats"""
            if not stats_callback:
                return

            # current_file_completed = the current file's completed chunks
            # (TranslationMetrics.to_dict reports the file as fully complete once
            # its translation finishes, so refinement does not advance this).
            current_file_completed = file_stats_dict.get('completed_chunks', 0)
            global_completed = completed_chunks_global + current_file_completed

            # Report combined stats (accumulated + current file). The fallback
            # counters are included so the Fallbacks stat card updates live.
            stats_callback(_global_stats_payload(
                total_chunks, global_completed, accumulated_stats, file_stats_dict,
                skipped_chunks=skipped_chunks))

        # Translate using orchestrator WITH checkpoint support
        doc_root, success, file_stats = await _translate_single_xhtml_file(
            file_path=file_path,
            content_href=content_href,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            llm_client=llm_client,
            max_tokens_per_chunk=max_tokens_per_chunk,
            max_attempts=max_attempts,
            context_manager=context_manager,
            log_callback=log_callback,
            prompt_options=prompt_options,
            stats_callback=file_stats_wrapper,
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            check_interruption_callback=check_interruption_callback,
            global_total_chunks=total_chunks,
            global_completed_chunks=completed_chunks_global,
            parallel_workers=parallel_workers,
            continuation_base_id=continuation_base_id,
        )

        # Update global chunk counter. A fully-translated file contributes all
        # its chunks. On interruption the file stopped early, so count only the
        # chunks actually processed — otherwise the bar jumps to 100% at the
        # moment of pausing and then drops on resume. Clean runs are unaffected
        # (processed == chunks_in_this_file when the file completes).
        interrupted_now = bool(check_interruption_callback and check_interruption_callback())
        if interrupted_now:
            # A pause inside this file returns success=False and stops the loop
            # below before the top-of-loop check can record it, so record it
            # here: otherwise the partial EPUB is saved under the final name.
            was_interrupted = True
        if interrupted_now and file_stats is not None:
            completed_chunks_global += min(chunks_in_this_file, file_stats.processed_chunks)
        else:
            completed_chunks_global += chunks_in_this_file

        # Accumulate statistics
        if file_stats:
            accumulated_stats.merge(file_stats)

        # Report stats if callback provided
        if stats_callback and file_stats:
            stats_callback(_global_stats_payload(
                effective_total_chunks, completed_chunks_global, accumulated_stats,
                skipped_chunks=skipped_chunks))

        # Save the document if translation succeeded
        if success and doc_root is not None:
            parsed_xhtml_docs[file_path] = doc_root
            completed_files += 1
        elif not success and doc_root is not None:
            # A failed (or interrupted) file is written back exactly as it was
            # read: the translated tree went through boilerplate removal and
            # ruby folding, so writing it would drop content the source still
            # has. For a re-entered file the text on disk is the restored
            # translated copy, which is what has to be kept. Stop at this
            # file: EPUB file checkpoints must advance contiguously, and its
            # failed chunks are retried on resume.
            # (Ported from upstream 0db1a0d7.)
            parsed_xhtml_docs[file_path] = await _reparse_unmodified(file_path, doc_root)
            failed_files += 1
            if log_callback:
                log_callback("epub_file_translate_failed",
                             f"Failed to fully translate file {file_idx + 1}/{total_files}: {content_href}. "
                             "Checkpoint kept; resume will retry its failed chunks.")
            break
        else:
            failed_files += 1
            break

        # Save checkpoint
        if checkpoint_manager and translation_id and success and doc_root is not None:
            await _save_checkpoint(
                checkpoint_manager, translation_id, file_idx, content_href,
                doc_root, file_path, temp_dir, log_callback,
                total_chunks=total_chunks,
                completed_chunks=completed_chunks_global,
                failed_chunks=accumulated_stats.failed_chunks,
                epub_accumulated_stats=_snapshot_accumulated_stats(accumulated_stats),
            )

    _log_emphasis_summary(accumulated_stats.emphasis, log_callback)

    # Final progress
    return {
        'parsed_docs': parsed_xhtml_docs,
        'completed_files': completed_files,
        'failed_files': failed_files,
        'total_chunks': effective_total_chunks,
        'completed_chunks': completed_chunks_global,
        'failed_chunks': accumulated_stats.failed_chunks,
        'translation_stats': accumulated_stats,
        'was_interrupted': was_interrupted
    }


def _snapshot_accumulated_stats(metrics) -> Dict:
    """Capture the cross-file fallback counters we want to survive a resume.

    Only the cumulative cross-file counters need to round-trip; per-file
    metrics are already rehydrated by xhtml_translator from the partial
    state JSON. Going through dedicated fields (not TranslationMetrics.to_dict)
    avoids the doubled-total_chunks adjustment that to_dict() does for the UI.
    """
    return {
        'token_alignment_used': metrics.token_alignment_used,
        'token_alignment_success': metrics.token_alignment_success,
        'fallback_used': metrics.fallback_used,
        'failed_chunks': metrics.failed_chunks,
        'placeholder_errors': metrics.placeholder_errors,
        'processed_chunks': metrics.processed_chunks,
        'successful_first_try': metrics.successful_first_try,
        'successful_after_retry': metrics.successful_after_retry,
        'retry_attempts': metrics.retry_attempts,
        'quality_warning_fired': metrics.quality_warning_fired,
        'fallback_warning_fired': metrics.fallback_warning_fired,
        'correction_attempts': metrics.correction_attempts,
        'correction_success': metrics.correction_success,
        'total_tokens_processed': metrics.total_tokens_processed,
        'total_tokens_generated': metrics.total_tokens_generated,
        'refinement_chunks_completed': metrics.refinement_chunks_completed,
    }


def _restore_accumulated_stats(snapshot: Dict, metrics) -> None:
    """Restore counters captured by `_snapshot_accumulated_stats` into a fresh metrics object."""
    if not snapshot:
        return
    metrics.token_alignment_used = snapshot.get('token_alignment_used', 0)
    metrics.token_alignment_success = snapshot.get('token_alignment_success', 0)
    metrics.fallback_used = snapshot.get('fallback_used', 0)
    metrics.failed_chunks = snapshot.get('failed_chunks', 0)
    metrics.placeholder_errors = snapshot.get('placeholder_errors', 0)
    metrics.processed_chunks = snapshot.get('processed_chunks', 0)
    metrics.successful_first_try = snapshot.get('successful_first_try', 0)
    metrics.successful_after_retry = snapshot.get('successful_after_retry', 0)
    metrics.retry_attempts = snapshot.get('retry_attempts', 0)
    metrics.quality_warning_fired = snapshot.get('quality_warning_fired', False)
    metrics.fallback_warning_fired = snapshot.get('fallback_warning_fired', False)
    metrics.correction_attempts = snapshot.get('correction_attempts', 0)
    metrics.correction_success = snapshot.get('correction_success', 0)
    metrics.total_tokens_processed = snapshot.get('total_tokens_processed', 0)
    metrics.total_tokens_generated = snapshot.get('total_tokens_generated', 0)
    metrics.refinement_chunks_completed = snapshot.get('refinement_chunks_completed', 0)


async def _save_checkpoint(
    checkpoint_manager,
    translation_id: str,
    file_idx: int,
    content_href: str,
    doc_root: etree._Element,
    file_path: str,
    temp_dir: str,
    log_callback: Optional[Callable] = None,
    total_chunks: int = 0,
    completed_chunks: int = 0,
    failed_chunks: int = 0,
    epub_accumulated_stats: Optional[Dict] = None,
) -> None:
    """Save checkpoint for a translated file."""
    try:
        # Serialize document
        file_content = etree.tostring(
            doc_root,
            encoding='utf-8',
            xml_declaration=True,
            pretty_print=True,
            method='xml'
        )

        # Calculate relative path from temp_dir
        file_rel_path = os.path.relpath(file_path, temp_dir).replace('\\', '/')

        # Save to checkpoint storage
        save_result = checkpoint_manager.save_epub_file(
            translation_id=translation_id,
            file_href=file_rel_path,
            file_content=file_content
        )

        if save_result:
            # Delete partial state AFTER successful file save (atomicity guarantee).
            # The state is stored under the OPF href (content_href), which
            # differs from the archive path when the OPF sits in a subfolder.
            checkpoint_manager.delete_xhtml_partial_state(translation_id, content_href)
            if file_rel_path != content_href:
                checkpoint_manager.delete_xhtml_partial_state(translation_id, file_rel_path)
            if log_callback:
                log_callback("xhtml_partial_state_deleted_after_save",
                    f"🗑️ Partial state deleted for {file_rel_path} (file saved successfully)")

            # Update checkpoint progress with chunk statistics. The
            # `epub_accumulated_stats` snapshot is what rehydrates the
            # Fallbacks stat card on resume — without it the cross-file
            # counters reset to zero after a pause (issue #180).
            checkpoint_manager.db.update_job_progress(
                translation_id=translation_id,
                # Uniform convention: store the LAST COMPLETED file index
                # (resume adds +1), matching TXT/SRT. load_checkpoint maps it
                # back via the 'resume_index_semantics' marker.
                current_chunk_index=file_idx,
                total_chunks=total_chunks,
                completed_chunks=completed_chunks,
                failed_chunks=failed_chunks,
                epub_accumulated_stats=epub_accumulated_stats
            )

            if log_callback:
                log_callback("epub_checkpoint_file_saved",
                           f"💾 Checkpoint saved: {file_rel_path} ({len(file_content)} bytes)")
        else:
            if log_callback:
                log_callback("epub_checkpoint_save_error",
                             f"⚠️ Warning: Could not save file to checkpoint storage: {content_href}")
    except Exception as e:
        if log_callback:
            log_callback("epub_checkpoint_save_error",
                         f"⚠️ Warning: Could not save checkpoint: {content_href}: {e}")


async def _save_translated_files(
    parsed_xhtml_docs: Dict[str, etree._Element],
    log_callback: Optional[Callable] = None
) -> None:
    """Save modified XHTML files."""
    if log_callback:
        log_callback("epub_save_files_start",
                   f"💾 Saving {len(parsed_xhtml_docs)} translated XHTML files to temp directory...")

    for file_path_abs, doc_root in parsed_xhtml_docs.items():
        try:
            # Clean residual placeholders
            for element in doc_root.iter():
                if element.text:
                    element.text = clean_residual_tag_placeholders(element.text)
                if element.tail:
                    element.tail = clean_residual_tag_placeholders(element.tail)

            async with aiofiles.open(file_path_abs, 'wb') as f_out:
                await f_out.write(
                    etree.tostring(doc_root, encoding='utf-8', xml_declaration=True,
                                   pretty_print=True, method='xml')
                )
        except Exception as e_write:
            if log_callback:
                log_callback("epub_write_error", f"Error writing '{file_path_abs}': {e_write}")


def _update_ncx_toc_labels_from_translated_docs(
    opf_dir: str,
    parsed_xhtml_docs: Dict[str, etree._Element],
    log_callback: Optional[Callable] = None
) -> Dict[str, int]:
    """
    Update EPUB2 NCX TOC labels using translated XHTML headings.

    The NCX side-panel TOC stores display labels separately from the XHTML body
    in ``navLabel/text`` nodes. Body translation does not touch those labels,
    so this helper maps each NCX ``content src`` target back to the already
    translated XHTML document and copies the translated heading text into the
    NCX label. The ``content src`` attribute is never modified, preserving
    reader navigation.
    """
    stats = {"updated": 0, "unchanged": 0, "errors": 0}
    opf_dir_path = Path(opf_dir)
    ncx_paths = list(opf_dir_path.glob("*.ncx"))
    if not ncx_paths:
        return stats

    docs_by_path = {
        os.path.normcase(os.path.abspath(path)): doc
        for path, doc in parsed_xhtml_docs.items()
    }
    ns = {"ncx": "http://www.daisy.org/z3986/2005/ncx/"}

    for ncx_path in ncx_paths:
        try:
            parser = etree.XMLParser(encoding="utf-8", recover=True, remove_blank_text=False)
            tree = etree.parse(str(ncx_path), parser)
            changed = False

            for nav_point in tree.findall(".//ncx:navPoint", namespaces=ns):
                text_el = nav_point.find("./ncx:navLabel/ncx:text", namespaces=ns)
                content_el = nav_point.find("./ncx:content", namespaces=ns)
                if text_el is None or content_el is None:
                    stats["unchanged"] += 1
                    continue

                src = content_el.get("src")
                if not src:
                    stats["unchanged"] += 1
                    continue

                translated_title = _get_translated_title_for_src(
                    src=src,
                    base_dir=opf_dir,
                    docs_by_path=docs_by_path
                )
                if not translated_title:
                    stats["unchanged"] += 1
                    continue

                if text_el.text != translated_title:
                    text_el.text = translated_title
                    changed = True
                    stats["updated"] += 1
                else:
                    stats["unchanged"] += 1

            if changed:
                tree.write(
                    str(ncx_path),
                    encoding="utf-8",
                    xml_declaration=True,
                    pretty_print=True
                )
        except Exception as exc:
            stats["errors"] += 1
            if log_callback:
                log_callback("epub_ncx_toc_error", f"Could not update NCX TOC '{ncx_path}': {exc}")

    if log_callback and (stats["updated"] or stats["errors"]):
        log_callback(
            "epub_ncx_toc_updated",
            f"📚 NCX TOC labels updated: {stats['updated']} updated, "
            f"{stats['unchanged']} unchanged, {stats['errors']} errors"
        )

    return stats


def _get_translated_title_for_src(
    src: str,
    base_dir: str,
    docs_by_path: Dict[str, etree._Element]
) -> Optional[str]:
    """Resolve a TOC ``src``/``href`` to the translated heading text.

    ``base_dir`` is the directory the link is relative to (the NCX file's
    directory for EPUB2, the nav document's directory for EPUB3).
    """
    href, fragment = _split_ncx_src(src)
    if not href:
        return None

    file_path = os.path.normcase(os.path.abspath(os.path.join(base_dir, href)))
    doc_root = docs_by_path.get(file_path)
    if doc_root is None:
        return None

    if fragment:
        # A fragment names one place in the file: resolve it or keep the
        # original label. Falling back to the file's first heading would give
        # every section of a multi-section file the same label.
        # (Ported from upstream 5efef0c5.)
        anchor = _find_element_by_id_or_name(doc_root, fragment)
        if anchor is None:
            return None
        return _extract_heading_text_near_anchor(anchor)

    return _extract_first_heading_text(doc_root)


def _find_nav_doc_href(opf_tree: etree._ElementTree) -> Optional[str]:
    """Return the href of the EPUB3 navigation document, or None.

    The nav document is the manifest item carrying ``properties="nav"``.
    """
    opf_root = opf_tree.getroot()
    manifest = opf_root.find('.//opf:manifest', namespaces=NAMESPACES)
    if manifest is None:
        return None
    for item in manifest.findall('.//opf:item', namespaces=NAMESPACES):
        props = (item.get("properties") or "").split()
        if "nav" in props:
            return item.get("href")
    return None


def _set_anchor_text(anchor: etree._Element, title: str) -> None:
    """Replace an ``<a>`` element's visible text with ``title``.

    TOC links are normally plain text, but some carry inline markup (e.g. a
    numbering ``<span>``). Clearing children and setting ``text`` guarantees
    the link displays exactly the translated heading.
    """
    for child in list(anchor):
        anchor.remove(child)
    anchor.text = title


def _update_nav_toc_labels_from_translated_docs(
    opf_dir: str,
    opf_tree: etree._ElementTree,
    parsed_xhtml_docs: Dict[str, etree._Element],
    log_callback: Optional[Callable] = None
) -> Dict[str, int]:
    """
    Update EPUB3 nav document TOC links using translated XHTML headings.

    EPUB3 readers build their table of contents from the navigation document
    (``<nav epub:type="toc">``) rather than the legacy NCX. The link labels in
    that document are stored separately from the chapter bodies, so body
    translation never touches them. This helper maps each TOC ``<a href>``
    target back to the already translated XHTML heading and copies the
    translated text into the link, leaving ``href`` untouched so navigation
    keeps working. Non-TOC navs (``landmarks``, ``page-list``) are skipped.
    """
    stats = {"updated": 0, "unchanged": 0, "errors": 0}

    nav_href = _find_nav_doc_href(opf_tree)
    if not nav_href:
        return stats

    nav_path = os.path.join(opf_dir, unquote(nav_href))
    if not os.path.exists(nav_path):
        return stats

    # nav links are relative to the nav document's own directory.
    nav_dir = os.path.dirname(nav_path)
    docs_by_path = {
        os.path.normcase(os.path.abspath(path)): doc
        for path, doc in parsed_xhtml_docs.items()
    }
    epub_type_attr = f"{{{NAMESPACES['epub']}}}type"
    skip_types = {"landmarks", "page-list"}

    try:
        parser = etree.XMLParser(encoding="utf-8", recover=True, remove_blank_text=False)
        tree = etree.parse(str(nav_path), parser)
        changed = False

        for nav_el in tree.iter():
            if _local_name(nav_el) != "nav":
                continue
            if (nav_el.get(epub_type_attr) or "").strip() in skip_types:
                continue

            for anchor in nav_el.iter():
                if _local_name(anchor) != "a":
                    continue
                src = anchor.get("href")
                if not src:
                    continue

                translated_title = _get_translated_title_for_src(
                    src=src,
                    base_dir=nav_dir,
                    docs_by_path=docs_by_path
                )
                if not translated_title:
                    stats["unchanged"] += 1
                    continue

                if _normalized_element_text(anchor) != translated_title:
                    _set_anchor_text(anchor, translated_title)
                    changed = True
                    stats["updated"] += 1
                else:
                    stats["unchanged"] += 1

        if changed:
            tree.write(
                str(nav_path),
                encoding="utf-8",
                xml_declaration=True,
                pretty_print=False
            )
    except Exception as exc:
        stats["errors"] += 1
        if log_callback:
            log_callback("epub_nav_toc_error", f"Could not update nav TOC '{nav_path}': {exc}")

    if log_callback and (stats["updated"] or stats["errors"]):
        log_callback(
            "epub_nav_toc_updated",
            f"📚 EPUB3 nav TOC labels updated: {stats['updated']} updated, "
            f"{stats['unchanged']} unchanged, {stats['errors']} errors"
        )

    return stats


def _split_ncx_src(src: str) -> Tuple[str, Optional[str]]:
    href, _, fragment = src.partition("#")
    return unquote(href), unquote(fragment) if fragment else None


def _find_element_by_id_or_name(doc_root: etree._Element, fragment: str) -> Optional[etree._Element]:
    for element in doc_root.iter():
        if element.get("id") == fragment or element.get("name") == fragment:
            return element
    return None


_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})


def _extract_heading_text_near_anchor(anchor: etree._Element) -> Optional[str]:
    """Heading text a TOC fragment points at, or None when unsure.

    Resolution order:
    1. the anchor is a heading, or sits inside one: that heading;
    2. the anchor wraps a heading (``<section id="ch2"><h2>``): the first
       heading it contains;
    3. the anchor holds no text (``<a id="ch2"/><h2>``): the next heading in
       document order, provided no other text comes before it;
    otherwise None, so the caller keeps the original label instead of using a
    whole section's text or an unrelated heading.
    """
    current = anchor
    while current is not None:
        if _local_name(current) in _HEADING_TAGS:
            return _normalized_element_text(current)
        current = current.getparent()

    for element in anchor.iterdescendants():
        if _local_name(element) in _HEADING_TAGS:
            return _normalized_element_text(element)

    if _normalized_element_text(anchor):
        return None

    return _next_heading_text_after(anchor)


def _document_events(element: etree._Element):
    """Yield ("start", el) and ("text", str) events in document order."""
    if not isinstance(element.tag, str):
        return
    yield ("start", element)
    if element.text:
        yield ("text", element.text)
    for child in element:
        yield from _document_events(child)
        if child.tail:
            yield ("text", child.tail)


def _next_heading_text_after(anchor: etree._Element) -> Optional[str]:
    """Text of the first heading after an empty anchor, if no text precedes it."""
    root = anchor.getroottree().getroot()
    seen_anchor = False
    for kind, value in _document_events(root):
        if not seen_anchor:
            seen_anchor = kind == "start" and value is anchor
            continue
        if kind == "text":
            if value.strip():
                return None
        elif _local_name(value) in _HEADING_TAGS:
            return _normalized_element_text(value)
    return None


def _extract_first_heading_text(doc_root: etree._Element) -> Optional[str]:
    for element in doc_root.iter():
        if _local_name(element) in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            title = _normalized_element_text(element)
            if title:
                return title
    return None


def _normalized_element_text(element: etree._Element) -> Optional[str]:
    text = " ".join("".join(element.itertext()).split())
    return text or None


def _local_name(element: etree._Element) -> str:
    try:
        return etree.QName(element).localname.lower()
    except ValueError:
        return str(element.tag).split("}", 1)[-1].lower()


def _repackage_epub(
    temp_dir: str,
    output_filepath: str,
    log_callback: Optional[Callable] = None,
) -> None:
    """Repackage the EPUB file."""
    with zipfile.ZipFile(output_filepath, 'w', zipfile.ZIP_DEFLATED) as epub_zip:
        # Add mimetype first (uncompressed)
        mimetype_path = os.path.join(temp_dir, 'mimetype')
        if os.path.exists(mimetype_path):
            epub_zip.write(mimetype_path, 'mimetype', compress_type=zipfile.ZIP_STORED)

        # Add all other files
        for root_path, _, files in os.walk(temp_dir):
            for file_item in files:
                if file_item != 'mimetype':
                    file_path_abs = os.path.join(root_path, file_item)
                    arcname = os.path.relpath(file_path_abs, temp_dir)
                    epub_zip.write(file_path_abs, arcname)

def _set_translator_role(
    opf_root: etree._Element,
    metadata: etree._Element,
    contributor_el: etree._Element,
) -> None:
    """Mark the contributor as translator in the form the package version allows.

    EPUB 2 expresses the role as an ``opf:role`` attribute on the element.
    EPUB 3 removed that attribute (EPUBCheck RSC-005) and expresses it as a
    ``meta`` refinement pointing at the contributor's id.
    """
    if opf_root.get('version', '').strip().startswith('2'):
        contributor_el.set('{http://www.idpf.org/2007/opf}role', 'trl')
        return

    used_ids = set(opf_root.xpath('//@id'))
    contributor_id = 'tbl-translator'
    suffix = 2
    while contributor_id in used_ids:
        contributor_id = f'tbl-translator-{suffix}'
        suffix += 1
    contributor_el.set('id', contributor_id)

    role_el = etree.SubElement(metadata, '{http://www.idpf.org/2007/opf}meta')
    role_el.set('refines', f'#{contributor_id}')
    role_el.set('property', 'role')
    role_el.set('scheme', 'marc:relators')
    role_el.text = 'trl'


def _update_epub_metadata(
    opf_tree: etree._ElementTree,
    opf_path: str,
    target_language: str
) -> None:
    """Update EPUB metadata with target language and translation signature."""
    opf_root = opf_tree.getroot()
    metadata = opf_root.find('.//opf:metadata', namespaces=NAMESPACES)
    if metadata is not None:
        # Update language. dc:language must be an ISO 639-1 code; resolve it
        # with the same helper used for the XHTML lang attributes so OPF and
        # XHTML never contradict each other. When the target cannot be
        # resolved, leave the element unchanged rather than write a bogus code.
        lang_el = metadata.find('.//dc:language', namespaces=NAMESPACES)
        if lang_el is not None:
            lang_code = get_language_code(target_language)
            if lang_code:
                lang_el.text = lang_code

        # Add translation signature if enabled
        if ATTRIBUTION_ENABLED:
            # Add contributor (translator)
            contributor_el = etree.SubElement(
                metadata,
                '{http://purl.org/dc/elements/1.1/}contributor'
            )
            contributor_el.text = GENERATOR_NAME
            _set_translator_role(opf_root, metadata, contributor_el)

            # Add or update description with signature
            desc_el = metadata.find('.//dc:description', namespaces=NAMESPACES)
            signature_text = f"\n\nTranslated using {GENERATOR_NAME}\n{GENERATOR_SOURCE}"

            if desc_el is None:
                desc_el = etree.SubElement(
                    metadata,
                    '{http://purl.org/dc/elements/1.1/}description'
                )
                desc_el.text = signature_text.strip()
            else:
                if desc_el.text:
                    desc_el.text += signature_text
                else:
                    desc_el.text = signature_text.strip()

    opf_tree.write(opf_path, encoding='utf-8', xml_declaration=True, pretty_print=True)
