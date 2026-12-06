"""
Unified file translation function using the adapter pattern.

This module provides a single entry point for translating files of any supported
format (TXT, Markdown, SRT, EPUB, DOCX, FB2) using format-specific adapters.

File type detection supports:
1. Known extensions (.txt, .md, .epub, .srt, .docx, .fb2)
2. Content-based detection for unknown extensions (e.g., .log, .text -> txt)
3. Automatic routing to appropriate processors
"""

import functools
import inspect
import os
import tempfile
from typing import Any, Callable, Dict, Optional

from src.core.cost_presets import apply_cost_preset
from src.core.llm.call_ledger import job_ledger
from src.utils.file_detector import detect_file_type, detect_file_type_by_content
from src.utils.progress_logging import emit_progress_log

from .epub_adapter import EpubAdapter
from .exceptions import UnsupportedFormatError
from .generic_translator import GenericTranslator
from .markdown_adapter import MarkdownAdapter
from .srt_adapter import SrtAdapter
from .txt_adapter import TxtAdapter

# Formats translated by their own pipeline instead of GenericTranslator. That
# translator registers the job; these pipelines only write chunks to it.
_LEGACY_PIPELINE_TYPES = frozenset({'epub', 'docx', 'fb2'})


def _register_job_if_missing(
    checkpoint_manager: Any,
    translation_id: str,
    *,
    file_type: str,
    config: Dict[str, Any],
    input_filepath: str,
) -> None:
    """Register the job unless its caller already has.

    The web handler registers every job before it calls translate_file, but
    the CLI does not, and without a translation_jobs row every chunk write of
    the EPUB, DOCX and FB2 pipelines fails its foreign key.
    """
    get_job = getattr(checkpoint_manager, 'get_job', None)
    start_job = getattr(checkpoint_manager, 'start_job', None)
    if not translation_id or get_job is None or start_job is None:
        return
    if get_job(translation_id):
        return
    start_job(
        translation_id=translation_id,
        file_type=file_type,
        config=config,
        input_file_path=input_filepath,
    )


class _CompletedChunks:
    """Chunks completed during this run, read from the job's stats updates.

    A resumed job first reports the chunks its checkpoint restored, so the
    run's own count is the last value seen minus the first one.
    """

    def __init__(self) -> None:
        self.first: Optional[int] = None
        self.last = 0

    def observe(self, stats: Any) -> None:
        # processed_chunks counts every chunk that reached an outcome, failed
        # ones included, so the calls a failed chunk made are divided by a
        # count that includes it. Pipelines differ in whether
        # completed_chunks does, so it is only the fallback.
        if not isinstance(stats, dict):
            return
        key = "processed_chunks" if "processed_chunks" in stats else "completed_chunks"
        if key not in stats:
            return
        try:
            completed = int(stats.get(key) or 0)
        except (TypeError, ValueError):
            return
        if self.first is None:
            self.first = completed
        self.last = max(self.last, completed)

    @property
    def count(self) -> int:
        return max(0, self.last - (self.first or 0))


def _with_cost_preset_and_call_report(fn: Callable) -> Callable:
    """Resolve the job's cost preset and report its LLM calls per chunk.

    The preset is written into the caller's own prompt_options dict, because
    the translators record and mutate that dict in place. The LLM call ledger
    covers everything the job does, and its summary is logged once the job
    ends, whether it succeeded, failed or was interrupted.
    """
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        arguments = bound.arguments
        prompt_options = arguments.get("prompt_options")
        if prompt_options is None:
            prompt_options = {}
            arguments["prompt_options"] = prompt_options
        prompt_options.update(apply_cost_preset(prompt_options))

        completed = _CompletedChunks()
        stats_callback = arguments.get("stats_callback")

        def observing_stats_callback(stats: Any) -> Any:
            completed.observe(stats)
            if stats_callback is not None:
                return stats_callback(stats)
            return None

        arguments["stats_callback"] = observing_stats_callback
        log_callback = arguments.get("log_callback")
        with job_ledger() as ledger:
            try:
                return await fn(*bound.args, **bound.kwargs)
            finally:
                summary = ledger.summary(completed.count)
                summary["cost_preset"] = prompt_options.get("cost_preset")
                emit_progress_log(
                    log_callback,
                    "llm_call_summary",
                    f"{ledger.describe(completed.count)} "
                    f"[cost preset: {prompt_options.get('cost_preset')}]",
                    layer="cost",
                    data=summary,
                )

    return wrapper


def scope_format_prompt_options(file_type: str, prompt_options: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the prompt options that do not apply to this file format.

    The keep-italics option only exists in EPUB Plain Text Mode: every other
    format and EPUB placeholder mode never see it, which keeps their prompts
    byte-identical whatever the client sent. The caller's dict is not changed.
    (Ported from upstream 8016d1a3.)
    """
    from src.prompts.prompts import PLAIN_TEXT_KEEP_EMPHASIS_OPTION
    if PLAIN_TEXT_KEEP_EMPHASIS_OPTION in prompt_options and (
        file_type != 'epub' or not prompt_options.get('plain_text_mode')
    ):
        prompt_options = dict(prompt_options)
        prompt_options.pop(PLAIN_TEXT_KEEP_EMPHASIS_OPTION, None)
    return prompt_options


@_with_cost_preset_and_call_report
async def translate_file(
    input_filepath: str,
    output_filepath: str,
    source_language: str,
    target_language: str,
    model_name: str,
    llm_provider: str,
    checkpoint_manager: Any,
    translation_id: str,
    log_callback: Optional[Callable] = None,
    stats_callback: Optional[Callable] = None,
    check_interruption_callback: Optional[Callable] = None,
    resume_from_index: int = 0,
    llm_api_endpoint: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    openrouter_api_key: Optional[str] = None,
    mistral_api_key: Optional[str] = None,
    deepseek_api_key: Optional[str] = None,
    poe_api_key: Optional[str] = None,
    nim_api_key: Optional[str] = None,
    context_window: Optional[int] = None,
    auto_adjust_context: bool = True,
    min_chunk_size: int = 5,
    max_tokens_per_chunk: Optional[int] = None,
    prompt_options: Optional[Dict[str, Any]] = None,
    bilingual_output: bool = False,
    parallel_workers: int = 1,
    **additional_config
) -> bool:
    """
    Translate a file using the adapter pattern.

    This is the unified entry point for all file format translations (TXT,
    SRT, EPUB, DOCX), used by both the web API and the CLI. It supersedes the
    former per-format functions, which have been removed.

    Args:
        input_filepath: Path to the input file
        output_filepath: Path to the output file
        source_language: Source language name
        target_language: Target language name
        model_name: LLM model identifier
        llm_provider: LLM provider name (ollama, gemini, openai, openrouter)
        checkpoint_manager: CheckpointManager instance for resume capability
        translation_id: Unique identifier for this translation job
        log_callback: Optional callback for logging (receives type and message)
        stats_callback: Optional callback for statistics updates
        check_interruption_callback: Optional callback to check if translation should be interrupted
        resume_from_index: Index to resume from (if resuming from checkpoint)
        llm_api_endpoint: LLM API endpoint URL
        gemini_api_key: Google Gemini API key (required for gemini provider)
        openai_api_key: OpenAI API key (required for openai provider)
        openrouter_api_key: OpenRouter API key (required for openrouter provider)
        mistral_api_key: Mistral API key (required for mistral provider)
        deepseek_api_key: DeepSeek API key (required for deepseek provider)
        poe_api_key: Poe API key (required for poe provider)
        nim_api_key: NVIDIA NIM API key
        context_window: Maximum context window size in tokens
        auto_adjust_context: Whether to automatically adjust context size
        min_chunk_size: Minimum chunk size for text splitting
        prompt_options: Optional prompt customization options
        bilingual_output: If True, output will contain both original and translated text
        **additional_config: Additional configuration passed to the adapter

    Returns:
        True if translation completed successfully, False otherwise

    Raises:
        UnsupportedFormatError: If the file format is not supported

    Example:
        >>> from src.persistence.checkpoint_manager import CheckpointManager
        >>> from src.core.adapters import translate_file
        >>>
        >>> checkpoint_mgr = CheckpointManager()
        >>> success = await translate_file(
        ...     input_filepath="book.epub",
        ...     output_filepath="book_fr.epub",
        ...     source_language="English",
        ...     target_language="French",
        ...     model_name="llama3.2",
        ...     llm_provider="ollama",
        ...     checkpoint_manager=checkpoint_mgr,
        ...     translation_id="job_123",
        ...     llm_api_endpoint="http://localhost:11434/api/generate"
        ... )
    """
    # Initialize prompt_options if not provided
    if prompt_options is None:
        prompt_options = {}

    # Resolve max_tokens_per_chunk: when the caller passed nothing, read the
    # current .env-backed default. Doing it here (not at function definition)
    # means a reload_config() between calls is honoured for subsequent runs.
    if max_tokens_per_chunk is None:
        from src.config import MAX_TOKENS_PER_CHUNK as _DEFAULT_MAX_TOKENS
        max_tokens_per_chunk = _DEFAULT_MAX_TOKENS

    # Resolve concurrent workers once here; local providers are forced to 1.
    # Every downstream pipeline re-resolves idempotently.
    from src.config import is_local_provider, resolve_parallel_workers
    requested_workers = parallel_workers
    parallel_workers = resolve_parallel_workers(llm_provider, parallel_workers)
    if log_callback:
        if parallel_workers > 1:
            log_callback("parallel_enabled",
                f"⚡ Parallel translation: {parallel_workers} concurrent chunks ({llm_provider})")
        elif (requested_workers or 1) > 1 and is_local_provider(llm_provider):
            log_callback("parallel_disabled_local",
                f"ℹ️ Parallel translation requested ({requested_workers}) but '{llm_provider}' is a "
                f"local provider — forced to 1 (a single local instance serializes requests).")

    # Detect file format - first by extension, then by content for unknown extensions
    _, ext = os.path.splitext(input_filepath.lower())

    # Use content-based detection for file type determination
    # This handles files with non-standard extensions (e.g., .log, .text, .md)
    try:
        detected_type = detect_file_type(input_filepath)
    except ValueError:
        # If detection fails, try content-based detection as fallback
        detected_type = detect_file_type_by_content(input_filepath)
        if detected_type is None:
            raise UnsupportedFormatError(
                f"Cannot determine file type for: {ext}. "
                f"The file does not appear to be a supported format."
            )

    prompt_options = scope_format_prompt_options(detected_type, prompt_options)

    # Log detected type if different from extension
    if log_callback and detected_type != ext.lstrip('.'):
        log_callback("file_type_detected",
            f"📄 File with extension '{ext}' detected as '{detected_type.upper()}' format")

    if detected_type in _LEGACY_PIPELINE_TYPES:
        _register_job_if_missing(
            checkpoint_manager,
            translation_id,
            file_type=detected_type,
            config={
                'input_file_path': input_filepath,
                'output_file_path': output_filepath,
                'output_filepath': output_filepath,
                'source_language': source_language,
                'target_language': target_language,
                'model': model_name,
                'model_name': model_name,
                'llm_provider': llm_provider,
                'llm_api_endpoint': llm_api_endpoint,
                'context_window': context_window,
                'auto_adjust_context': auto_adjust_context,
                'min_chunk_size': min_chunk_size,
                'max_tokens_per_chunk': max_tokens_per_chunk,
                'prompt_options': dict(prompt_options),
                'bilingual_output': bilingual_output,
                'parallel_workers': parallel_workers,
                **additional_config,
            },
            input_filepath=input_filepath,
        )

    # TEMPORARY WORKAROUND: For EPUB files, use the legacy translate_epub_file() directly
    # The generic adapter pattern doesn't work well with EPUB's complex XHTML processing
    # that requires HTML chunking, tag preservation, technical content protection, etc.
    # TODO: Refactor EPUB translation to properly work with the adapter pattern
    if detected_type == 'epub':
        import inspect

        from src.core.epub.translator import translate_epub_file
        sig = inspect.signature(translate_epub_file)
        filtered_config = {
            k: v for k, v in additional_config.items()
            if k in sig.parameters
        }
        return await translate_epub_file(
            input_filepath=input_filepath,
            output_filepath=output_filepath,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            cli_api_endpoint=llm_api_endpoint,
            log_callback=log_callback,
            stats_callback=stats_callback,
            check_interruption_callback=check_interruption_callback,
            llm_provider=llm_provider,
            gemini_api_key=gemini_api_key,
            openai_api_key=openai_api_key,
            openrouter_api_key=openrouter_api_key,
            mistral_api_key=mistral_api_key,
            deepseek_api_key=deepseek_api_key,
            poe_api_key=poe_api_key,
            nim_api_key=nim_api_key,
            context_window=context_window or 2048,
            auto_adjust_context=auto_adjust_context,
            min_chunk_size=min_chunk_size,
            max_tokens_per_chunk=max_tokens_per_chunk,
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            resume_from_index=resume_from_index,
            prompt_options=prompt_options,
            bilingual=bilingual_output,
            parallel_workers=parallel_workers,
            **filtered_config
        )

    # DOCX translation using EPUB pipeline (Phase 1 implementation)
    # Similar to EPUB, DOCX requires HTML chunking, tag preservation, etc.
    # This reuses the EPUB pipeline for rapid deployment
    if detected_type == 'docx':
        from src.core.docx.translator import translate_docx_file
        from src.core.llm.runtime import build_draft_and_editor_clients

        docx_prompt_options = dict(prompt_options or {})
        credentials = {
            "gemini_api_key": gemini_api_key,
            "openai_api_key": openai_api_key,
            "openrouter_api_key": openrouter_api_key,
            "mistral_api_key": mistral_api_key,
            "deepseek_api_key": deepseek_api_key,
            "poe_api_key": poe_api_key,
            "nim_api_key": nim_api_key,
        }
        llm_client, editor_client, _, editor_spec = build_draft_and_editor_clients(
            draft_provider=llm_provider,
            draft_model=model_name,
            draft_endpoint=llm_api_endpoint,
            prompt_options=docx_prompt_options,
            credentials=credentials,
            context_window=context_window,
            log_callback=log_callback,
        )
        editor_provider = editor_spec.provider
        editor_model = editor_spec.model
        docx_prompt_options.update({
            "_editor_llm_client": editor_client,
            "editor_provider_resolved": editor_provider,
            "editor_model_resolved": editor_model,
            "llm_provider": llm_provider,
            "model": model_name,
            "translation_id": translation_id,
            "file_type": "docx",
        })

        result = await translate_docx_file(
            input_filepath=input_filepath,
            output_filepath=output_filepath,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            llm_client=llm_client,
            max_tokens_per_chunk=max_tokens_per_chunk,
            log_callback=log_callback,
            stats_callback=stats_callback,
            prompt_options=docx_prompt_options,
            max_retries=1,
            context_manager=None,
            check_interruption_callback=check_interruption_callback,
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            parallel_workers=parallel_workers,
            continuation_base_id=additional_config.get('continuation_base_id'),
        )
        return result.get('success', False)

    # FB2 reuses the EPUB/DOCX placeholder pipeline on its text blocks; the
    # rest of the XML is written back unchanged. (Ported from upstream 75bd2c4b.)
    if detected_type == 'fb2':
        from src.core.fb2.translator import translate_fb2_file
        from src.core.llm.runtime import build_draft_and_editor_clients

        fb2_prompt_options = dict(prompt_options or {})
        llm_client, editor_client, _, editor_spec = build_draft_and_editor_clients(
            draft_provider=llm_provider,
            draft_model=model_name,
            draft_endpoint=llm_api_endpoint,
            prompt_options=fb2_prompt_options,
            credentials={
                "gemini_api_key": gemini_api_key,
                "openai_api_key": openai_api_key,
                "openrouter_api_key": openrouter_api_key,
                "mistral_api_key": mistral_api_key,
                "deepseek_api_key": deepseek_api_key,
                "poe_api_key": poe_api_key,
                "nim_api_key": nim_api_key,
            },
            context_window=context_window,
            log_callback=log_callback,
        )
        fb2_prompt_options.update({
            "_editor_llm_client": editor_client,
            "editor_provider_resolved": editor_spec.provider,
            "editor_model_resolved": editor_spec.model,
            "llm_provider": llm_provider,
            "model": model_name,
            "translation_id": translation_id,
            "file_type": "fb2",
        })
        result = await translate_fb2_file(
            input_filepath=input_filepath,
            output_filepath=output_filepath,
            source_language=source_language,
            target_language=target_language,
            model_name=model_name,
            llm_client=llm_client,
            max_tokens_per_chunk=max_tokens_per_chunk,
            log_callback=log_callback,
            stats_callback=stats_callback,
            prompt_options=fb2_prompt_options,
            max_retries=1,
            context_manager=None,
            check_interruption_callback=check_interruption_callback,
            checkpoint_manager=checkpoint_manager,
            translation_id=translation_id,
            parallel_workers=parallel_workers,
            bilingual=bilingual_output,
            continuation_base_id=additional_config.get('continuation_base_id'),
        )
        return result.get('success', False)

    # Map detected file types to adapters
    adapter_map = {
        'txt': TxtAdapter,
        'srt': SrtAdapter,
        # Note: 'epub' uses legacy path above
        # Note: 'docx' uses legacy path above
        'md': MarkdownAdapter,
    }

    adapter_class = adapter_map.get(detected_type)
    if not adapter_class:
        supported = ', '.join(['txt', 'md', 'srt', 'epub', 'docx', 'fb2'])
        raise UnsupportedFormatError(
            f"Unsupported file format: {detected_type}. Supported formats: {supported}"
        )

    # Prepare adapter configuration (format-specific settings)
    adapter_config = {
        'context_window': context_window,
        'auto_adjust_context': auto_adjust_context,
        'min_chunk_size': min_chunk_size,
        'max_tokens_per_chunk': max_tokens_per_chunk,
        'prompt_options': prompt_options,
        **additional_config
    }

    # Create adapter instance
    adapter = adapter_class(
        input_file_path=input_filepath,
        output_file_path=output_filepath,
        config=adapter_config
    )

    # Create generic translator
    translator = GenericTranslator(
        adapter=adapter,
        checkpoint_manager=checkpoint_manager,
        translation_id=translation_id
    )

    # Prepare LLM configuration (provider-specific settings)
    llm_config = {
        'endpoint': llm_api_endpoint,
        'gemini_api_key': gemini_api_key,
        'openai_api_key': openai_api_key,
        'openrouter_api_key': openrouter_api_key,
        'mistral_api_key': mistral_api_key,
        'deepseek_api_key': deepseek_api_key,
        'poe_api_key': poe_api_key,
        'nim_api_key': nim_api_key,
        'prompt_options': prompt_options,
        # The LLM client is built from this dict, so leaving context_window out
        # of it silently discarded the caller's value and fell back to
        # OLLAMA_NUM_CTX. The adapter copy above only sizes chunks.
        'context_window': context_window,
    }

    # Execute translation
    return await translator.translate(
        source_language=source_language,
        target_language=target_language,
        model_name=model_name,
        llm_provider=llm_provider,
        log_callback=log_callback,
        stats_callback=stats_callback,
        check_interruption_callback=check_interruption_callback,
        bilingual_output=bilingual_output,
        parallel_workers=parallel_workers,
        **llm_config
    )


def get_file_type_from_path(filepath: str) -> str:
    """
    Get the file type identifier from a file path.

    Args:
        filepath: Path to the file

    Returns:
        File type string: 'txt', 'md', 'srt', 'epub', 'docx', 'fb2', or 'unknown'
    """
    _, ext = os.path.splitext(filepath.lower())

    type_map = {
        '.txt': 'txt',
        '.md': 'md',
        '.markdown': 'md',
        '.srt': 'srt',
        '.epub': 'epub',
        '.docx': 'docx',
        '.fb2': 'fb2',
    }

    return type_map.get(ext, 'unknown')


async def build_translated_output(
    translation_id: str,
    checkpoint_manager: Any,
    **adapter_config
) -> tuple[Optional[bytes], Optional[str]]:
    """
    Rebuild the translated output file from a checkpoint.

    This function is used by the web API to reconstruct the output file
    from checkpoint data when resuming or downloading an interrupted translation.

    Args:
        translation_id: Translation job identifier
        checkpoint_manager: CheckpointManager instance
        **adapter_config: Additional configuration for the adapter

    Returns:
        Tuple of (output_bytes, error_message)
        - If successful: (bytes, None)
        - If failed: (None, error_message)

    Example:
        >>> from src.persistence.checkpoint_manager import CheckpointManager
        >>> from src.core.adapters import build_translated_output
        >>>
        >>> checkpoint_mgr = CheckpointManager()
        >>> output_bytes, error = await build_translated_output(
        ...     translation_id="job_123",
        ...     checkpoint_manager=checkpoint_mgr
        ... )
        >>> if output_bytes:
        ...     with open("output.epub", "wb") as f:
        ...         f.write(output_bytes)
    """
    # Load job from checkpoint
    job = checkpoint_manager.db.get_job(translation_id)
    if not job:
        return None, "Job not found"

    config = job['config']
    file_type = job['file_type']

    # Map file types to adapters
    adapter_map = {
        'txt': TxtAdapter,
        'md': MarkdownAdapter,
        'srt': SrtAdapter,
        'epub': EpubAdapter,
    }

    adapter_class = adapter_map.get(file_type)
    if not adapter_class and file_type != 'docx':
        return None, f"Unsupported file type: {file_type}"

    # Get file paths from config
    input_file_path = config.get('preserved_input_path') or config.get('input_file_path')
    output_file_path = (
        adapter_config.get('output_file_path')
        or config.get('output_file_path')
    )

    if not input_file_path or not output_file_path:
        return None, "Missing file paths in checkpoint configuration"

    if file_type == 'docx':
        prompt_options = dict(config.get('prompt_options') or {})
        try:
            from src.core.docx.docx_translation_adapter import DocxTranslationAdapter

            checkpoint_data = checkpoint_manager.load_checkpoint(translation_id)
            if not checkpoint_data:
                return None, "No checkpoint data found"
            overlays = {
                int(item["base_chunk_index"]): item
                for item in checkpoint_manager.db.get_active_refinement_results(
                    translation_id
                )
                if item.get("base_chunk_index") is not None
                and item.get("status") == "completed"
            }
            rows = sorted(
                checkpoint_data.get("chunks", []),
                key=lambda item: int(item.get("chunk_index", 0)),
            )
            translated_chunks = []
            for row in rows:
                overlay = overlays.get(int(row.get("chunk_index", -1)))
                translated_chunks.append(str(
                    (overlay or {}).get("refined_text")
                    or row.get("translated_text") or ""
                ))
            if prompt_options.get('plain_text_mode'):
                from src.core.common.plain_text_pipeline import (
                    _reassemble,
                    build_plain_segments,
                )
                from src.core.docx.plain_extractor import (
                    build_minimal_docx,
                    extract_plain_paragraphs,
                )
                content = extract_plain_paragraphs(input_file_path)
                segments = build_plain_segments(
                    content.paragraphs_text,
                    int(config.get("max_tokens_per_chunk") or 450),
                    paragraph_kinds=content.paragraphs_style,
                    chapter_mode=bool(prompt_options.get("chapter_mode")),
                )
                if len(segments) != len(translated_chunks):
                    return None, "DOCX plain-text checkpoint structure no longer matches the source"
                translated_paragraphs = _reassemble(
                    segments, translated_chunks, content.paragraphs_text
                )
                temporary_path = ""
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".docx", delete=False
                    ) as handle:
                        temporary_path = handle.name
                    build_minimal_docx(
                        translated_paragraphs=translated_paragraphs,
                        content=content,
                        output_path=temporary_path,
                        bilingual=bool(
                            adapter_config.get("bilingual_output")
                            or config.get("bilingual_output")
                        ),
                    )
                    with open(temporary_path, "rb") as handle:
                        return handle.read(), None
                finally:
                    if temporary_path and os.path.exists(temporary_path):
                        os.remove(temporary_path)
            adapter = DocxTranslationAdapter()
            html_content, context = adapter.extract_content(input_file_path, None)
            text, structure_map, _placeholder_format = adapter.preserve_structure(
                html_content, context, None
            )
            chunks = adapter.create_chunks(
                text,
                structure_map,
                int(config.get("max_tokens_per_chunk") or 450),
                None,
                chapter_mode=bool(prompt_options.get("chapter_mode")),
            )
            if len(chunks) != len(translated_chunks):
                return None, "DOCX checkpoint structure no longer matches the source"
            rebuilt_html = adapter.reconstruct_content(
                translated_chunks, structure_map, context
            )
            return adapter.finalize_output(
                rebuilt_html, input_file_path, context, None
            ), None
        except Exception as exc:
            return None, f"Error reconstructing DOCX output: {exc}"

    # Create adapter instance
    try:
        adapter = adapter_class(
            input_file_path=input_file_path,
            output_file_path=output_file_path,
            config={**config, **adapter_config}
        )

        # Prepare adapter
        if not await adapter.prepare_for_translation():
            return None, "Failed to prepare adapter for reconstruction"

        # Load checkpoint data
        checkpoint_data = checkpoint_manager.load_checkpoint(translation_id)
        if not checkpoint_data:
            return None, "No checkpoint data found"
        refinement_results = checkpoint_manager.db.get_active_refinement_results(
            translation_id
        )
        if refinement_results:
            overlays = {
                int(item["base_chunk_index"]): item
                for item in refinement_results
                if item.get("base_chunk_index") is not None
                and item.get("status") == "completed"
            }
            for chunk in checkpoint_data.get("chunks", []):
                overlay = overlays.get(int(chunk.get("chunk_index", -1)))
                if not overlay:
                    continue
                chunk["translated_text"] = overlay.get("refined_text")
                chunk["chunk_data"] = {
                    **(chunk.get("chunk_data") or {}),
                    **(overlay.get("chunk_data") or {}),
                    "effective_phase": "refinement",
                    "refinement_pass_id": overlay.get("pass_id"),
                    "quality_status": overlay.get("quality_status") or "not_checked",
                }

        # Resume from checkpoint (restores translated content)
        await adapter.resume_from_checkpoint(checkpoint_data)

        # Reconstruct output
        output_bytes = await adapter.reconstruct_output(
            bilingual=bool(
                adapter_config.get('bilingual_output')
                or config.get('bilingual_output')
            )
        )

        # Cleanup
        await adapter.cleanup()

        return output_bytes, None

    except Exception as e:
        return None, f"Error reconstructing output: {str(e)}"
