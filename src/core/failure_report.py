"""
The failure report: a plain-text list of the chunks a job left behind.

Opt-in (``WRITE_FAILURE_REPORT`` in .env, ``failure_report`` per web job,
``--failure-report`` on the CLI). When a translation job finishes, a
``<output stem>.report.txt`` is written next to the output file. It names the
chunks that kept their source text, so a reader can jump to them (in Calibre,
for an EPUB) instead of scrolling the job log.

Nothing is re-detected here. The report only reads what the pipeline already
recorded, so it must be written before the checkpoint is pruned:

- EPUB: the XHTML partial states kept on disk. The EPUB pipeline stops at the
  first file that still has failed chunks and keeps that file's partial state,
  so each state names its failed chunks (``failed_chunk_indices``), the chunks
  it never reached (from ``current_chunk_index`` on) and their source text.
  Files after the stopping file in reading order were not translated at all.
- Other formats: the checkpoint chunks stored with status ``failed``, plus
  the chunks the Senior Editor flagged ``review_required``.
- Every format: the chunks the translator kept with a retry-only residue
  finding (a stray foreign word, an echo, a leftover Latin quotation) after
  its corrective retry. These count as translated, so no checkpoint marks
  them: the translator announces each one through the log callback, and
  :class:`ResidueReviewCollector` picks them up while the job runs. A web job
  also appends them to ``residue_reviews.jsonl`` in its upload folder, so a
  resumed job still lists the ones of earlier runs. Before they are listed,
  each one is checked against the output file: when what was left no longer
  appears in it (the Senior Editor, the refinement pass or a later retry
  removed it), the chunk is dropped from the report.

The data gathering (``collect_*``) is separated from the rendering
(:func:`render_report`) so the latter stays a pure function.

Adapted from upstream hydropix/TranslateBooksWithLLMs c7385195, which reads
per-chunk statuses the fork does not record.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote

REPORT_SUFFIX = '.report.txt'

#: Longest snippet / chapter title quoted in the report.
SNIPPET_LENGTH = 70
TITLE_LENGTH = 60

_WHITESPACE_RE = re.compile(r'\s+')

#: ``data["type"]`` of the log event the translator sends for a chunk kept
#: with a retry-only residue finding.
RESIDUE_REVIEW_TYPE = 'residue_review'
_HEADINGS = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')


def report_path_for(output_path: str) -> str:
    """``<output stem>.report.txt``, next to the output file."""
    stem, _ext = os.path.splitext(output_path)
    return f"{stem}{REPORT_SUFFIX}"


# -- data ------------------------------------------------------------------


@dataclass
class FileIssues:
    """What one EPUB document still carries. Chunk indices are 0-based.

    Attributes:
        href: The document's href, as listed in the OPF manifest.
        untranslated: Chunks that fell back to their source text.
        not_reached: Chunks never attempted (the job stopped first).
        total_chunks: Chunk count of the document, when known.
        snippets: Source text excerpt per chunk index, when known.
        position: 1-based position of the document in reading order.
        title: First heading (or ``<title>``) of the output document.
    """

    href: str
    untranslated: List[int] = field(default_factory=list)
    not_reached: List[int] = field(default_factory=list)
    total_chunks: Optional[int] = None
    snippets: Dict[int, str] = field(default_factory=dict)
    position: Optional[int] = None
    title: Optional[str] = None

    @property
    def empty(self) -> bool:
        return not (self.untranslated or self.not_reached)


@dataclass
class UnitIssue:
    """A failed or flagged unit of a non-EPUB job (0-based index)."""

    index: int
    snippet: str = ''
    review_only: bool = False


@dataclass
class ResidueReviewItem:
    """A chunk kept as translated although it still shows residue.

    Attributes:
        kind: The finding's kind ('foreign', 'word', 'script' or 'echo').
        sample: What was left, as the detector quoted it.
        source_snippet: The start of the chunk's source text.
    """

    kind: str
    sample: str
    source_snippet: str = ''


RESIDUE_REVIEW_STORE = 'residue_reviews.jsonl'


def residue_review_store(checkpoint_manager: Any, translation_id: Optional[str]) -> Optional[str]:
    """Where a job's review items are kept between runs, or None."""
    uploads_dir = getattr(checkpoint_manager, 'uploads_dir', None)
    if uploads_dir is None or not translation_id:
        return None
    return str(Path(uploads_dir) / translation_id / RESIDUE_REVIEW_STORE)


def _item_from(data: Mapping[str, Any]) -> ResidueReviewItem:
    return ResidueReviewItem(kind=str(data.get('kind') or ''),
                             sample=str(data.get('sample') or ''),
                             source_snippet=str(data.get('source_snippet') or ''))


def load_residue_reviews(store_path: Optional[str]) -> List[ResidueReviewItem]:
    """The review items saved at ``store_path`` by earlier and current runs."""
    if not store_path or not os.path.isfile(store_path):
        return []
    items: List[ResidueReviewItem] = []
    with open(store_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, Mapping):
                item = _item_from(data)
                if item not in items:
                    items.append(item)
    return items


class ResidueReviewCollector:
    """Collects the residue review events of one job from its log callback.

    Wrap the job's log callback with :meth:`wrap` before the translation
    starts; every event keeps reaching the original callback. With a
    ``store_path`` each item is also appended there as one JSON line, so a
    resumed job can list the items of its earlier runs.
    """

    def __init__(self, store_path: Optional[str] = None) -> None:
        self.items: List[ResidueReviewItem] = []
        self.store_path = store_path

    def record(self, data: Any) -> None:
        if not isinstance(data, Mapping) or data.get('type') != RESIDUE_REVIEW_TYPE:
            return
        item = _item_from(data)
        if item in self.items:
            return
        self.items.append(item)
        if self.store_path:
            try:
                os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
                with open(self.store_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(item.__dict__, ensure_ascii=False) + '\n')
            except OSError:
                pass  # The in-memory list still serves the current run.

    def wrap(self, log_callback):
        """A log callback that records review events and forwards everything."""
        def wrapped(key, message='', data=None):
            self.record(data)
            if log_callback is None:
                return None
            if data is None:
                return log_callback(key, message)
            return log_callback(key, message, data)
        return wrapped


_TAG_RE = re.compile(r'<[^>]+>')


def read_output_text(output_path: str) -> Optional[str]:
    """The text of an output file, for checking review items against it.

    Archives (EPUB, DOCX) contribute every XML or HTML member. Markup is
    removed twice, once joining the pieces and once spacing them, so a word
    split across DOCX runs and two words in adjacent paragraphs both match.
    Returns None when the file cannot be read.
    """
    import html

    try:
        if zipfile.is_zipfile(output_path):
            with zipfile.ZipFile(output_path) as archive:
                raw = '\n'.join(
                    archive.read(name).decode('utf-8', errors='ignore')
                    for name in archive.namelist()
                    if name.lower().endswith(('.xhtml', '.html', '.htm', '.xml')))
        else:
            with open(output_path, 'rb') as f:
                raw = f.read().decode('utf-8', errors='ignore')
    except Exception:
        return None
    joined = html.unescape(_TAG_RE.sub('', raw))
    spaced = html.unescape(_TAG_RE.sub(' ', raw))
    return _WHITESPACE_RE.sub(' ', joined + '\n' + spaced)


def still_in_output(item: ResidueReviewItem, output_text: Optional[str]) -> bool:
    """True when what ``item`` reports as left over still appears in the output.

    A word list ('foreign', 'word') stays while any of its words is there; an
    excerpt ('script', 'echo') while its start is. Unknown output keeps it.
    """
    if output_text is None or not item.sample:
        return True
    sample = item.sample
    truncated = sample.endswith('…')
    sample = sample.rstrip('…').strip()
    if item.kind in ('foreign', 'word'):
        words = [w.strip() for w in sample.split(',') if w.strip()]
        if truncated and len(words) > 1:
            words = words[:-1]  # The last word may be cut in half.
        return any(re.search(rf'(?<!\w){re.escape(w)}(?!\w)', output_text) for w in words)
    excerpt = _WHITESPACE_RE.sub(' ', sample)
    return not excerpt or excerpt in output_text


def make_snippet(text: Any, placeholder_format: Optional[Sequence[str]] = None,
                 length: int = SNIPPET_LENGTH) -> str:
    """One line of a chunk's text, placeholders removed, truncated."""
    if not isinstance(text, str):
        return ''
    if placeholder_format and len(placeholder_format) == 2 and all(placeholder_format):
        prefix, suffix = placeholder_format
        text = re.sub(re.escape(prefix) + r'\w+' + re.escape(suffix), ' ', text)
    text = _WHITESPACE_RE.sub(' ', text).strip()
    if len(text) > length:
        text = text[:length - 1].rstrip() + '…'
    return text


def file_issues_from_state(state: Any) -> FileIssues:
    """The issues one XHTML partial state records.

    ``state`` is an ``XHTMLTranslationState`` (or anything with the same
    attributes): ``file_href``, ``chunks``, ``current_chunk_index``,
    ``failed_chunk_indices`` and ``placeholder_format``.
    """
    chunks = list(getattr(state, 'chunks', None) or [])
    total = len(chunks)
    try:
        current = int(getattr(state, 'current_chunk_index', 0) or 0)
    except (TypeError, ValueError):
        current = 0
    current = max(0, min(current, total))
    failed = sorted({
        i for i in (getattr(state, 'failed_chunk_indices', None) or [])
        if isinstance(i, int) and 0 <= i < total
    })
    entry = FileIssues(
        href=str(getattr(state, 'file_href', '') or ''),
        untranslated=failed,
        not_reached=[i for i in range(current, total) if i not in failed],
        total_chunks=total or None,
    )
    placeholder_format = getattr(state, 'placeholder_format', None)
    for i in entry.untranslated + entry.not_reached:
        chunk = chunks[i]
        if isinstance(chunk, Mapping):
            snippet = make_snippet(chunk.get('text'), placeholder_format)
            if snippet:
                entry.snippets[i] = snippet
    return entry


def collect_epub_issues(states: Iterable[Any]) -> List[FileIssues]:
    """Per-file issues of an EPUB job, from its XHTML partial states.

    Returns:
        One entry per file with something to report, in href order (callers
        re-sort by reading order once it is known).
    """
    entries = [file_issues_from_state(state) for state in states if state is not None]
    return sorted((e for e in entries if e.href and not e.empty), key=lambda e: e.href)


def load_partial_states(checkpoint_manager: Any, translation_id: str) -> List[Any]:
    """Every XHTML partial state stored for a job.

    Reads the state files directly instead of going through
    ``list_xhtml_partial_states``, whose file-name to href mapping cannot tell
    an underscore from a slash.
    """
    from src.core.epub.xhtml_translation_state import XHTMLTranslationState

    uploads_dir = getattr(checkpoint_manager, 'uploads_dir', None)
    if uploads_dir is None or not translation_id:
        return []
    states_dir = Path(uploads_dir) / translation_id / 'xhtml_states'
    if not states_dir.is_dir():
        return []
    states = []
    for state_file in sorted(states_dir.glob('*.json')):
        try:
            with open(state_file, 'r', encoding='utf-8') as f:
                states.append(XHTMLTranslationState.from_dict(json.load(f)))
        except Exception:
            continue
    return states


def _local(tag: Any) -> str:
    return tag.rsplit('}', 1)[-1].lower() if isinstance(tag, str) else ''


def _element_text(element) -> str:
    return _WHITESPACE_RE.sub(' ', ''.join(element.itertext())).strip()


def epub_chapter_info(epub_path: str) -> Tuple[Dict[str, Tuple[int, Optional[str]]], int]:
    """Reading-order position and title of every spine document of an EPUB.

    Best effort: any unreadable part simply yields no position / no title.

    Returns:
        ``({href: (1-based position, title or None)}, spine length)``.
    """
    from lxml import etree
    from lxml import html as lxml_html

    info: Dict[str, Tuple[int, Optional[str]]] = {}
    try:
        with zipfile.ZipFile(epub_path) as archive:
            container = etree.fromstring(archive.read('META-INF/container.xml'))
            rootfile = next((el.get('full-path') for el in container.iter()
                             if _local(el.tag) == 'rootfile' and el.get('full-path')), None)
            if not rootfile:
                return info, 0
            opf = etree.fromstring(archive.read(rootfile))
            opf_dir = posixpath.dirname(rootfile)
            manifest = {el.get('id'): (el.get('href'), el.get('media-type'))
                        for el in opf.iter() if _local(el.tag) == 'item'}
            spine = [manifest.get(el.get('idref')) for el in opf.iter()
                     if _local(el.tag) == 'itemref']
            hrefs = [item[0] for item in spine
                     if item and item[0] and item[1] in ('application/xhtml+xml', 'text/html')]
            names = set(archive.namelist())
            for position, href in enumerate(hrefs, start=1):
                title = None
                member = posixpath.normpath(posixpath.join(opf_dir, unquote(href)))
                if member in names:
                    try:
                        doc = lxml_html.fromstring(archive.read(member))
                        title = _document_title(doc)
                    except Exception:
                        title = None
                info[href] = (position, title)
            return info, len(hrefs)
    except Exception:
        return info, 0


def _document_title(doc) -> Optional[str]:
    fallback = None
    for element in doc.iter():
        name = _local(element.tag)
        if name in _HEADINGS:
            text = _element_text(element)
            if text:
                return make_snippet(text, length=TITLE_LENGTH)
        elif name == 'title' and fallback is None:
            fallback = _element_text(element) or None
    return make_snippet(fallback, length=TITLE_LENGTH) if fallback else None


def _is_review_required(chunk: Mapping[str, Any]) -> bool:
    if chunk.get('quality_status') == 'review_required':
        return True
    data = chunk.get('chunk_data')
    return isinstance(data, Mapping) and data.get('quality_status') == 'review_required'


def collect_unit_issues(chunks: Iterable[Mapping[str, Any]]) -> List[UnitIssue]:
    """Failed and review-flagged units of a non-EPUB job, from its checkpoint rows."""
    issues = []
    for chunk in chunks or ():
        failed = chunk.get('status') == 'failed'
        if not failed and not _is_review_required(chunk):
            continue
        try:
            index = int(chunk.get('chunk_index'))
        except (TypeError, ValueError):
            continue
        issues.append(UnitIssue(index=index,
                                snippet=make_snippet(chunk.get('original_text')),
                                review_only=not failed))
    return sorted(issues, key=lambda issue: issue.index)


# -- rendering -------------------------------------------------------------

_LABEL_UNTRANSLATED = 'UNTRANSLATED'
_LABEL_NOT_REACHED = 'NOT REACHED'
_LABEL_FAILED = 'FAILED'
_LABEL_REVIEW = 'REVIEW'
_LABEL_LEFTOVER = 'LEFTOVER'
_LABEL_WIDTH = max(len(_LABEL_UNTRANSLATED), len(_LABEL_NOT_REACHED),
                   len(_LABEL_FAILED), len(_LABEL_REVIEW), len(_LABEL_LEFTOVER))

_LEFTOVER_KINDS = {
    'foreign': 'words in another language',
    'word': 'source words',
    'script': 'source text',
    'echo': 'source text returned unchanged',
}


def _chunk_line(label: str, index: int, total: Optional[int], snippet: str) -> str:
    number = f"chunk {index + 1}" + (f"/{total}" if total else "")
    line = f"    {label:<{_LABEL_WIDTH}}  {number:<14}"
    if snippet:
        line += f'  "{snippet}"'
    return line.rstrip()


def render_report(*, output_name: str, source_name: Optional[str] = None,
                  status: str = '', model: Optional[str] = None,
                  file_type: str = 'txt',
                  epub_files: Optional[Sequence[FileIssues]] = None,
                  spine_total: int = 0,
                  files_not_reached: int = 0,
                  unit_issues: Optional[Sequence[UnitIssue]] = None,
                  raw_fallback_count: int = 0,
                  residue_reviews: Optional[Sequence[ResidueReviewItem]] = None,
                  generated_at: Optional[datetime] = None) -> str:
    """The report text. Pure: everything it prints is passed in."""
    generated_at = generated_at or datetime.now()
    lines = ["TranslateBook failure report", "=" * 28, ""]
    lines.append(f"Output:    {output_name}")
    if source_name:
        lines.append(f"Source:    {source_name}")
    if status:
        lines.append(f"Status:    {status}")
    if model:
        lines.append(f"Model:     {model}")
    lines.append(f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    if file_type == 'epub':
        body = _render_epub(epub_files or (), spine_total, files_not_reached)
    else:
        body = _render_units(unit_issues or (), raw_fallback_count)
    reviews = list(residue_reviews or ())
    if reviews and body in (_NOTHING_EPUB, _NOTHING_UNITS):
        body = []
    lines.extend(body)
    if reviews and body and body[-1] != "":
        lines.append("")
    lines.extend(_render_residue_reviews(reviews))
    return "\n".join(lines).rstrip() + "\n"


def _render_residue_reviews(items: Sequence[ResidueReviewItem]) -> List[str]:
    if not items:
        return []
    lines = [f"Kept after a retry: {len(items)} chunk(s) were counted as translated but still",
             "hold text the translator flagged. The quoted text is the start of the chunk's",
             "source text; what was left follows it.",
             ""]
    for item in items:
        what = _LEFTOVER_KINDS.get(item.kind, 'leftover text')
        line = f"    {_LABEL_LEFTOVER:<{_LABEL_WIDTH}}"
        if item.source_snippet:
            line += f'  "{item.source_snippet}"'
        lines.append(line)
        lines.append(f"    {'':<{_LABEL_WIDTH}}  {what}: {item.sample}")
    lines.append("")
    return lines


_NOTHING_EPUB = ["No untranslated chunks were recorded for this job."]
_NOTHING_UNITS = ["No failed chunks were recorded for this job."]


def _render_epub(files: Sequence[FileIssues], spine_total: int,
                 files_not_reached: int) -> List[str]:
    files = [f for f in files if not f.empty]
    if not files and files_not_reached <= 0:
        return _NOTHING_EPUB
    untranslated = sum(len(f.untranslated) for f in files)
    not_reached = sum(len(f.not_reached) for f in files)
    parts = []
    if untranslated:
        parts.append(f"{untranslated} untranslated chunk(s)")
    if not_reached:
        parts.append(f"{not_reached} chunk(s) not reached")
    lines = []
    if parts:
        lines.append(f"Summary: {', '.join(parts)} in {len(files)} file(s).")
    if files_not_reached > 0:
        lines.append(f"{files_not_reached} later file(s) in reading order were not "
                     "translated: the job stopped first.")
    if files:
        lines += ["", "Legend:"]
        if untranslated:
            lines.append(f"  {_LABEL_UNTRANSLATED:<{_LABEL_WIDTH}}  "
                         "every translation attempt failed; the source text was kept")
        if not_reached:
            lines.append(f"  {_LABEL_NOT_REACHED:<{_LABEL_WIDTH}}  "
                         "the job stopped before this chunk was translated")
        lines += ["",
                  "Files are listed in reading order with their path inside the EPUB",
                  "(the name shown by Calibre's editor). Chunks count from 1 within each",
                  "file; the quoted text is the start of the chunk's source text.",
                  ""]

    def order(entry: FileIssues):
        return (entry.position is None, entry.position or 0, entry.href)

    for entry in sorted(files, key=order):
        if entry.position is not None:
            where = f"[{entry.position}/{spine_total}] " if spine_total else f"[{entry.position}] "
        else:
            where = ""
        header = f"{where}{entry.href}"
        if entry.title:
            header += f'  "{entry.title}"'
        lines.append(header)
        rows = ([(i, _LABEL_UNTRANSLATED) for i in entry.untranslated]
                + [(i, _LABEL_NOT_REACHED) for i in entry.not_reached])
        for index, label in sorted(rows):
            lines.append(_chunk_line(label, index, entry.total_chunks,
                                     entry.snippets.get(index, '')))
        lines.append("")
    return lines


def _render_units(issues: Sequence[UnitIssue], raw_fallback_count: int) -> List[str]:
    failed = [i for i in issues if not i.review_only]
    review = [i for i in issues if i.review_only]
    if not issues and raw_fallback_count <= 0:
        return _NOTHING_UNITS
    lines = []
    if issues:
        parts = []
        if failed:
            parts.append(f"{len(failed)} chunk(s) failed and were left untranslated or "
                         "only partly translated")
        if review:
            parts.append(f"{len(review)} chunk(s) were flagged for review by the Senior Editor")
        lines.append(f"Summary: {'; '.join(parts)}.")
        lines += ["",
                  "Chunks count from 1; the quoted text is the start of the chunk's source text.",
                  ""]
        for issue in issues:
            label = _LABEL_REVIEW if issue.review_only else _LABEL_FAILED
            lines.append(_chunk_line(label, issue.index, None, issue.snippet))
        lines.append("")
    if raw_fallback_count > 0:
        lines.append(f"{raw_fallback_count} chunk(s) came back from the model without a usable "
                     "translation and kept")
        lines.append("their source text; their positions are listed in the job log.")
    return lines


# -- entry point -------------------------------------------------------------


def write_failure_report(*, file_type: str, output_path: str, status: str,
                         source_name: Optional[str] = None,
                         provider: Optional[str] = None, model: Optional[str] = None,
                         stats: Optional[Mapping[str, Any]] = None,
                         checkpoint_manager: Any = None,
                         translation_id: Optional[str] = None,
                         residue_reviews: Optional[Sequence[ResidueReviewItem]] = None,
                         report_path: Optional[str] = None) -> str:
    """Gather the recorded issues of a finished job and write the report.

    Args:
        file_type: The job's file type (``epub``, ``txt``, ``srt``, ...).
        output_path: The file the job wrote; the report goes next to it.
        status: The job's final status, printed in the header.
        source_name / provider / model: Printed in the header.
        stats: The job's stats; only ``raw_fallback_used`` is read.
        checkpoint_manager / translation_id: Where the XHTML partial states
            (EPUB) and the checkpoint chunks (other formats) are read. Must be
            called before the checkpoint is pruned.
        residue_reviews: Chunks kept with residue after their retry, from a
            :class:`ResidueReviewCollector` wrapped around the job's log. The
            items saved in the job's upload folder are added, and items whose
            leftover is no longer in the output are dropped.
        report_path: Overrides :func:`report_path_for`.

    Returns:
        The path of the written report.
    """
    file_type = (file_type or 'txt').lower()
    epub_files: List[FileIssues] = []
    spine_total = 0
    files_not_reached = 0
    unit_issues: List[UnitIssue] = []
    if file_type == 'epub':
        if checkpoint_manager is not None and translation_id:
            epub_files = collect_epub_issues(
                load_partial_states(checkpoint_manager, translation_id))
        if epub_files:
            chapters, spine_total = epub_chapter_info(output_path)
            for entry in epub_files:
                entry.position, entry.title = chapters.get(entry.href, (None, None))
            last = max((e.position for e in epub_files if e.position is not None), default=None)
            if last is not None and spine_total:
                files_not_reached = spine_total - last
    elif checkpoint_manager is not None and translation_id:
        db = getattr(checkpoint_manager, 'db', None)
        if db is not None:
            unit_issues = collect_unit_issues(db.get_chunks(translation_id))

    reviews: List[ResidueReviewItem] = []
    for item in [*load_residue_reviews(residue_review_store(checkpoint_manager, translation_id)),
                 *(residue_reviews or ())]:
        if item not in reviews:
            reviews.append(item)
    if reviews:
        output_text = read_output_text(output_path)
        reviews = [item for item in reviews if still_in_output(item, output_text)]

    try:
        raw_fallback = max(0, int((stats or {}).get('raw_fallback_used') or 0))
    except (TypeError, ValueError):
        raw_fallback = 0

    if model:
        model_label = f"{provider} / {model}" if provider else model
    else:
        model_label = None
    text = render_report(
        output_name=os.path.basename(output_path),
        source_name=source_name,
        status=status,
        model=model_label,
        file_type=file_type,
        epub_files=epub_files,
        spine_total=spine_total,
        files_not_reached=files_not_reached,
        unit_issues=unit_issues,
        raw_fallback_count=raw_fallback,
        residue_reviews=reviews,
    )
    path = report_path or report_path_for(output_path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    return path
