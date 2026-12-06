"""The opt-in failure report: data gathering, rendering and writing."""

import zipfile
from datetime import datetime
from types import SimpleNamespace

from src.core.failure_report import (
    RESIDUE_REVIEW_TYPE,
    FileIssues,
    ResidueReviewCollector,
    ResidueReviewItem,
    UnitIssue,
    collect_epub_issues,
    collect_unit_issues,
    epub_chapter_info,
    file_issues_from_state,
    load_residue_reviews,
    make_snippet,
    read_output_text,
    render_report,
    report_path_for,
    residue_review_store,
    still_in_output,
    write_failure_report,
)

GENERATED_AT = datetime(2026, 1, 2, 3, 4)


def _build_epub(path, chapters):
    """chapters: list of (href, body_html) or (href, body_html, head_title)."""
    manifest = "".join(
        f'<item id="c{i}" href="{href}" media-type="application/xhtml+xml"/>'
        for i, (href, *_) in enumerate(chapters))
    spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('mimetype', 'application/epub+zip')
        z.writestr('META-INF/container.xml',
                   '<?xml version="1.0"?><container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                   '<rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr('OEBPS/content.opf',
                   '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
                   f'version="3.0"><manifest>{manifest}</manifest><spine>{spine}</spine></package>')
        for href, body, *rest in chapters:
            head_title = rest[0] if rest else 'Head title'
            z.writestr(f'OEBPS/{href}',
                       '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
                       f'<head><title>{head_title}</title></head><body>{body}</body></html>')
    return str(path)


# 1
def test_report_path_for():
    assert report_path_for("out/Book (French).epub") == "out/Book (French).report.txt"


# 2
def test_make_snippet():
    assert make_snippet("[id0]Hello[id1]   world\n again", ("[id", "]")) == "Hello world again"
    long = make_snippet("word " * 50, length=20)
    assert len(long) == 20 and long.endswith("…")
    assert make_snippet(None) == ""
    assert make_snippet(42) == ""


# 3
def test_file_issues_from_state_basic():
    state = SimpleNamespace(
        file_href="ch1.xhtml",
        chunks=[{"text": f"chunk {i}"} for i in range(5)],
        current_chunk_index=3,
        failed_chunk_indices=[1],
        placeholder_format=("[id", "]"),
    )
    issues = file_issues_from_state(state)
    assert issues.untranslated == [1]
    assert issues.not_reached == [3, 4]
    assert issues.total_chunks == 5
    assert 1 in issues.snippets
    assert 3 in issues.snippets
    assert 4 in issues.snippets


# 4
def test_file_issues_from_state_clamps_and_filters():
    state = SimpleNamespace(
        file_href="ch.xhtml",
        chunks=[{"text": "a"}, {"text": "b"}],
        current_chunk_index=99,
        failed_chunk_indices=[0, 5, -1],
        placeholder_format=None,
    )
    issues = file_issues_from_state(state)
    assert issues.untranslated == [0]
    assert issues.not_reached == []
    assert issues.total_chunks == 2


# 5
def test_collect_epub_issues_drops_empty_and_sorts():
    good = SimpleNamespace(
        file_href="b.xhtml",
        chunks=[{"text": "x"}],
        current_chunk_index=0,
        failed_chunk_indices=[0],
        placeholder_format=None,
    )
    empty = SimpleNamespace(
        file_href="a.xhtml",
        chunks=[{"text": "x"}],
        current_chunk_index=1,
        failed_chunk_indices=[],
        placeholder_format=None,
    )
    results = collect_epub_issues([good, empty])
    assert len(results) == 1
    assert results[0].href == "b.xhtml"

    good2 = SimpleNamespace(
        file_href="a.xhtml",
        chunks=[{"text": "y"}],
        current_chunk_index=0,
        failed_chunk_indices=[0],
        placeholder_format=None,
    )
    results = collect_epub_issues([good, good2])
    assert [r.href for r in results] == ["a.xhtml", "b.xhtml"]


# 6
def test_collect_unit_issues():
    rows = [
        {"chunk_index": 0, "status": "completed", "original_text": "done"},
        {"chunk_index": 4, "status": "failed", "original_text": "Fourth line"},
        {"chunk_index": 2, "status": "ok", "quality_status": "review_required",
         "original_text": "Review me"},
        {"chunk_index": 3, "status": "ok",
         "chunk_data": {"quality_status": "review_required"},
         "original_text": "Chunk review"},
        {"chunk_index": "bad", "status": "failed", "original_text": "skip"},
    ]
    issues = collect_unit_issues(rows)
    assert [i.index for i in issues] == [2, 3, 4]
    assert issues[0].review_only is True
    assert issues[1].review_only is True
    assert issues[2].review_only is False


# 7
def test_render_report_no_issues():
    epub_text = render_report(
        output_name="b.epub", file_type="epub", epub_files=[],
        generated_at=GENERATED_AT)
    assert "No untranslated chunks" in epub_text

    unit_text = render_report(
        output_name="b.txt", file_type="txt", unit_issues=[],
        generated_at=GENERATED_AT)
    assert "No failed chunks" in unit_text
    assert "Generated: 2026-01-02 03:04" in epub_text


# 8
def test_render_report_epub_with_issues():
    files = [
        FileIssues(
            href="chapter2.xhtml",
            untranslated=[1],
            not_reached=[2, 3, 4],
            total_chunks=5,
            snippets={1: "failed text", 2: "nr text", 3: "nr text", 4: "nr text"},
            position=2,
            title="Chapter Two",
        ),
    ]
    text = render_report(
        output_name="Book.epub", file_type="epub",
        epub_files=files, spine_total=4, files_not_reached=2,
        generated_at=GENERATED_AT)
    assert "[2/4] chapter2.xhtml" in text
    assert '"Chapter Two"' in text
    assert "UNTRANSLATED" in text
    assert "NOT REACHED" in text
    assert "chunk 2/5" in text
    assert "2 later file(s)" in text


# 9
def test_render_report_units_with_issues():
    issues = [
        UnitIssue(index=3, snippet="Failed text", review_only=False),
        UnitIssue(index=5, snippet="Review text", review_only=True),
    ]
    text = render_report(
        output_name="b.txt", file_type="txt",
        unit_issues=issues, raw_fallback_count=3,
        generated_at=GENERATED_AT)
    assert "FAILED" in text
    assert "REVIEW" in text
    assert "flagged for review" in text
    assert "3 chunk(s) came back" in text


# 10
def test_epub_chapter_info(tmp_path):
    epub_path = _build_epub(tmp_path / "test.epub", [
        ("chapter1.xhtml", "<h1>One</h1>"),
        ("chapter2.xhtml", "<p>No heading here.</p>", "Two"),
    ])
    info, total = epub_chapter_info(epub_path)
    assert total == 2
    assert info["chapter1.xhtml"] == (1, "One")
    assert info["chapter2.xhtml"] == (2, "Two")

    not_zip = tmp_path / "notzip.epub"
    not_zip.write_text("not a zip")
    info2, total2 = epub_chapter_info(str(not_zip))
    assert info2 == {}
    assert total2 == 0


# 11
def test_write_failure_report_epub(tmp_path, monkeypatch):
    epub_path = _build_epub(tmp_path / "Book.epub", [
        ("chapter1.xhtml", "<h1>One</h1>"),
        ("chapter2.xhtml", "<h1>Two</h1>"),
    ])
    state = SimpleNamespace(
        file_href="chapter1.xhtml",
        chunks=[{"text": "Source text"}],
        current_chunk_index=0,
        failed_chunk_indices=[0],
        placeholder_format=None,
    )
    monkeypatch.setattr(
        "src.core.failure_report.load_partial_states",
        lambda cm, tid: [state],
    )
    path = write_failure_report(
        file_type="epub",
        output_path=epub_path,
        status="partial",
        source_name="Book.epub",
        provider="ollama",
        model="qwen3",
        stats=None,
        checkpoint_manager=SimpleNamespace(),
        translation_id="t1",
        report_path=None,
    )
    assert path == str(tmp_path / "Book.report.txt")
    text = open(path, encoding="utf-8").read()
    assert "[1/2] chapter1.xhtml" in text
    assert "1 later file(s)" in text
    assert "Model:     ollama / qwen3" in text


# 12
def test_write_failure_report_txt(tmp_path):
    rows = [
        {"chunk_index": 0, "status": "completed", "original_text": "done"},
        {"chunk_index": 2, "status": "failed", "original_text": "Bad chunk"},
    ]
    cm = SimpleNamespace(db=SimpleNamespace(get_chunks=lambda tid: rows))
    output = str(tmp_path / "out.txt")
    path = write_failure_report(
        file_type="txt",
        output_path=output,
        status="partial",
        source_name=None,
        provider=None,
        model=None,
        stats={"raw_fallback_used": "x"},
        checkpoint_manager=cm,
        translation_id="t1",
        report_path=None,
    )
    assert path == str(tmp_path / "out.report.txt")
    text = open(path, encoding="utf-8").read()
    assert "FAILED" in text
    assert "Bad chunk" in text


# The web job hook: gated by the job flag or the .env default, never fatal.
def _hook_args(tmp_path, **config):
    output = tmp_path / "out.txt"
    output.write_text("translated", encoding="utf-8")
    logs = []
    cm = SimpleNamespace(db=SimpleNamespace(get_chunks=lambda tid: []))
    base = {"file_type": "txt", "model": "m", "llm_provider": "ollama"}
    base.update(config)
    return (base, "completed", str(output), {}, cm, "t1",
            lambda key, msg: logs.append(key)), logs


def test_hook_writes_when_job_flag_is_on(tmp_path, monkeypatch):
    import src.config as cfg
    from src.api.handlers import _write_failure_report_if_enabled
    monkeypatch.setattr(cfg, "WRITE_FAILURE_REPORT", False, raising=False)
    args, logs = _hook_args(tmp_path, failure_report=True)
    path = _write_failure_report_if_enabled(*args)
    assert path == str(tmp_path / "out.report.txt")
    assert logs == ["failure_report_written"]


def test_hook_uses_env_default_and_skips_refine_only(tmp_path, monkeypatch):
    import src.config as cfg
    from src.api.handlers import _write_failure_report_if_enabled
    monkeypatch.setattr(cfg, "WRITE_FAILURE_REPORT", True, raising=False)
    args, _ = _hook_args(tmp_path)
    assert _write_failure_report_if_enabled(*args) is not None
    args, _ = _hook_args(tmp_path, refine_only=True)
    assert _write_failure_report_if_enabled(*args) is None
    monkeypatch.setattr(cfg, "WRITE_FAILURE_REPORT", False, raising=False)
    args, _ = _hook_args(tmp_path)
    assert _write_failure_report_if_enabled(*args) is None


def test_hook_logs_a_write_error_instead_of_raising(tmp_path, monkeypatch):
    from src.api.handlers import _write_failure_report_if_enabled

    def boom(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("src.core.failure_report.write_failure_report", boom)
    args, logs = _hook_args(tmp_path, failure_report=True)
    assert _write_failure_report_if_enabled(*args) is None
    assert logs == ["failure_report_error"]


# Chunks kept with residue after their retry, collected from the log.
def _review_event(sample="desde", snippet="我叫陈默"):
    return {"type": RESIDUE_REVIEW_TYPE, "kind": "foreign", "sample": sample,
            "source_snippet": snippet}


def test_collector_records_review_events_and_forwards_everything():
    seen = []
    collector = ResidueReviewCollector()
    log = collector.wrap(lambda *args: seen.append(args))
    log("source_residue_review", "kept", _review_event())
    log("source_residue_review", "kept again", _review_event())   # duplicate
    log("progress", "p", {"type": "progress"})
    log("plain", "no data")
    assert collector.items == [ResidueReviewItem("foreign", "desde", "我叫陈默")]
    assert seen == [("source_residue_review", "kept", _review_event()),
                    ("source_residue_review", "kept again", _review_event()),
                    ("progress", "p", {"type": "progress"}),
                    ("plain", "no data")]


def test_collector_works_without_a_callback():
    collector = ResidueReviewCollector()
    collector.wrap(None)("source_residue_review", "kept", _review_event())
    assert len(collector.items) == 1


def test_render_report_lists_review_items_instead_of_nothing_recorded():
    items = [ResidueReviewItem("foreign", "nhân寸步不离", "少爷，天快黑了"),
             ResidueReviewItem("echo", "The End", "")]
    for file_type in ("txt", "epub"):
        text = render_report(output_name="b", file_type=file_type, unit_issues=[],
                             epub_files=[], residue_reviews=items,
                             generated_at=GENERATED_AT)
        assert "No failed chunks" not in text and "No untranslated chunks" not in text
        assert "Kept after a retry: 2 chunk(s)" in text
        assert 'LEFTOVER      "少爷，天快黑了"' in text
        assert "words in another language: nhân寸步不离" in text
        assert "source text returned unchanged: The End" in text


def test_render_report_keeps_failed_chunks_above_review_items():
    text = render_report(output_name="b.txt", file_type="txt",
                         unit_issues=[UnitIssue(index=1, snippet="Bad chunk")],
                         residue_reviews=[ResidueReviewItem("foreign", "desde", "x")],
                         generated_at=GENERATED_AT)
    assert text.index("FAILED") < text.index("Kept after a retry") < text.index("LEFTOVER")
    assert "\n\n\n" not in text


def test_write_failure_report_passes_review_items(tmp_path):
    cm = SimpleNamespace(db=SimpleNamespace(get_chunks=lambda tid: []))
    path = write_failure_report(
        file_type="txt", output_path=str(tmp_path / "out.txt"), status="completed",
        checkpoint_manager=cm, translation_id="t1",
        residue_reviews=[ResidueReviewItem("foreign", "desde", "我叫陈默")])
    text = open(path, encoding="utf-8").read()
    assert "LEFTOVER" in text and "desde" in text


def test_hook_passes_review_items(tmp_path):
    from src.api.handlers import _write_failure_report_if_enabled
    args, _logs = _hook_args(tmp_path, failure_report=True)
    (tmp_path / "out.txt").write_text("ta chết desde lâu rồi", encoding="utf-8")
    path = _write_failure_report_if_enabled(
        *args, residue_reviews=[ResidueReviewItem("foreign", "desde", "我叫陈默")])
    assert "desde" in open(path, encoding="utf-8").read()


# Review items survive a resume and leave the report once fixed in the output.
def test_collector_appends_items_to_its_store(tmp_path):
    store = str(tmp_path / "job" / "residue_reviews.jsonl")
    first_run = ResidueReviewCollector(store)
    first_run.record(_review_event("desde", "我叫陈默"))
    second_run = ResidueReviewCollector(store)            # a resumed job
    second_run.record(_review_event("Electricity", "The power went out"))
    second_run.record(_review_event("Electricity", "The power went out"))
    assert load_residue_reviews(store) == [
        ResidueReviewItem("foreign", "desde", "我叫陈默"),
        ResidueReviewItem("foreign", "Electricity", "The power went out"),
    ]


def test_store_lives_in_the_job_upload_folder(tmp_path):
    cm = SimpleNamespace(uploads_dir=tmp_path)
    assert residue_review_store(cm, "job1") == str(tmp_path / "job1" / "residue_reviews.jsonl")
    assert residue_review_store(cm, None) is None
    assert residue_review_store(SimpleNamespace(), "job1") is None
    assert load_residue_reviews(None) == []


def test_still_in_output_checks_words_and_excerpts():
    text = "Ta chết desde lâu rồi. Electricity-free. The End"
    assert still_in_output(ResidueReviewItem("foreign", "desde"), text)
    assert still_in_output(ResidueReviewItem("foreign", "xyz, Electricity"), text)
    assert not still_in_output(ResidueReviewItem("foreign", "des"), text)       # whole words
    assert not still_in_output(ResidueReviewItem("foreign", "nhân寸步不离"), text)
    # A truncated word list never matches on its cut-off last word.
    assert not still_in_output(ResidueReviewItem("foreign", "xyz, Elec…"), text)
    assert still_in_output(ResidueReviewItem("echo", "The End"), text)
    assert still_in_output(ResidueReviewItem("script", "Electricity-free. The…"), text)
    assert not still_in_output(ResidueReviewItem("echo", "Gone now"), text)
    assert still_in_output(ResidueReviewItem("foreign", "desde"), None)          # unknown output


def test_read_output_text_handles_archives_and_split_runs(tmp_path):
    docx = tmp_path / "out.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml",
                   "<w:p><w:r><w:t>chết des</w:t></w:r><w:r><w:t>de lâu</w:t></w:r></w:p>"
                   "<w:p><w:r><w:t>Tom &amp; Jerry</w:t></w:r></w:p>")
    text = read_output_text(str(docx))
    assert still_in_output(ResidueReviewItem("foreign", "desde"), text)   # joined runs
    assert still_in_output(ResidueReviewItem("foreign", "lâu"), text)
    assert "Tom & Jerry" in text
    assert read_output_text(str(tmp_path / "missing.txt")) is None


def test_write_failure_report_merges_stored_items_and_drops_fixed_ones(tmp_path):
    cm = SimpleNamespace(uploads_dir=tmp_path / "uploads",
                         db=SimpleNamespace(get_chunks=lambda tid: []))
    store = residue_review_store(cm, "job1")
    earlier = ResidueReviewCollector(store)
    earlier.record(_review_event("desde", "我叫陈默"))
    earlier.record(_review_event("Electricity", "The power went out"))   # fixed later
    output = tmp_path / "out.txt"
    output.write_text("Ta chết desde lâu rồi. Điện bị cắt.", encoding="utf-8")
    path = write_failure_report(
        file_type="txt", output_path=str(output), status="completed",
        checkpoint_manager=cm, translation_id="job1",
        residue_reviews=[ResidueReviewItem("foreign", "desde", "我叫陈默")])
    text = open(path, encoding="utf-8").read()
    assert "Kept after a retry: 1 chunk(s)" in text
    assert "desde" in text and "Electricity" not in text
