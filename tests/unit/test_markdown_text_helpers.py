"""Markdown files reach every helper that reads plain text: sampling, cost estimation and glossary term suggestion."""

import pytest

from src.api.blueprints.cost_routes import _extract_text_for_estimation
from src.api.blueprints.glossary_routes import _NER_TEXT_EXTS
from src.api.blueprints.sample_routes import _extract_plain_text
from src.core.adapters.translate_file import get_file_type_from_path

CONTENT = "# Title\n\nSome *prose* here.\n"


def test_sampling_reads_markdown_as_text(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text(CONTENT, encoding="utf-8")
    assert _extract_plain_text(str(path), "md") == CONTENT


def test_sampling_still_rejects_unknown_types(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text(CONTENT, encoding="utf-8")
    with pytest.raises(ValueError):
        _extract_plain_text(str(path), "xyz")


@pytest.mark.parametrize("suffix", [".md", ".markdown"])
def test_cost_estimate_reads_markdown(tmp_path, suffix):
    path = tmp_path / f"doc{suffix}"
    path.write_text(CONTENT, encoding="utf-8")
    assert _extract_text_for_estimation(path) == CONTENT


def test_glossary_suggestion_accepts_markdown():
    assert ".md" in _NER_TEXT_EXTS
    assert ".markdown" in _NER_TEXT_EXTS


@pytest.mark.parametrize("name", ["notes.md", "NOTES.MARKDOWN"])
def test_build_output_type_from_path(name):
    assert get_file_type_from_path(name) == "md"
