"""A web job lists in its failure report the chunks kept with leftover text
in every run, including the runs before a resume.

The review items are collected from the job's log while it runs and saved in
its upload folder (see src.core.failure_report), so a resumed job still
reports the chunks its earlier run translated.
"""

from types import SimpleNamespace

import pytest

from src.api import handlers
from src.core.failure_report import RESIDUE_REVIEW_TYPE
from tests.unit.test_job_failure_terminal_state import (
    FakeCheckpointManager,
    FakeSocketIO,
    FakeStateManager,
    _config,
)


def _event(sample, snippet):
    return {"type": RESIDUE_REVIEW_TYPE, "kind": "foreign", "sample": sample,
            "source_snippet": snippet}


async def _run_job(tmp_path, monkeypatch, checkpoint_manager, translate_impl):
    state_manager = FakeStateManager(checkpoint_manager)

    async def fake_translate_file(**kwargs):
        await translate_impl(state_manager, **kwargs)

    monkeypatch.setattr(handlers, "translate_file", fake_translate_file)
    output_dir = tmp_path / "out"
    output_dir.mkdir(exist_ok=True)
    config = {**_config(), "target_language": "Vietnamese", "failure_report": True}
    await handlers.perform_actual_translation(
        "trans_1", config, state_manager, str(output_dir), FakeSocketIO())
    return output_dir


@pytest.mark.asyncio
async def test_resumed_job_reports_items_of_both_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers, "emit_update", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "notify", lambda *a, **k: None)
    checkpoint_manager = FakeCheckpointManager()
    checkpoint_manager.uploads_dir = tmp_path / "uploads"
    checkpoint_manager.db = SimpleNamespace(get_chunks=lambda tid: [])

    async def first_run(state, **kwargs):
        kwargs["log_callback"]("source_residue_review", "kept", _event("desde", "我叫陈默"))
        state.fields["status"] = "error"      # stops before the report is written

    async def second_run(state, **kwargs):
        kwargs["log_callback"]("source_residue_review", "kept",
                               _event("Electricity", "The power went out"))
        with open(kwargs["output_filepath"], "w", encoding="utf-8") as handle:
            handle.write("Ta chết desde lâu rồi. Electricity bị cắt.")

    await _run_job(tmp_path, monkeypatch, checkpoint_manager, first_run)
    output_dir = await _run_job(tmp_path, monkeypatch, checkpoint_manager, second_run)

    report = (output_dir / "out.report.txt").read_text(encoding="utf-8")
    assert "Kept after a retry: 2 chunk(s)" in report
    assert "desde" in report and "Electricity" in report
