"""translate_file registers the job for the formats it hands to legacy pipelines.

EPUB and DOCX skip the generic translator, which is where a CLI job used to be
registered. Without a row in translation_jobs every chunk write hit the foreign
key on translation_chunks, so a CLI run stored no chunks at all.
"""

from types import SimpleNamespace

import pytest
from docx import Document


class _EchoClient:
    """Draft client that answers every prompt with a plausible translation."""

    model = "mock-model"

    async def generate(self, prompt, timeout=None, system_prompt=None, **kwargs):
        from src.core.llm.base import LLMResponse

        return LLMResponse(
            content=(
                "<TRANSLATION_START>Ceci est un paragraphe traduit."
                "<TRANSLATION_END>"
            ),
            prompt_tokens=50,
            completion_tokens=20,
            context_used=70,
            context_limit=8000,
        )

    def extract_translation(self, response):
        start = response.index("<TRANSLATION_START>") + len("<TRANSLATION_START>")
        return response[start:response.index("<TRANSLATION_END>")]


@pytest.fixture
def checkpoint_manager(tmp_path):
    from src.persistence.checkpoint_manager import CheckpointManager

    manager = CheckpointManager(db_path=str(tmp_path / "jobs.db"))
    manager.uploads_dir = tmp_path / "uploads"
    manager.uploads_dir.mkdir()
    return manager


def _patch_clients(monkeypatch):
    import src.core.llm.runtime as runtime

    client = _EchoClient()
    spec = SimpleNamespace(provider="ollama", model="mock-model")
    monkeypatch.setattr(
        runtime,
        "build_draft_and_editor_clients",
        lambda **_kwargs: (client, client, spec, spec),
    )


@pytest.mark.asyncio
async def test_cli_docx_job_is_registered_and_stores_chunks(
    monkeypatch, tmp_path, checkpoint_manager
):
    from src.core.adapters.translate_file import translate_file

    _patch_clients(monkeypatch)
    input_path = tmp_path / "book.docx"
    doc = Document()
    doc.add_paragraph("This is a simple paragraph.")
    doc.add_paragraph("This is another paragraph.")
    doc.save(input_path)

    translation_id = "cli_docx_job"
    await translate_file(
        input_filepath=str(input_path),
        output_filepath=str(tmp_path / "book_fr.docx"),
        source_language="English",
        target_language="French",
        model_name="mock-model",
        llm_provider="ollama",
        checkpoint_manager=checkpoint_manager,
        translation_id=translation_id,
    )

    job = checkpoint_manager.get_job(translation_id)
    assert job is not None
    assert job["file_type"] == "docx"
    assert checkpoint_manager.db.get_chunks(translation_id)


@pytest.mark.asyncio
async def test_existing_job_is_not_registered_again(
    monkeypatch, tmp_path, checkpoint_manager
):
    """A web job is registered by its handler before translate_file runs."""
    from src.core.adapters.translate_file import translate_file

    _patch_clients(monkeypatch)
    input_path = tmp_path / "book.docx"
    doc = Document()
    doc.add_paragraph("This is a simple paragraph.")
    doc.save(input_path)

    translation_id = "web_docx_job"
    checkpoint_manager.start_job(
        translation_id, "docx", {"origin": "web-handler"}, None
    )
    calls = []
    original_start_job = checkpoint_manager.start_job
    monkeypatch.setattr(
        checkpoint_manager,
        "start_job",
        lambda *args, **kwargs: calls.append(args) or original_start_job(
            *args, **kwargs
        ),
    )

    await translate_file(
        input_filepath=str(input_path),
        output_filepath=str(tmp_path / "book_fr.docx"),
        source_language="English",
        target_language="French",
        model_name="mock-model",
        llm_provider="ollama",
        checkpoint_manager=checkpoint_manager,
        translation_id=translation_id,
    )

    assert calls == []
    assert checkpoint_manager.get_job(translation_id)["config"]["origin"] == (
        "web-handler"
    )
    assert checkpoint_manager.db.get_chunks(translation_id)
