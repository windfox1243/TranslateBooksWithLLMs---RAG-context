"""An answer that opens the translation tag but never closes it is retried once.

On cloud providers there is no adaptive context to grow, so the chunk failed
on the first cut-off answer although the same prompt usually went through on
a second call. A provider-reported output limit (finish_reason: length) is
still not retried. (Ported from upstream 533c6245.)
"""

from unittest.mock import Mock

import pytest

from src.core.llm.base import LLMResponse
from src.core.translator import _make_llm_request_with_adaptive_context

UNCLOSED = "<TRANSLATION>La pluie"
CLOSED = "<TRANSLATION>La pluie tombait.</TRANSLATION>"


def _extract_translation(raw):
    start = raw.find("<TRANSLATION>")
    end = raw.find("</TRANSLATION>")
    if start == -1 or end == -1:
        return None
    return raw[start + len("<TRANSLATION>"):end]


@pytest.fixture(autouse=True)
def _bare_prompt(monkeypatch):
    import src.core.translator as translator

    def fake_prompt(content, *args, **kwargs):
        return Mock(system="", user=f"<<<{content}>>>")

    monkeypatch.setattr(translator, "generate_translation_prompt", fake_prompt)


async def _run(*responses):
    """Translate one chunk; returns (translation, generate call count, log keys)."""
    calls, logged = [], []

    async def generate(prompt, system_prompt=None):
        calls.append(prompt)
        return responses[len(calls) - 1]

    client = Mock()
    client.generate = generate
    client.extract_translation = _extract_translation
    translated, _, _ = await _make_llm_request_with_adaptive_context(
        main_content="The rain was falling.", context_before="", context_after="",
        previous_translation_context="", source_language="English",
        target_language="French", model="m", llm_client=client,
        log_callback=lambda key, message: logged.append(key), has_placeholders=True,
    )
    return translated, len(calls), logged


def _resp(content, **kwargs):
    return LLMResponse(content=content, context_used=1, context_limit=4096, **kwargs)


@pytest.mark.asyncio
async def test_unclosed_answer_is_retried_once():
    translated, calls, logged = await _run(_resp(UNCLOSED), _resp(CLOSED))
    assert translated == "La pluie tombait."
    assert calls == 2
    assert "unclosed_tag_retry" in logged


@pytest.mark.asyncio
async def test_second_unclosed_answer_fails_without_looping():
    translated, calls, _ = await _run(_resp(UNCLOSED), _resp(UNCLOSED))
    assert translated is None
    assert calls == 2


@pytest.mark.asyncio
async def test_provider_output_limit_is_not_retried():
    translated, calls, logged = await _run(_resp(UNCLOSED, finish_reason="length"))
    assert translated is None
    assert calls == 1
    assert "unclosed_tag_retry" not in logged


@pytest.mark.asyncio
async def test_clean_answer_costs_one_call():
    translated, calls, logged = await _run(_resp(CLOSED))
    assert translated == "La pluie tombait."
    assert calls == 1
    assert "unclosed_tag_retry" not in logged
