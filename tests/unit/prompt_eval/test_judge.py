"""Pairwise judge: label order, verdict parsing and filling both records."""

import asyncio
from types import SimpleNamespace

from tests.prompt_eval.judge import (
    build_prompt,
    count_judge_failures,
    judge_pairs,
    parse_verdict,
    swapped,
)
from tests.prompt_eval.model import Case, RunRecord, Target


def make_case(case_id, builder="translate", context=None):
    return Case(id=case_id, builder=builder, source_language="English",
                target_language="Vietnamese", text="Some text.", has_placeholders=False,
                notes="why", context=context or {})


def make_record(case_id, arm, extracted="Văn bản.", target="ollama:m", repeat=0):
    return RunRecord(case_id=case_id, arm=arm, target=target, repeat=repeat, raw="r",
                     extracted=extracted, prompt_tokens=None, completion_tokens=None,
                     elapsed_s=0.0, metrics={})


class FakeProvider:
    def __init__(self, answers):
        self.answers = answers
        self.prompts = []
        self.closed = False

    async def generate(self, user, system_prompt=None):
        self.prompts.append((system_prompt, user))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(content=answer)

    async def close(self):
        self.closed = True


def factory_for(provider):
    def factory(name, model=None, **kwargs):
        return provider
    return factory


def test_swapped_is_stable_and_varies():
    first = swapped("ollama:m", "C1", 0)
    assert swapped("ollama:m", "C1", 0) == first
    flips = {swapped("ollama:m", f"C{i}", 0) for i in range(20)}
    assert flips == {True, False}


def test_parse_verdict_accepts_letters_and_tie():
    assert parse_verdict('{"winner": "a", "reason": "fewer errors"}') == {
        "winner": "A", "reason": "fewer errors"}
    assert parse_verdict('Sure. {"winner": "TIE", "reason": ""}')["winner"] == "tie"


def test_parse_verdict_skips_thinking_and_takes_last_valid_object():
    raw = ('<think>{"winner": "A", "reason": "draft"}</think>'
           '{"winner": "maybe"} {"winner": "B", "reason": "final"}')
    assert parse_verdict(raw) == {"winner": "B", "reason": "final"}


def test_parse_verdict_rejects_garbage():
    assert parse_verdict(None) is None
    assert parse_verdict("") is None
    assert parse_verdict("B is better") is None
    assert parse_verdict('{"winner": "C"}') is None


def test_build_prompt_shows_context_and_both_translations():
    case = make_case("C1", context={
        "characters": ["- Mira: female"],
        "addressing": [{"speaker": "Leo", "addressee": "Mira", "self": "em", "target": "chị"}],
        "narrator": "Third person.",
    })
    system, user = build_prompt(case, "first text", "second text")
    assert "Vietnamese" in system
    assert "- Mira: female" in user
    assert "- Leo speaking to Mira: calls themself 'em', calls them 'chị'" in user
    assert "Third person." in user
    assert user.index("Translation A") < user.index("first text") < user.index("Translation B")
    assert user.index("Translation B") < user.index("second text")


def test_judge_pairs_maps_letters_back_to_arms():
    cases = [make_case("C1"), make_case("C2")]
    records = [make_record("C1", "baseline", "base one"), make_record("C1", "candidate", "cand one"),
               make_record("C2", "baseline", "base two"), make_record("C2", "candidate", "cand two")]
    provider = FakeProvider(['{"winner": "A", "reason": "r1"}', '{"winner": "tie", "reason": "r2"}'])
    asyncio.run(judge_pairs(records, cases, Target("openai", "j"), factory_for(provider)))

    assert provider.closed
    # Pairs are judged in sorted order, so the first prompt is C1.
    shown_first = "cand one" if swapped("ollama:m", "C1", 0) else "base one"
    assert provider.prompts[0][1].index(shown_first) < provider.prompts[0][1].index("Translation B")
    expected_c1 = "candidate" if swapped("ollama:m", "C1", 0) else "baseline"
    assert records[0].judge["winner"] == expected_c1
    assert records[1].judge == records[0].judge
    assert records[1].judge["reason"] == "r1"
    assert records[1].judge["judge"] == str(Target("openai", "j"))
    assert records[3].judge["winner"] == "tie"


def test_judge_pairs_skips_ineligible_and_tolerates_failures():
    cases = [make_case("OK"), make_case("BAD"), make_case("EMPTY"), make_case("R", builder="refine")]
    records = [make_record("BAD", "baseline"), make_record("BAD", "candidate"),
               make_record("EMPTY", "baseline"), make_record("EMPTY", "candidate", extracted="  "),
               make_record("OK", "baseline"), make_record("OK", "candidate"),
               make_record("R", "baseline"), make_record("R", "candidate"),
               make_record("SOLO", "candidate")]
    # Sorted order of eligible pairs: BAD, then OK.
    provider = FakeProvider([RuntimeError("judge down"), '{"winner": "B", "reason": "ok"}'])
    asyncio.run(judge_pairs(records, cases, Target("openai", "j"), factory_for(provider)))

    assert len(provider.prompts) == 2
    assert records[1].judge is None          # provider error tolerated
    assert records[3].judge is None          # nothing extracted on one arm
    assert records[5].judge is not None
    assert records[7].judge is None          # refine is not judged
    assert records[8].judge is None          # no baseline to compare with
    assert count_judge_failures(records, cases) == 1


def test_judge_pairs_leaves_unparsable_answers_unjudged():
    cases = [make_case("C1")]
    records = [make_record("C1", "baseline"), make_record("C1", "candidate")]
    provider = FakeProvider(["I prefer the second one."])
    asyncio.run(judge_pairs(records, cases, Target("openai", "j"), factory_for(provider)))
    assert records[1].judge is None
    assert count_judge_failures(records, cases) == 1
