"""Tests for the Vietnamese syllable checker and for the metrics that use it.

Every expected value here is the behaviour of the code as written, not of an
ideal grammar: the rhyme tables in ``syllables.py`` decide what counts as a
Vietnamese syllable ("cười" is c + ươi, "Ceiverd" fits no initial and rhyme),
and ``metrics.py`` decides which tokens a Vietnamese output may borrow.
"""

from __future__ import annotations

import dataclasses

import pytest

from src.config import TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT
from src.languages.vietnamese.syllables import (
    invalid_syllables,
    is_vietnamese_syllable,
    tokens,
)
from tests.prompt_eval.metrics import (
    FAIL,
    NA,
    PASS,
    addressing_problems,
    contains_form,
    details,
    invalid_tokens,
    score,
)
from tests.prompt_eval.model import Case

BASE = Case(id="V", builder="translate", source_language="English",
            target_language="Vietnamese", text="Leo found his sister.\n\nShe smiled.",
            has_placeholders=False)


def tagged(text: str) -> str:
    """The ``raw`` argument ``score`` expects: ``text`` wrapped in the tags."""
    return f"{TRANSLATE_TAG_IN}{text}{TRANSLATE_TAG_OUT}"


@pytest.mark.parametrize("token,expected", [
    # Tone marks are stripped, vowel-quality marks are not.
    ("nghiêng", True),
    ("giếng", True),
    ("gì", True),
    ("quyển", True),
    ("khuya", True),
    ("người", True),
    ("thương", True),
    ("khuyên", True),
    ("oanh", True),
    ("Đường", True),
    ("ạ", True),
    ("ừ", True),
    # "leo" is l + eo: well formed, so a name written that way is accepted.
    ("Leo", True),
    # No initial at all, or an initial plus a rhyme the tables do not hold.
    ("Ceiverd", False),
    ("whenever", False),
    ("laburnum", False),
    ("xyz", False),
    ("Mira", False),
    ("Marcus", False),
    ("Clara", False),
    ("ph", False),
    ("", False),
])
def test_is_vietnamese_syllable(token: str, expected: bool) -> None:
    assert is_vietnamese_syllable(token) == expected


def test_tokens_splits_on_digits_and_punctuation() -> None:
    assert tokens("chị-em 3con, ạ!") == ["chị", "em", "con", "ạ"]


def test_invalid_syllables_deduplicates_and_honours_allowed() -> None:
    text = "Marcus gặp Markus. marcus cười."
    # In order; "gặp" is a syllable and never reported; "marcus" is a repeat of
    # "Marcus" (deduplicated case-insensitively), so it is not reported twice,
    # and "cười" is a well-formed syllable.
    assert invalid_syllables(text) == ["Marcus", "Markus"]
    # Tokens of an `allowed` string are accepted, so "Markus" drops out.
    assert invalid_syllables(text, allowed=["Markus"]) == ["Marcus"]


def test_contains_form_matches_whole_words() -> None:
    assert not contains_form("thanh niên", "anh")
    assert contains_form("Anh nói", "anh")
    assert contains_form("thưa cậu chủ,", "cậu chủ")
    assert not contains_form("cậu chủng", "cậu chủ")


def test_addressing_problems() -> None:
    case = dataclasses.replace(BASE, addressing_expect=(("chị",), ("em", "con")),
                               addressing_forbidden=("bạn",))
    assert addressing_problems(case, "Chào bạn.") == {
        "missing": [["chị"], ["em", "con"]],
        "forbidden": ["bạn"],
    }
    # Every expected group has a form present and nothing forbidden is there.
    assert addressing_problems(case, "Chị ơi, con đây.") == {}


def test_score_addressing() -> None:
    # No expectation and no prohibition: the metric does not apply.
    out = "Chị ơi, em đây."
    assert score(BASE, tagged(out), out)["addressing"] == NA

    case = dataclasses.replace(BASE, addressing_forbidden=("bạn",))
    out = "Cảm ơn bạn."
    assert score(case, tagged(out), out)["addressing"] == FAIL

    case = dataclasses.replace(BASE, addressing_expect=(("chị",), ("em", "con")),
                               addressing_forbidden=("bạn",))
    out = "Chị ơi, con đây."
    assert score(case, tagged(out), out)["addressing"] == PASS


def test_score_syllables() -> None:
    french = dataclasses.replace(BASE, target_language="French")
    out = "Anh ấy nói whenever."
    assert score(french, tagged(out), out)["syllables"] == NA

    case = dataclasses.replace(BASE, text="Leo found Mira.")
    # "Leo" is written in the source, so only "whenever" is a stray token.
    out = "Leo tìm thấy whenever."
    assert score(case, tagged(out), out)["syllables"] == FAIL
    assert details(case, out) == {"syllables": ["whenever"]}

    # Both names come from the source text, so nothing is stray.
    out = "Leo tìm thấy Mira."
    assert score(case, tagged(out), out)["syllables"] == PASS


def test_invalid_tokens_accepts_allowed_tokens_characters_and_glossary_terms() -> None:
    out = "Mira nói với Clara. Ceiverd cười."

    case = dataclasses.replace(BASE, context={"characters": ["Mira", "Clara"],
                                              "glossary": []})
    assert invalid_tokens(case, out) == ["Ceiverd"]

    allowed = dataclasses.replace(case, allowed_tokens=("Ceiverd",))
    assert invalid_tokens(allowed, out) == []

    terms = dataclasses.replace(case, context={"characters": ["Mira"], "glossary": []},
                                prompt_options={"glossary_terms": {"clara": "Clara"}})
    assert invalid_tokens(terms, out) == ["Ceiverd"]
