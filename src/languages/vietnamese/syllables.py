"""Vietnamese syllable validity.

Written Vietnamese is a sequence of syllables with a small, regular structure:
an optional initial consonant, a rhyme (optional medial o/u, a vowel nucleus,
an optional final) and one tone mark. A token outside that structure is not a
Vietnamese word: a foreign name, a word left in another language, or a word
the model made up ("Ceiverd"). The check is deliberately permissive about
spelling conventions (gh/g, k/c, tone placement), because its job is to catch
tokens that cannot be Vietnamese at all, not to proofread.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

# Combining marks for the five tones. They are removed before matching; the
# vowel-quality marks (circumflex, breve, horn) are kept.
_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}

_INITIALS = (
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
)

_OPEN_RHYMES = (
    "a", "e", "ê", "i", "y", "o", "ô", "ơ", "u", "ư",
    "ia", "ua", "ưa", "ya",
    "oa", "oe", "uê", "uy", "uơ", "uya",
)
_GLIDE_RHYMES = (
    "ai", "ao", "au", "ay", "âu", "ây", "eo", "êu", "iu", "oi", "ôi", "ơi",
    "ui", "ưi", "ưu", "iêu", "yêu", "uôi", "ươi", "ươu",
    "oai", "oay", "oao", "oeo", "uây", "uyu",
)
# Nucleus -> finals it takes. Finals: m n ng nh p t c ch.
_CLOSED = {
    "a": "m n ng nh p t c ch",
    "ă": "m n ng p t c",
    "â": "m n ng p t c",
    "e": "m n ng p t c",
    "ê": "m n nh p t ch",
    "i": "m n nh p t ch",
    "y": "nh t n ch",
    "o": "m n ng p t c",
    "oo": "ng c",
    "ô": "m n ng p t c",
    "ơ": "m n p t",
    "u": "m n ng p t c",
    "ư": "m n ng t c",
    "iê": "m n ng p t c",
    "yê": "m n t",
    "uô": "m n ng t c",
    "ươ": "m n ng p t c",
    "oa": "m n ng nh p t c ch",
    "oă": "m n ng t c",
    "oe": "n t",
    "uâ": "n ng t",
    "uê": "nh ch",
    "uy": "n nh p t ch",
    "uyê": "n t",
}

_RHYMES = frozenset(
    list(_OPEN_RHYMES)
    + list(_GLIDE_RHYMES)
    + [nucleus + final for nucleus, finals in _CLOSED.items() for final in finals.split()]
)

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _strip_tone(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word)
    kept = "".join(ch for ch in decomposed if ch not in _TONE_MARKS)
    return unicodedata.normalize("NFC", kept)


def is_vietnamese_syllable(token: str) -> bool:
    """True when ``token`` (one word, any case) is a well-formed Vietnamese syllable."""
    word = _strip_tone(token.lower())
    if not word:
        return False
    if word in _RHYMES or word == "gi":
        return True
    for initial in _INITIALS:
        if word.startswith(initial) and word[len(initial):] in _RHYMES:
            return True
    # "gi" + rhyme starting with i ("giếng" = g + iêng, "gìn" = gi + in) is
    # covered above; "qu" + rhyme starting with u never occurs.
    return False


def tokens(text: str) -> List[str]:
    """The letter-only tokens of ``text`` (digits and punctuation split them)."""
    return _TOKEN_RE.findall(text)


# Loanwords that Vietnamese prose writes in their Latin form. They are not
# syllables, but a translation that uses them has not left anything behind.
LOANWORDS = frozenset({
    "album", "alô", "amip", "axit", "bazơ", "camera", "cappuccino", "casino",
    "cocktail", "email", "fan", "festival", "file", "game", "gas", "golf",
    "guitar", "hamburger", "hemoglobin", "internet", "jazz", "karaoke",
    "laptop", "logo", "menu", "mascara", "online", "oxy", "piano", "pizza",
    "protein", "radio", "robot", "rock", "salad", "selfie", "show", "sofa",
    "spa", "studio", "taxi", "tennis", "valse", "video", "virus", "vitamin",
    "website", "whisky", "wifi", "yoga",
})


def invalid_syllables(text: str, allowed: Iterable[str] = ()) -> List[str]:
    """Tokens of ``text`` that are not Vietnamese syllables, in order, deduplicated.

    ``allowed`` holds strings whose own tokens are accepted anyway (names kept
    from the source, glossary renderings, the source text itself).
    """
    accepted = {token.lower() for item in allowed for token in tokens(item)}
    seen = set()
    out: List[str] = []
    for token in tokens(text):
        key = token.lower()
        if key in seen or key in accepted:
            continue
        seen.add(key)
        if not is_vietnamese_syllable(token):
            out.append(token)
    return out


def stray_words(text: str, allowed: Iterable[str] = ()) -> List[str]:
    """Words of ``text`` that a Vietnamese translation should not contain.

    These are the invalid syllables minus what legitimately stays foreign:
    words of the ``allowed`` strings (source text, glossary terms), common
    loanwords, and all-capital Latin words, which are acronyms far more often
    than leftovers.
    """
    return [word for word in invalid_syllables(text, allowed)
            if word.lower() not in LOANWORDS and not (word.isascii() and word.isupper())]
