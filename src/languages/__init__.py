"""Target-language packs.

Each subpackage holds the rules, vocabulary and prompt text that only make
sense for one target language. Pipeline code looks a pack up through the
language profile code (see src.utils.language_profiles) instead of carrying
language-specific literals itself.
"""

from typing import Iterable, List, Optional


def stray_words(text: str, target_language: Optional[str],
                allowed: Iterable[str] = ()) -> Optional[List[str]]:
    """Words of ``text`` that cannot belong to ``target_language``.

    Only a pack that knows the shape of its words can answer: Vietnamese
    checks that every word is a well-formed syllable or a common loanword.
    Words found in the ``allowed`` strings (the source text, glossary terms)
    are accepted.

    Returns:
        The stray words in order, deduplicated (possibly empty), or None when
        the target language has no such check.
    """
    from src.utils.language_profiles import is_target_language

    if not is_target_language(target_language, "vi"):
        return None
    from src.languages.vietnamese.syllables import stray_words as vietnamese_stray_words

    return vietnamese_stray_words(text, allowed)
