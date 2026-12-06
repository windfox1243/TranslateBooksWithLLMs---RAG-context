"""Optional pairwise LLM judge.

For each target, case and repeat, the judge model sees the source and the two
translations (baseline and candidate) under the neutral labels A and B, in an
order fixed by a hash of the pair so neither arm always comes first, and
answers which one is better or that they are equal. A model is much steadier
at choosing between two versions than at scoring one on an absolute scale.

Verdicts are informative only: they never change the regression verdict,
which stays with the deterministic metrics. Only translate cases are judged.

The fork replaces upstream's absolute scoring (benchmark.evaluator) with this
pairwise judge.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from typing import Callable, Iterable, Optional

from tests.prompt_eval.model import Case, RunRecord, Target

WINNERS = ("baseline", "candidate", "tie")
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

JUDGE_SYSTEM = (
    "You are an expert literary translator and reviewer. You compare two "
    "translations of the same source passage and decide which one a careful "
    "editor would publish. Judge, in this order: faithfulness (nothing added, "
    "dropped or mistranslated), consistency with the story context given "
    "(names, gender, how characters address each other), and natural, "
    "idiomatic {target} prose. Ignore formatting differences such as line "
    "breaks. If neither is clearly better, answer tie.\n\n"
    "Answer with one JSON object and nothing else: "
    '{{"winner": "A" | "B" | "tie", "reason": "<one sentence>"}}'
)


def judge_eligible(record: RunRecord, case: Case) -> bool:
    return case.builder == "translate" and bool(record.extracted and record.extracted.strip())


def swapped(target: str, case_id: str, repeat: int) -> bool:
    """True when the candidate is shown as A. Stable across runs."""
    digest = hashlib.sha256(f"{target}|{case_id}|{repeat}".encode("utf-8")).digest()
    return digest[0] % 2 == 1


def _context_lines(case: Case) -> list[str]:
    context = case.context or {}
    lines = list(context.get("characters") or []) + list(context.get("glossary") or [])
    for rule in context.get("addressing") or []:
        self_ref = f"calls themself '{rule['self']}', " if rule.get("self") else ""
        lines.append(f"- {rule['speaker']} speaking to {rule['addressee']}: "
                     f"{self_ref}calls them '{rule['target']}'")
    if context.get("relationships"):
        lines.append(str(context["relationships"]))
    if context.get("narrator"):
        lines.append(str(context["narrator"]))
    return lines


def build_prompt(case: Case, first: str, second: str) -> tuple[str, str]:
    """(system, user) for one comparison; ``first`` is shown as A."""
    system = JUDGE_SYSTEM.format(target=case.target_language)
    parts = [f"Source ({case.source_language}):\n{case.text}"]
    context = _context_lines(case)
    if context:
        parts.append("Story context the translator was given:\n" + "\n".join(context))
    parts.append(f"Translation A ({case.target_language}):\n{first}")
    parts.append(f"Translation B ({case.target_language}):\n{second}")
    parts.append("Which translation is better? Answer with the JSON object only.")
    return system, "\n\n".join(parts)


def parse_verdict(raw: Optional[str]) -> Optional[dict]:
    """{"winner": "A"|"B"|"tie", "reason": str} from the judge's answer, or None."""
    if not raw:
        return None
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    for match in reversed(_JSON_RE.findall(text)):
        try:
            data = json.loads(match)
        except ValueError:
            continue
        winner = str(data.get("winner", "")).strip()
        if winner.upper() in ("A", "B"):
            winner = winner.upper()
        elif winner.lower() == "tie":
            winner = "tie"
        else:
            continue
        return {"winner": winner, "reason": str(data.get("reason", "")).strip()}
    return None


def pairs(records: Iterable[RunRecord]) -> dict:
    """(target, case_id, repeat) -> {"baseline": record, "candidate": record}."""
    grouped: dict = {}
    for record in records:
        grouped.setdefault((record.target, record.case_id, record.repeat), {})[record.arm] = record
    return {key: arms for key, arms in grouped.items()
            if "baseline" in arms and "candidate" in arms}


async def judge_pairs(
    records: list[RunRecord],
    cases: Iterable[Case],
    judge: Target,
    provider_factory: Callable,
    provider_kwargs: Optional[dict] = None,
) -> None:
    """Fill ``judge`` on both records of every eligible pair; failures leave None."""
    by_id = {case.id: case for case in cases}
    provider = provider_factory(judge.provider, model=judge.model, **(provider_kwargs or {}))
    try:
        for (target, case_id, repeat), arms in sorted(pairs(records).items()):
            case = by_id.get(case_id)
            baseline, candidate = arms["baseline"], arms["candidate"]
            if case is None or not (judge_eligible(baseline, case) and judge_eligible(candidate, case)):
                continue
            flip = swapped(target, case_id, repeat)
            first, second = ((candidate, baseline) if flip else (baseline, candidate))
            system, user = build_prompt(case, first.extracted, second.extracted)
            try:
                response = await provider.generate(user, system_prompt=system)
                verdict = parse_verdict(getattr(response, "content", None))
            except Exception as exc:
                print(f"judge failed on {case_id}: {type(exc).__name__}", file=sys.stderr, flush=True)
                verdict = None
            if verdict is None:
                continue
            letter = verdict["winner"]
            if letter == "tie":
                winner = "tie"
            else:
                winner = first.arm if letter == "A" else second.arm
            result = {"winner": winner, "reason": verdict["reason"], "judge": str(judge)}
            baseline.judge = dict(result)
            candidate.judge = dict(result)
    finally:
        close = getattr(provider, "close", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass


def count_judge_failures(records: Iterable[RunRecord], cases: Iterable[Case]) -> int:
    """Eligible pairs left without a verdict."""
    by_id = {case.id: case for case in cases}
    failures = 0
    for (_, case_id, _), arms in pairs(records).items():
        case = by_id.get(case_id)
        if case is None:
            continue
        if all(judge_eligible(r, case) for r in arms.values()) and arms["candidate"].judge is None:
            failures += 1
    return failures
