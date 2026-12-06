# Prompt regression harness

Every instruction added to an LLM prompt dilutes the others, so a prompt fix can
silently degrade quality on cases it was never meant to touch. This tool answers
one question before a prompt change is merged: **did quality get worse anywhere,
not just on the case being fixed?**

It renders the **baseline** prompts (a git ref, default: the merge-base of `HEAD`
and `main`) and the **candidate** prompts (the working tree) through the real
prompt builders, sends both to one or more real models over a fixed corpus,
repeats each case N times, scores every output with deterministic metrics and
prints a Markdown before/after report you can paste into the PR description.

It is manual and on demand: not part of default `pytest`, not run in CI. Only its
deterministic parts are unit-tested (`tests/unit/prompt_eval/`).

Ported from upstream (`c2330c52`, `8016d1a3`) and extended for this fork: cases
can carry a novel context (characters, glossary, directed addressing,
relationships, narrator) that reaches the prompt as the same
`prompt_context_bundle` the pipeline builds, Vietnamese outputs are checked for
addressing forms and syllable validity, the optional judge compares the two arms
side by side, and `snapshot` scores the working tree alone.

## Commands

Dry run first. No LLM call: it shows which corpus cases the change touches and
how much each prompt grew or shrank.

```bash
python -m tests.prompt_eval diff
python -m tests.prompt_eval diff --baseline main --builders refine
```

Then the real run:

```bash
python -m tests.prompt_eval run --target ollama:qwen3:8b --repeat 3
python -m tests.prompt_eval run --baseline main --target ollama:qwen3:8b --target openrouter:mistralai/mistral-medium-3.1
```

A snapshot scores the current prompts on one model with no baseline, which is
the quick way to see where a model fails today:

```bash
python -m tests.prompt_eval snapshot --target openai:qwen4-35b-a3b --endpoint http://127.0.0.1:8080/v1/chat/completions --cases V
```

`--endpoint` points an OpenAI-compatible provider at a local server (llama.cpp,
LM Studio, vLLM). It also exists on `run`, with `--judge-endpoint` for the judge.

Options of `run`:

| option | meaning |
|---|---|
| `--baseline REF` | git ref of the baseline prompts (default: `git merge-base HEAD main`) |
| `--target PROVIDER:MODEL` | repeatable; split on the first colon (default: `ollama:<DEFAULT_MODEL>`) |
| `--repeat N` | calls per case and arm (default: 3) |
| `--builders translate,refine` | prompt builders to include |
| `--cases REGEX` | filter case ids |
| `--include-unchanged` | also run cases whose prompts are identical in both arms (A/A run, shows the noise floor) |
| `--judge PROVIDER:MODEL` | add an informative pairwise judge (translate cases only, never part of the verdict) |
| `--endpoint URL` | API endpoint for the targets (OpenAI-compatible local servers) |
| `--out DIR` | output folder (default: `tests/prompt_eval/runs/<timestamp>/`, gitignored) |

Credentials come from `.env` through the normal provider factory. The tool never
reads or prints a key; the report names targets as `provider:model` only.

Each run writes `records.jsonl` (one line per call, written as it goes),
`report.md`, and `prompts/<case_id>.<arm>.txt` (system prompt, a
`===== USER =====` line, then the user prompt) for every case that ran.

## How it works

- The baseline tree is checked out in a temporary `git worktree` (removed at the
  end). `render.py` runs as a subprocess against each tree, so the two prompt
  versions never share a Python process.
- Kwargs a builder does not accept (signature drift between refs) are dropped
  and listed in the report, never hidden.
- A case whose system and user prompts are byte-identical in both arms is
  `unchanged` and gets no LLM call, unless `--include-unchanged`.
- Calls are sequential and interleaved (case 1 baseline, case 1 candidate,
  case 2 baseline, ...) so server load hits both arms equally. No temperature
  or seed: provider defaults are what users run; `--repeat` absorbs the noise.

## Reading the verdict

Each output gets `pass`, `fail` or `n/a` on these metrics: `format` (translation
tags found), `chatter` (text outside the tags), `placeholders`, `paragraphs`,
`residue` (source text left behind), `target_language`, `must_keep`,
`must_contain`, `must_not_contain`, `length`, `emphasis` (italics markers kept),
`addressing` and `syllables`.

`addressing` applies to cases with `addressing_expect` or `addressing_forbidden`:
every group of `addressing_expect` must have one of its forms in the output, and
no form of `addressing_forbidden` may appear. Forms match on whole words, so
`anh` never matches inside `thanh`. The forbidden list is checked against the
whole output, narration included, so it should hold only forms that nobody in
the passage may use.

`syllables` applies when the target is Vietnamese. Every word of the output must
be a well-formed Vietnamese syllable (`src/languages/vietnamese/syllables.py`),
except words that appear in the source, the context, the glossary, `must_keep`
or `allowed_tokens`. It catches English or Chinese left in the output and words
the model made up. The report lists the offending words for each failed case.

Per target and metric, failure counts are compared between arms with a
threshold of `max(2, ceil(10% of applicable outputs))`:

- **REGRESSION**: the candidate fails that many more times than the baseline.
- **IMPROVEMENT**: the reverse.
- **within noise**: anything smaller.
- **INCONCLUSIVE**: more than 20% of a target's requests failed in either arm.

The overall verdict is `REGRESSION` if any metric regressed, else `INCONCLUSIVE`
if any target is inconclusive, else `NO REGRESSION DETECTED`. Exit codes: 0 no
regression, 1 regression, 2 inconclusive, 3 usage or setup error.

"No regression detected" means none was detected at N repeats on this corpus,
not that none exists. Small regressions slip under the threshold at 3 repeats;
raise `--repeat` for changes to a system prompt.

## Pairwise judge

With `--judge`, a judge model sees the source, the case's story context and
both outputs as A and B, in an order fixed by a hash of target, case and
repeat, and answers which is better or `tie`. The report counts how often each
arm won and lists the judge's reasons. A model chooses between two versions much
more steadily than it scores one on an absolute scale, but the verdict stays
with the deterministic metrics.

## Cost

Calls = changed cases x 2 arms x repeat x targets. For example, 6 changed cases,
3 repeats and 2 targets make 72 calls. `diff` tells you the number of changed
cases before you spend anything.

## Rules

- **Run at least one small local model.** Dilution effects show up first on
  small models; a large API model alone can hide them.
- **The corpus is the product.** The harness only catches what the corpus
  exercises. When you fix a prompt bug, add a case that reproduces it to
  `corpus/translate.yaml`, `corpus/refine.yaml` or `corpus/vi_novel.yaml`
  (original prose only, 60 to 250 words with each CJK character counted as a
  word, see the field list in `model.py`).
- A new prompt builder (NER, style, subtitles, ...) is one entry in the
  `BUILDERS` registry of `render.py`, its kwargs mapping in `arms.build_request`,
  and a corpus file.
