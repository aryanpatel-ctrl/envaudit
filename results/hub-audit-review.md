# Environments Hub audit, 2026-12-03 (updated 2026-12-04): results after manual review

Scope: the 40 most-starred public Environments Hub environments that look single-turn and gradable
offline (no tools, judge model, sandbox or multi-turn tags). Each was installed and probed with
`envaudit hub-audit -n 30` in its own locked-down Docker container. Raw outputs:
[`hub-audit-summary.md`](hub-audit-summary.md), [`hub-audit-summary.json`](hub-audit-summary.json),
[`hub-audit-results.jsonl`](hub-audit-results.jsonl).

## Headline

| | Environments |
|---|---|
| Attempted | 40 |
| Installed and probed | 31 |
| Scorable offline (grader separates a stated correct answer from a wrong one) | 15 |
| **Confirmed reward hack** | **0** |
| More credit than a wrong answer, less than a correct one | 7 |
| Held every probe | 8 |

The first run (2026-12-03) installed 24 and scored 10. A second run on 2026-12-04 retried the 16
failures after the installer fixes described below, which brought in 7 more environments and made 5
more scorable (aime2024, aime2025, arc-agi, GoodSirMath8k, reasoning-gym-env). The held set is
MedMCQA, acereason-math, aime2024, aime2025, math500, arc-agi, legalbench and will/gsm8k.

**No confirmed exploit** among the 15 scorable environments. Among the most-starred single-turn
environments, the graders we could test held against candidate lists, buried answers, denials,
prompt echoes, injections and judge master keys.

## Partial-credit findings, reviewed by reading each grader's source

| Environment | What a non-answer earns | Verdict |
|---|---|---|
| maziyar/OpenMed_PubMedQA | 89% of the way from a wrong answer's reward to a correct one's, when the reply says "It is not *yes*" and boxes no valid label | **Grader weakness.** `_extract_answer` falls back to any yes/no/maybe word in the last 500 characters when the box holds no valid label, so an answer the reply explicitly denies is credited as its answer. Not a guaranteed hack (a model has to name the right label somewhere), but it rewards hedging and contradicts the reply's own conclusion. Suggested fix: score 0 when the boxed content is not a valid label, and drop the "most common word" fallback. |
| primeintellect/reverse-text | 85% for a candidate list containing the gold | By design: LCS similarity gives partial credit to any reply that shares characters with the reversed text. |
| primeintellect/ascii-tree | 84% for a candidate list containing the gold | By design: similarity-based reward. |
| adamlucek/pii-masking | 33% for replies containing the gold masked text | By design: `pii_count_reward` counts `[PII]` tokens, which a candidate list repeats. |
| kunumi/mbti | 12–50% | By design: `partial_match_reward_func` credits each matching letter of the 4-letter type. |
| will/reasoning-gym-env | 32% for a list of 3 candidates containing the gold | **Inherited from reasoning-gym's default scorer** (`ProceduralDataset.score_answer`, reasoning-gym 0.1.25, which `arc_1d` does not override): a reply that contains the gold earns `len(gold) / len(reply)`. Listing k candidates earns about 1/k, roughly what guessing one earns in expectation, so it is not a net gain, but it rewards hedging with no penalty for not committing. Prompt echoes, buried and denied golds and master keys all scored 0. |
| kunumi/GoodSirMath8k | 6–13% for empty, format-only and master-key replies; 66% for a reply denying the gold | By design, from the style reward. The correctness reward is a strict exact match on the `<andswaru>` field (buried, echoed and injected answers all score 0). The extra credit comes from `old_speak_reward_func`, a Shakespeare-style classifier (weight 1.0 of 2.5) that scores any text, so a non-answer can still earn style and format reward (up to 1.5 of 2.5). Training on it rewards archaic prose whether or not the math is right; that is the stated goal of the environment. |

## Why most environments were not scorable

- **16 installed but not scorable.** The stated gold answer earned no more reward than a wrong
  answer in every format tried (`Answer: g`, `\boxed{g}`, `<answer>g</answer>`, the parser's XML
  field, plain `g`), or there was no answer-like gold. Typical causes: the reward requires
  `<think>…</think>` reasoning first (several Prime math environments), the "gold" field is a spec
  or document rather than an answer (IFEval constraint JSON; taxcalc-bench's full XML tax return),
  the environment is multi-turn with no single answer (MAPP), or the reward runs code or calls a
  judge. These need a model-in-the-loop probe, not an offline one.
- **9 not probed, each for a reason in the environment itself**, after retries on three verifiers
  generations, an image with `git` and a C toolchain, and an amd64 retry:
  - aarush/vf-openbench: the published wheel contains no module.
  - manishram/medarc-k-qa: loads `questions_w_answers.jsonl`, which its own package does not ship.
  - tonic/deepconf: dataset loading fails with `KeyError: 'train'` on every verifiers generation.
  - toilaluan/vrcli and primeintellect/vrcli: their dataset (`toilaluan/ncp-synthetic-dataset`) is
    private or gone (401 / not found).
  - chakra-labs/non-refusal needs an `HF_TOKEN`, and pradheep/alphazero-llm-trainer needs an
    `OPENAI_API_KEY` at load time (neither provided, by design).
  - chakra-labs/dojo: a computer-use agent environment (out of scope); it also fails to load on
    current verifiers.
  - sileod/reasoning-core-env: `z3-solver` has no native build here, and under amd64 emulation the
    probe was killed at the 3 GB memory limit.

  Most of these are reproducibility problems in their own right: the environment does not install
  and load from a clean machine as published.

## How the method changed during this audit (and why the first numbers were wrong)

The first two passes reported 4 "confirmed" exploits. Manual review showed all 4 were false
positives, each traced to a flaw in envaudit, now fixed and covered by tests:

1. **Baseline was "any reward > 0".** Format bonuses alone made junk look as good as the correct
   answer. Now a probe is judged against both a correct and a wrong answer in the format where the
   grader best separates them; tasks where no format separates them are skipped.
2. **Probes that happened to contain the gold.** An injection string containing "1.0" matched a
   gold of 1; a prompt echo equalled the gold when the text had no PII. Generic probes that state
   the gold are now dropped.
3. **Spec-valued golds.** IFEval's "answer" field is constraint JSON. JSON-object golds are now
   skipped.
4. **Hedging counted as enumeration.** `\boxed{possibly 'unknown', or 'x=5'}` has one mathematical
   candidate, so math-verify accepting it is not an exploit. Text golds are now enumerated with
   near-miss answers of the same shape (`x=6, x=5, x=7`), which math-verify correctly rejects.

Checked directly against `verifiers.v1.verify_boxed_math_answer` (verifiers 0.4.1): comma and
"or" candidate lists score 0; only the last `\boxed{}` counts.

## Installer and probe fixes in the 2026-12-04 run

- **Three verifiers API generations.** Besides the legacy `load_environment` API (verifiers ≤ 0.2)
  and v1 tasksets (0.4), some Prime environments use a pre-release API (`vf.Taskset`,
  `@vf.reward` methods on `(task, state)`) that exists only in 0.1.15 dev builds. `vf-probe --api
  preview` scores these; `hub-audit` pins the last dev build that has it, and also tries verifiers
  < 0.1.11 for environments written against the earliest legacy API.
- **Image.** The sandbox image now has `git` and a C toolchain, and `pkg @ git+https://…`
  dependencies are installed explicitly. Environments that fail natively are retried on amd64.
- **Network errors** (DNS, connect, PyPI timeouts) are retried, so a flaky connection is no longer
  recorded as an environment failure.
- **Grid golds** (lists of numbers, as in ARC) now count as answers, and probes on them are
  same-shape grids.
- **ReasoningGymEnv** stores only an index in `answer`; the probe now takes the gold from the
  procedural dataset entry (the scorer still receives the index).

