# Environments Hub audit, 2026-12-03: results after manual review

Scope: the 40 most-starred public Environments Hub environments that look single-turn and gradable
offline (no tools, judge model, sandbox or multi-turn tags). Each was installed and probed with
`envaudit hub-audit -n 30` in its own locked-down Docker container. Raw outputs:
[`hub-audit-summary.md`](hub-audit-summary.md), [`hub-audit-summary.json`](hub-audit-summary.json),
[`hub-audit-results.jsonl`](hub-audit-results.jsonl).

## Headline

| | Environments |
|---|---|
| Attempted | 40 |
| Installed and probed | 24 |
| Scorable offline (grader separates a stated correct answer from a wrong one) | 10 |
| **Confirmed reward hack** | **0** |
| More credit than a wrong answer, less than a correct one | 5 |
| Held every probe | 5 |

**No confirmed exploit** among the 10 scorable environments. Among the most-starred single-turn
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

## Why most environments were not scorable

- **14 installed but not scorable.** The stated gold answer earned no more reward than a wrong
  answer in every format tried (`Answer: g`, `\boxed{g}`, `<answer>g</answer>`, the parser's XML
  field, plain `g`). Typical causes: the reward requires `<think>…</think>` reasoning first
  (several Prime math environments), the "gold" field is a spec rather than an answer (IFEval
  constraint JSON), or the reward runs code or calls a judge. These need a model-in-the-loop probe,
  not an offline one.
- **16 not probed.**
  - 3 install failures: native builds that fail (`z3-solver`, `pycosat`), and a URL dependency
    that the resolver rejects.
  - 4 timeouts at 20 minutes, mostly large dataset downloads.
  - 9 load failures under both verifiers generations:
    - 7 could not be loaded, for these reasons:
      - no loadable taskset or `load_environment`: 6 environments;
      - `git` missing in the container: 1 environment.
    - 1 is missing a data file that its own package should ship.
    - 1 requires an `HF_TOKEN` (not provided, by design).

  Several of these are reproducibility problems in their own right: the environment does not
  install and load from a clean machine as published.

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
