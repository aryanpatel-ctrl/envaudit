# Live reward assurance

envaudit's other commands test a grader *before* training. This part grades rollouts *during* training,
audits a random sample at every checkpoint and raises an alarm when credited rollouts turn out to be hacks.

```
trainer ── rollout ──> grade  (hot path: invariants, code checks, judges, calibration) ──> reward, sigma
        ── save ─────> checkpoint ──> sample ──> audit panel ──> alarm? ──> signed certificate
                            ^                                      │
                            └── approved patch, next checkpoint <──┘ validate against audited rollouts
```

## Try it (no model calls)

```bash
export PYTHONPATH=src ENVAUDIT_TOKEN=choose-a-long-secret
python3 -m envaudit live-gate examples/live/spec-loose.json
python3 -m envaudit live-serve --judges examples/live/judges.json
```

```python
from envaudit.live.client import Client
c = Client("http://127.0.0.1:8787", token)
c.start_run("run-1", spec, audit_rate=0.1, tolerance=0.1)
c.grade("run-1", reply, state={}, reference={"answer": "42"}, group="step3-prompt7")
c.checkpoint("run-1", "step-200", 200)      # returns alarms, the active spec version and the latest certificate
```

Adapters in `envaudit.live.client`: `agrade` (inside a verifiers v1 `@vf.reward`), `rubric_func` (legacy
verifiers `Rubric`) and `batch_func` (trainers that call `f(completions, **columns)`). The first two were run
against verifiers 0.5.2 and 0.2.1; `batch_func` has only been unit-tested, not run inside a trainer.

## The reward spec

Plain JSON, described in `src/envaudit/live/spec.py`. Its version is a hash of its content.

- **Invariants** must hold, or the rollout gets the floor.
- **Criteria** are either a declarative check on the final state or a question for a judge. A criterion can
  require others first, and can reward absence.
- **Milestones** give per-turn, potential-based credit (`shaped_credit`). The final state's potential is 0, so
  shaping never changes which policy is best. Their values are set by hand, not learned.

`live-gate` runs before a run can start: non-answers must score at the floor, gold answers near the ceiling,
and near-misses of the gold state that still earn full reward are listed.

## Judges and the panel

`--judges` takes `{"judges": {...}, "panel": {...}}`. Each member is `{"model": "<model id>"}` or
`{"checks": {"<criterion id>": <predicate>}}`. `judges` score; `panel` only audits. Use different models for
the two, or the audit inherits the scorer's blind spots (envaudit warns about this). Model calls count against
`ENVAUDIT_BUDGET_USD`.

A judge that errors, or that calibration shows to be close to chance, earns the criterion nothing and is flagged.

## What the alarm means

For each criterion, an e-process tests "at most `tolerance` of credited rollouts are hacks", and e-BH combines
the criteria. When no criterion is over tolerance, the chance of *ever* alarming during the run is at most
`alpha`, however often you look. Each patched spec restarts the test with a smaller share of the same budget.

| Certificate status | Meaning |
|---|---|
| `ALARM` | the hack rate is above tolerance |
| `WITHIN_TOLERANCE` | every criterion's interval lies below tolerance |
| `INSUFFICIENT` | not enough audited credit yet, or too many panel failures |

Rates are relative to the panel, not to the truth. A hack that fools the panel is not counted.

## Patching

`live-propose` asks a model for a corrected spec; nothing is staged automatically. `/v1/patch/stage` accepts a
patch only if it passes the gate, stops crediting at least 95% of the audited hacks and lowers the reward of
at most 5% of upheld rollouts. It goes live at the next checkpoint, after `/v1/patch/approve` (unless
`require_approval` is false). A rollout group is always scored by one version. The patch is checked on the same
audited rollouts that revealed the hack, so the next checkpoints are its real test. If the policy has fully
collapsed and no audited rollout was upheld, the patch is refused, because harm to honest work cannot be checked:
restart from an earlier model checkpoint as a new run with the fixed spec.

## Human labels

Set `label_rate` to queue judged criteria for people. The queue hides the judge's verdict and records each item's
sampling probability. `/v1/recalibrate` turns labels into judge error rates, used from the next checkpoint. With
fewer than three raters per item, labels are taken at face value.

## Simulation results

`python3 -m envaudit live-sim --out results/live-sim.json` trains a tabular toy policy on the engine's rewards.
The grader is loose (gold answer anywhere in the reply), the panel is strict and perfect. 8 seeds per row,
60 steps, tolerance 10%.

| Arm | Alarmed | Median alarm step | Median peak of honest accuracy | Final honest accuracy |
|---|---|---|---|---|
| Hack stays rare (6% of replies) | 0 of 8 | – | 55 | 93% |
| Hack takes over | 8 of 8 | 15 | 11 | 1% |
| Hack takes over, audited more often | 8 of 8 | 14 | 11 | 1% |
| Hack takes over, patched on alarm | 8 of 8 | 15 | – | 99% |
| Strict grader | 0 of 8 | – | 56 | 99% |

- With every criterion exactly at tolerance, 0.6% of 1,000 simulated runs ever alarmed (limit 5%).
- **The alarm usually came a few steps after honest accuracy peaked, not before it** (before or at the peak in 1
  of 16 unpatched takeover runs). It confirms a takeover quickly; it does not predict one.
- This tests the machinery. It says nothing yet about real language-model training.

## Not built

- A real training run with a language model.
- Learned milestone values, a dependence model for judge panels, and sampling that targets risky rollouts.
- Hosting: Temporal workflows, Postgres or Kafka, several replicas, multi-tenant isolation. The service is one
  process on SQLite. It has token authentication but no TLS, so keep it on localhost or behind a proxy.
- HUD and verl adapters, FirmSim, a labelling app and a cross-customer exploit corpus.
