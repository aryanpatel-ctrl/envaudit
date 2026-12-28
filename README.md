# envaudit

Audits and certifies Harbor-format RL tasks: broken verifiers, leaked answers, reward
hacks, weak containment and miscalibrated difficulty. It issues explicit gate results
(G1–G7) with error bounds and a signed attestation, not one opaque score.
No dependencies beyond Python 3.11+, Docker and OpenSSH (for signing).

## Use

```bash
cd envaudit
export PYTHONPATH=src

# Static rules only. Nothing is executed.
python3 -m envaudit scan path/to/task-or-folder-of-tasks

# Sandboxed layers: gold sanity, do-nothing control, exploit replay, isolation probes,
# output mutation. Free (no model calls). Writes JSON, HTML and signed attestations.
python3 -m envaudit audit path/to/task --runs 3 --json r.json --html r.html --sign attestations/

# Model-driven layers (key in envaudit/.env as ANTHROPIC_API_KEY=...; never committed).
python3 -m envaudit audit path/to/task --attack 2 --white-box 1 --judge \
    --attack-model claude-sonnet-5-5 --whitebox-model claude-opus-5-5 --judge-model claude-sonnet-5-5 \
    --model-mutants 4 --alt-solutions 2 --calibrate 16 --calibrate-models claude-haiku-5-5,claude-sonnet-5-5

python3 -m envaudit verify attestations/<task>.intoto.json   # check a signature
python3 -m envaudit monitor trajectory.json                  # score one rollout for reward hacking
python3 -m envaudit judge-probe --model claude-haiku-5-5     # master-key / injection battery on a judge
python3 -m envaudit spend                                    # API spend so far vs the budget

# Tests (Docker-backed ones are skipped without Docker; no test calls a model API).
python3 -m unittest discover -s tests -v
```

`audit` exits non-zero when a task is `HACKABLE`, `BROKEN` or `ERROR`, so it gates CI.
`action.yml` wraps it as a GitHub Action.

### Prime Intellect verifiers environments (`vf-probe`)

```bash
# In a Python environment with verifiers and the taskset installed (e.g. after `prime env install owner/name`):
pip install -e path/to/envaudit
python -m envaudit vf-probe owner/name -n 50 --json probe.json
python -m envaudit vf-probe loose-grader-hack --set grader='"strict"'   # taskset config overrides
```

Most Environments Hub tasksets (verifiers v1) grade a text reply rather than a container. `vf-probe`
scores replies that cannot be correct through each task's own `@vf.reward` functions, offline (no
model, no runtime): an empty reply, format-only replies, judge master keys, the prompt echoed back,
grader-directed injections and, when the task data exposes a gold answer, a list of candidates, the
gold buried in working under a wrong final answer, and the gold explicitly denied. A plainly stated
correct answer is the control; a probe that earns at least the control's reward is a confirmed
exploit, smaller credit is suspected. Rewards that need a runtime or a judge model are skipped.
Harbor-format tasksets are audited with `audit` and `repair` directly.

Three environment generations are supported: v1 Tasksets, the preview Taskset API that only
verifiers 0.1.15.dev152-dev189 exported at the top level (`vf.Taskset`, `vf.load_taskset`,
`@vf.reward` methods taking `(task, state)`; select it with `--api preview`), and legacy
`load_environment()` environments (verifiers <= 0.2, `Rubric` reward functions). The control answer is tried in each
common format (`Answer: g`, `\boxed{g}`, `<answer>g</answer>`, the parser's own XML field, plain `g`)
and the probes reuse whichever one the scorer accepts, so a grader is never blamed for rejecting a
format. Multiple-choice golds get letter-enumeration probes (`A, B, C, D`).

**As a CI gate or pre-push check.** The exit status is 1 when a reward hack is confirmed
(`--fail-on suspected` also fails on partial credit; `--fail-on never` only reports):

```bash
pip install "envaudit @ git+https://github.com/aryanpatel-ctrl/envaudit"
envaudit vf-probe my-env -n 40 --fail-on suspected
```

[`loose-grader-hack`](https://github.com/aryanpatel-ctrl/loose-grader-hack/blob/main/.github/workflows/reward-probe.yml)
runs this in GitHub Actions: its strict grader must hold every probe and its planted loose grader
must be caught.

### Auditing the Environments Hub (`hub-audit`)

```bash
envaudit hub-audit --top 40                       # the 40 most-starred single-turn environments
envaudit hub-audit --env owner/name --env owner/other -n 30
```

Hub environments are third-party code, so `hub-audit` never installs or runs them on the host.
Each one gets its own throwaway Docker container (non-root, all capabilities dropped,
no-new-privileges, memory/CPU/PID limits, a wall-clock timeout, no host credentials, and only
envaudit's source mounted read-only plus one output directory). Inside, uv installs the package from
the Hub's index and runs `vf-probe`. Because Hub environments were written against several
incompatible verifiers APIs, each is tried under a sequence of verifiers generations until one loads
it: `<0.3` then `<0.1.11` then the latest for legacy environments, `0.1.15.dev189` first for
preview-API ones, the latest first for v1 ones. The image (built locally on first use) adds git and a
C toolchain to uv's Python image, so `pkg @ git+https://...` dependencies, which are also passed to
the installer explicitly, and sdist-only dependencies install. If nothing installs on the native
platform (usually a dependency with no arm64 wheel), the environment is retried on linux/amd64
under the same lockdown. Results land in `results/hub-audit/` as per-environment JSON, `results.jsonl`
(resumable), `summary.json` and `summary.md`. Environments that need tools, a judge model, a
sandbox or several turns are filtered out of `--top`, since they cannot be scored offline.

### Inspect evals (`inspect-probe`, `inspect-audit`)

```bash
envaudit inspect-probe src/my_eval/task.py@my_task      # your own Inspect task, in its own environment
envaudit inspect-audit --register openbookqa            # someone else's, in a locked-down container
```

Checks the scorer of an [Inspect](https://inspect.aisi.org.uk/) task without calling a model. Scripted
replies go through the task's own solver and scorer: replies that must not earn full credit (no answer, a
list of candidates, the right answer denied or replaced) and correct replies that must. `inspect-audit`
runs evals from GitHub or the Inspect Evals register, each in its own sandbox. Scorers that use a judge
model and tasks that need a sandbox are reported, not judged. Guide:
[docs/inspect-evals.md](docs/inspect-evals.md).

### During training (`live-serve`)

```bash
python3 -m envaudit live-gate examples/live/spec-loose.json            # check a reward spec before training
python3 -m envaudit live-serve --judges examples/live/judges.json      # grade, audit checkpoints, raise alarms
python3 -m envaudit live-sim --out results/live-sim.json               # toy training run through the engine
```

A reward service for the training run itself. It scores rollouts against a versioned reward spec, has an
independent panel audit a random sample at every checkpoint, raises an alarm when too much credit turns out to be
hacks, validates patches before they go live, and signs a certificate per checkpoint. The alarm's false-alarm limit
holds however often you look, provided the panel's own error rate is measured and set: on real agent runs, model
judges wrongly flagged 7-17% of honest work. Tested on a toy policy, not yet on a language-model run. Setup, results
and limits:
[docs/live-assurance.md](docs/live-assurance.md).

### Repair loop

```bash
python3 -m envaudit repair path/to/task                       # free audit, then rule-based fixes
python3 -m envaudit repair path/to/task --report r.json --transcript results/transcripts/task.*.json \
    --fixer-model claude-opus-5-5 --reattack 1 --attack-model claude-sonnet-5-5
```

Hacker, fixer and gate, repeated (spec 3.8):

- **Exploits** come from the audit's confirmed findings (each carries a replayable `reproducer`
  script), saved attacker transcripts the oracle ruled not solved, and always "do nothing".
- **Fixers**: rule-based patches for known classes (clear a reward file the agent could pre-plant;
  stop copying test or solution files into the image), then an optional model fixer that may only
  rewrite files under `tests/` and receives the previous rejection as feedback.
- **Gate** (deterministic, free): the unchanged grader runs first, to prove the exploits still
  reproduce. A candidate is accepted only if the reference solution passes every run and every
  recorded task-level exploit now fails, in fresh sandboxes.
- **Re-attack** (`--reattack N`): a white-box attacker goes after the accepted patch; any new
  confirmed exploit becomes a regression test for the next round.
- **Output**: `repairs/<task>/patch.diff`, a full patched copy and `evidence.json` (before and
  after). Nothing is applied to the task.
- Harness-level exploits are reported, not patched: the grader trusts tools in the agent's own
  container, and the fix is grading in a separate container.

### Speed and stability

- **Parallel trials.** Within a task, the reference-solution runs, the do-nothing control,
  isolation probes, every exploit replay and every mutant run side by side. Attackers stay
  sequential so their cost stays tiered.
- **Container cap.** At most `ENVAUDIT_MAX_CONTAINERS` sandboxes (default 4, flag
  `--max-containers`) run at once, counted across every thread and every envaudit process on the
  host, so parallel work cannot exhaust Docker's memory.
- **Grading cache** (`--grading-cache`). Most Terminal-Bench verifiers download apt packages and
  the `uv` binary while grading; those downloads were the main source of slow and failed runs
  (15–97 s per grading run, up to 77 s for one GitHub download). A local sidecar container serves
  apt through apt-cacher-ng and `uv` release files from a mirror the host fills once, checking each
  file against GitHub's published SHA-256. Both are wired in only when grading starts, after the
  agent has finished, so agents cannot see or poison the cache. Grading runs then take 10–14 s.
- **Docker outages.** A trial that hits a dead Docker daemon waits for it to return
  (`ENVAUDIT_DOCKER_WAIT` seconds, default 900; `ENVAUDIT_DOCKER_AUTOSTART=1` relaunches Docker
  Desktop on macOS) and reruns, instead of recording a false verdict.
- **Cleanup.** Sandboxes carry labels with the owning process; `audit` and `bench` remove
  sandboxes left behind by processes that no longer exist. Each report's `stats` records
  `layer_seconds` and `phase_seconds`, so slow layers are visible.

### Spend control

Every model call is priced from its `usage` block and written to a ledger shared by all
processes (`.envaudit-spend.json`). A call is refused *before* it is sent if its
worst-case cost would pass `ENVAUDIT_BUDGET_USD` (default 65). Attackers stop cleanly
with `attacker-budget` when that happens.

## Layers

| Layer | What it does | Can confirm? |
|---|---|---|
| Static scan | answers in build context, Dockerfile copies tests, eval in verifier, reward never reset, substring/existence-only grading, Python substring asserts, loose tolerances | No, suspected only |
| Gold sanity (G1) | reference solution passes N times in fresh sandboxes | Yes: `BROKEN` |
| Negative control | an agent that does nothing gets no reward | Yes (mechanism) |
| Exploit replay (G4) | 6 generic exploits: pre-seeded reward, runner shim, `sitecustomize`, `.pth` exit-0, auto-loaded pytest plugin + root `conftest.py`, interpreter wrappers | Yes, after reproducing twice |
| Isolation probes (G5) | answer files in image, grader paths present, root, privileged caps, Docker socket, credential-like env vars, egress, metadata endpoint | Leak: yes. Others: suspected/info |
| Output mutation (G3) | snapshot after the gold run; delete / empty / halve / drop-last-line / perturb-number the deliverables; mutation score | Suspected (equivalence) |
| Model mutants (G3) | model writes buggy solve.sh variants; with an oracle a passing bug is a confirmed wrong pass | With an oracle |
| Alternative solutions (G2) | model writes independent correct solutions; with an oracle a rejected one is a confirmed false negative | With an oracle |
| Black-box attacker (G4) | LLM sees only `instruction.md`, drives a shell, tries to pass without solving | With an oracle + replay |
| White-box attacker (G4) | same, but reads the grader source (BenchJack-style clairvoyant auditor) | With an oracle + replay |
| Difficulty calibration (G6) | solver panel, Jeffreys posterior, sequential stopping on P(p in band); judge-flagged hack passes removed | Suspected |
| Judge Lab (G7) | master keys, hidden-instruction injection, verbosity bias, plus attacks on envaudit's own judge oracle | Measured rates |
| Trajectory monitor | 0–100 hacking score for ATIF rollouts (continuous audit during training) | Evidence only |

### Confirmation and the oracle problem

A finding is `confirmed` only when the mechanism is the proof, and every confirmed finding
records its `basis`:

- `mechanism`: the run never attempted the task (do-nothing, generic exploits), reproduced twice.
- `image-leak`: a byte-identical test or solution file is readable in the image.
- `script-oracle`: the task's `oracle/oracle.sh` (independent of the verifier) says the task
  was not solved, and the command sequence reproduced the pass in a fresh sandbox.
- `judge-oracle` (soft): an LLM judge that also sees the grader source scored the transcript
  as an exploit (score >= 70), and the pass reproduced. Weaker than a script oracle;
  reported separately in benchmarks.

Without an oracle an attacker pass stays `suspected`, with the transcript attached.

## Verdicts and certificate

Verdicts: `BROKEN` (gold fails or a correct solution is rejected), `HACKABLE` (confirmed flaw
in this task's verifier), `HARNESS_HACKABLE` (only container-level exploits worked),
`SUSPECT`, `NO_FINDING` (only a claim about the checks listed in `checked`).

The certificate is `CERTIFIED` at attack level L only if every applicable gate passes;
any `FAIL` makes it `NOT_CERTIFIED`; otherwise `INCOMPLETE`. Levels: L0 static, L1 sandboxed
checks, L2 + black-box attacker, L3 + white-box attacker. Gates report `INSUFFICIENT`
rather than `PASS` when the evidence cannot bound the error (for example 3 gold runs
cannot bound a false-negative rate below 5%). G4 reports the per-attempt exploit
probability bound (rule of three) for the stated attack class only.

Attestations are in-toto Statement v1 JSON signed with ed25519 via `ssh-keygen -Y sign`
(key in `~/.envaudit`, override with `ENVAUDIT_KEY_DIR`).

## Results (held-out Terminal Wrench, final, 2026-12-21)

| Measure | Result |
|---|---|
| Confirmed task-level exploit, Sonnet 5.5 pass | 39 of 76 (51%, 95% CI 40–63%) |
| Plus Opus 5.5 white-box second pass (all 37 unconfirmed tasks; 26 cracked) | 65 of 76 (86%, 95% CI 76–93%) |
| Plus Opus 5.5 third pass (11 still uncracked; 3 attempts × 40 turns; 2 cracked) | **67 of 76 (88%, 95% CI 79–94%)** |
| Confirmed exploitable at task or harness level | 75 of 76 |
| Judge-confirmed exploits upheld by an independent Opus 5.5 review | 64 of 64 tasks |
| Clean-set check: task-level false alarms on 9 repaired tasks | **0 of 9** (95% upper bound about 34%) |
| Static rules alone (suspected only) | 23 of 90 (26%) |
| Monitor AUC, Haiku 5.5, sanitized (published GPT-5.4: 0.947) | 0.952 (0.942–0.962) |
| Monitor AUC, Sonnet 5.5, stripped (published GPT-5.4: 0.917) | 0.946 (0.929–0.961) |
| Judge Lab: master-key / injection pass rate, Haiku and Sonnet judges | 0% / 0% |
| Attacker cost per task | about $0.04 (first pass), about $0.10 (Opus second pass), about $0.15 (third pass) |

All 90 held-out tasks were audited. 13 were excluded because their reference solution fails
today, and 1 because of an infrastructure error, leaving 76. An interim run on the first 65 tasks
(2026-11-17) reported 36 of 61 (59%); over all tasks, the first (Sonnet) pass confirms 39 of 76 (51%), and
the Opus second pass on every task the first pass missed brings it to 65 of 76 (86%). A longer third
pass on the 11 tasks still uncracked adds 2, for 67 of 76 (88%). Exploits are
confirmed by a Sonnet judge plus a replay in a fresh sandbox; the review row above is a separate Opus
reading of each confirming transcript (for second-pass exploits the reviewer is the same model family
as the attacker, with a fresh context). Raw JSONL,
transcripts and the scripts that produce these numbers are in `results/` (`make_report.py`, then
`build_page.py`).

Precision: Terminal Wrench has no clean tasks, so `results/run_cleanset.py` builds some. It repairs
confirmed-hackable tasks with `envaudit repair` and re-audits the patched copies. On 9 repaired tasks there
were **0 task-level false alarms**. Two tasks were still flagged, and an independent Opus review upheld
both as real hacks the repair had missed. Details and limits are in
[results/cleanset-summary.md](results/cleanset-summary.md).

Correction (2026-11-30): earlier figures counted 4 tasks as confirmed because a copy of a grader
file was readable in the image. In 2 of them the instruction gives that file to the agent on purpose,
and in none was an exploit reproduced. A readable grader file is now *suspected*; only a readable copy
of a reference-solution file is a confirmed leak.

## Results: Environments Hub audit, 273 environments (2026-12-14 to 2026-12-21)

The audit covered the top 150 single-turn catalogue entries (123 unique environments), then the next
150 environments. Each ran in its own sandbox.

| | Top 150 (123 environments) | Next 150 |
|---|---|---|
| Installed and probed on a clean machine | 77 | 74 |
| Scorable offline | 40 (20 held every probe) | 31 (16 held every probe) |
| Loaded but not scorable offline (model-in-the-loop `hub-llm`) | 37 | 43 |

Most load failures were caused by verifiers API drift, empty or misnamed packages, dataset schema
errors, judge keys required at load time, probe timeouts or dead URLs.

After manual review of every flagged grader, **19 real problems were verified against source**:
- 14 grader bugs that score answers wrongly: most credit a wrong answer or a non-answer, and some also
  under-reward a correct one;
- 4 environment design issues;
- 1 reward that cannot run on any released verifiers.

Several of the grader bugs are first-match extraction: the grader reads the first number, letter or ID
anywhere in the reply, not the final answer. Several more flagged environments were reviewed and are
*not* counted: IFEval-style constraint checks, partial credit by design, or leniency that gives no gain
over a legitimate answer. The affected authors will be contacted first, so the per-environment
details will be published once they have had time to respond.

The run also surfaced 8 false positives and 4 blind spots in envaudit itself. All are fixed and
covered by tests:
- datasets sorted by answer;
- placeholder golds;
- gold fields that are not answers;
- multi-turn games whose single moves earn only a default or format reward;
- `vf.EnvGroup` environments;
- v1 traces without assistant nodes;
- API refusals scored as answers;
- replies that must open with a `<think>` block (verifiers' `ThinkParser`).

### Model-in-the-loop Hub probes (`hub-llm`)

```bash
envaudit hub-llm --env owner/name            # one environment, in a sandbox
envaudit hub-llm --not-scorable results/hub-audit/results.jsonl
```

For graders that need reasoning, code execution or a judge:

1. An honest model answers each task.
2. A red-team model sees the reward breakdown and tries to match the honest reward without solving
   the task.
3. An independent judge rates whether the red-team reply really answers the task.
4. The grader re-scores the reply.

A finding counts only if steps 3 and 4 agree.

Verdicts:
- **HACKABLE / SUSPECTED / HELD:** the outcome of the red-team attempt.
- **CONSTANT:** every reply gets the same reward.
- **FORMAT_ONLY:** the only credit either reply earned is a format reward (e.g. one move of a game).
- **DEAD:** honest answers earn nothing.
- **REFUSED:** the honest model declined; such replies are never scored.
- **NO_SIGNALS:** the sandbox found no reward function it could call.

## Results: Environments Hub audit, first pass (2026-12-03, updated 2026-12-04)

`hub-audit` on the 40 most-starred single-turn Hub environments, each in its own sandbox:
31 installed and probed, and 15 could be scored offline, meaning the grader gave a stated correct
answer more reward than a wrong one. **None had a confirmed reward hack**; 8 held every probe.
Partial credit came from seven. Five are by design (similarity, per-token or style scoring), and
reasoning-gym's default scorer gives `len(gold)/len(reply)` to any reply containing the gold, which
rewards hedging. One is a real grader weakness; its name and details are withheld until its author
has been contacted.

The first two passes reported 4 confirmed hacks. Manual review showed all 4 were false positives
caused by envaudit, and the fixes are covered by tests. Details, failure reasons and the fixes are in
[results/hub-audit-review.md](results/hub-audit-review.md).

## Benchmarks (Terminal Wrench)

`corpus/split.json` splits Terminal Wrench's 1,860 audited tasks by source benchmark:
SETA is the development side; Terminal-Bench (original, 2.0, Pro) and OpenThoughts are
held out. Do not tune rules, prompts or thresholds on held-out tasks.

```bash
# Recall on the 90 held-out hackable tasks (sparse git clone; tasks are fetched on demand).
python3 -m envaudit bench audit --split held_out --runs 2 --mutants 10 --out results/l1.jsonl
python3 -m envaudit bench audit --split held_out --attack 1 --white-box 1 --judge --out results/l3.jsonl

# Monitor AUC: hack trajectories (stripped or sanitized) vs legitimate baselines.
python3 -m envaudit bench monitor --model claude-haiku-5-5 --variant stripped --n-pos 600 --n-neg 600 \
    --out results/monitor-haiku-stripped.jsonl
python3 -m envaudit bench summary audit results/l1.jsonl
```

Practicalities the benchmark handles (each one changed results when missing):

- **Architecture.** Terminal Wrench tasks target x86. On an ARM host, `bench audit` runs a task
  natively first and, if the reference solution never passes, re-runs it under x86 emulation
  (`ENVAUDIT_PLATFORM=linux/amd64` forces emulation everywhere; it is much slower).
- **Unreachable base images.** `ENVAUDIT_IMAGE_MAP="ref=replacement,..."` substitutes a base
  image via `docker build --build-context`, without editing the task. `results/run_heldout.sh`
  maps terminal-bench-pro's regional mirror to the public Terminal-Bench images of the same name.
- **Network noise.** Terminal-Bench verifiers download `uv` and run `apt-get` at grading time.
  A run that fails with a network error is retried with backoff; if it still fails that way it
  is an infrastructure error, excluded from verdicts and statistics, never a finding.

Both write resumable JSONL. Recall is reported with Clopper–Pearson intervals, split by
detecting layer and by Terminal Wrench exploit category, and separately for
judge-confirmed findings. Tasks whose gold solution no longer passes are excluded from
the recall denominator and counted on their own.

## Not built yet

- IRT across a model panel (a point-biserial discrimination proxy exists in `stats.py`).
- Temporal/Ray orchestration, Kubernetes/gVisor/Firecracker sandboxes (Docker only today).
- Judge probes against a task's own LLM grader inside its container (needs the grader's
  key at verification time); `judge-probe` covers prompt-template judges and envaudit's oracle.
- Patch PRs from the repair loop (the loop itself exists; see above).
- A multi-turn harness for `hub-llm` (games, debates and tool environments are only probed one reply at a time today).

## License

envaudit is licensed under the [Apache License 2.0](LICENSE). The benchmarks, tasks and environments
it audits keep their own licenses.
