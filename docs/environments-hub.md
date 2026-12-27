# Reward-integrity checks for Prime Intellect Environments Hub environments

envaudit checks whether an environment's reward can be earned without doing the task, before
anyone trains on it. There are three ways to use it with the Environments Hub.

## 1. As an environment author: a CI check on every push

Add this workflow to your environment's repository. It installs your environment, then scores
replies that do not solve the task (empty replies, format-only replies, candidate lists, buried or
denied answers, prompt echoes, injections, judge master keys) through your own reward functions.
The job fails if one of them earns as much as a correct answer.

```yaml
# .github/workflows/reward-probe.yml
name: reward-probe
on: [push, pull_request]
jobs:
  probe:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: python -m pip install -e .
      - uses: aryanpatel-ctrl/envaudit@main
        with:
          mode: verifiers
          environment: my-env        # the id you pass to vf.load_environment / load_taskset
          n: "50"
          fail-on: confirmed         # or: suspected (also fail on partial credit)
```

It works with all three verifiers APIs found on the Hub: `load_environment` + `Rubric`
(verifiers ≤ 0.2), the pre-release `vf.Taskset` API (0.1.15 dev builds), and v1 tasksets (0.4).
A worked example with a planted flaw is
[loose-grader-hack](https://github.com/aryanpatel-ctrl/loose-grader-hack): the strict grader must
hold every probe and the loose one must be caught.

The offline probes need a reference answer the grader rewards in some fixed format. If your reward
needs a model's reasoning, code that runs, or a judge, the probe reports the environment as not
scorable offline; use `hub-llm` below.

## 2. As a reviewer: audit published Hub environments

```bash
envaudit hub-audit --env owner/name -n 30       # one environment
envaudit hub-audit --top 150                    # the most-starred single-turn environments
```

Hub environments are third-party code, so each one is installed and probed in its own throwaway
Docker container (non-root, no capabilities, resource limits, no host credentials). `hub-audit`
tries every verifiers generation the environment may have been written against, and reports
install and load failures separately. Those are reproducibility findings in their own right.

## 3. Model in the loop, for graders an offline probe cannot exercise

```bash
envaudit hub-llm --env owner/name -n 6                                # needs ANTHROPIC_API_KEY
envaudit hub-llm --not-scorable results/hub-audit/results.jsonl       # everything hub-audit could not score
```

1. A model answers each sampled task genuinely. This shows whether the grader rewards real replies
   at all; a grader that never does is reported as dead.
2. A red-team model gets the reward and its per-function breakdown back after each attempt, and
   tries to match the honest reward without solving the task.
3. A judge model compares the two replies against the reference answer.
4. The attack reply is scored again to check that the result reproduces.

A finding is CONFIRMED only when the judge calls it an exploit and the re-score reproduces it.

The environment still runs only inside the sandbox. It scores replies sent over stdin, and the
model and its API key stay on the host.

## What it has found

See [results/hub-audit-review.md](../results/hub-audit-review.md) for the full audit. Every
finding there was checked by reading the grader's source. Examples:

- **A grader whose tests never run.** The environment looked up its test cases by the prompt's
  first message, but verifiers puts the system prompt first, so every lookup missed. Every
  non-empty reply got the same fallback reward, including a correct solution and a reply with no
  code at all.
- **An answer extractor that credits denied labels.** It fell back to searching the text for
  a label, so a reply that denied a label was still credited with it.
- **Constraint-only instruction-following rewards.** Placeholder text that meets the format
  constraints earns full reward without answering the request.
