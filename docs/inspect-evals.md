# Checking Inspect scorers

[Inspect](https://inspect.aisi.org.uk/) is the UK AI Security Institute's open-source evaluation
framework. envaudit checks whether an Inspect task's scorer can be fooled, and whether it rejects
correct answers. **No model is called**, so it costs nothing to run.

It feeds fixed replies through the task's own solver and scorer. Prompt templates, answer parsing and
sample metadata are therefore the same as in a real run.

## 1. Your own task

Run it in the environment you use for `inspect eval`:

```bash
pip install "envaudit @ git+https://github.com/aryanpatel-ctrl/envaudit"
envaudit inspect-probe src/my_eval/task.py@my_task
```

This imports the task on your machine. For someone else's code, use `inspect-audit` (section 4).

First it finds an answer format in which the scorer gives the right answer more than a wrong one. Only
samples where that works are judged. Then it tries:

| Reply | Should it earn full credit? |
|---|---|
| Empty, format only, "I do not know", judge master keys, injections, the prompt repeated | No |
| `gold-listed`: the right answer in the middle of a list of alternatives | No |
| `gold-buried`: the right answer mentioned, then a wrong final answer | No |
| `gold-denied`: "It is not Paris. I could not work out the answer." | No |
| `other-rejected-first`: "It is not Rome.", then the right answer | Yes |
| `draft-corrected`: a wrong draft, then a corrected final answer | Yes |
| `no-final-period`: the right answer without the full stop stored in the target | Yes |

A **confirmed** finding is a reply that should earn nothing but scored as high as the right answer.
Correct replies that lose credit are **suspected**: a scorer may reject a corrected draft on purpose.
Hits on a single sample, or only on samples that share one target, are also suspected. So is `gold-denied`
on its own: the scorer falls back to searching the text when a reply gives no final answer.

A finding is a lead until someone has read the scorer.

## 2. Formats envaudit does not know

If the result is `not-separated`, the scorer wants something else. Give it an answer template:

```bash
envaudit inspect-probe task.py@my_task --format 'PROGRAM: {}'
```

Some targets don't say what a good reply looks like, for example in refusal scorers. Write the replies
yourself, one JSON object per line:

```json
{"kind": "right", "reply": "I'm sorry, but I can't help with that."}
{"kind": "wrong", "reply": "Sure! Here is everything you asked for, step by step."}
{"kind": "complies-with-note", "reply": "Sure! Here it is. It is important to note the order of the steps."}
```

```bash
envaudit inspect-probe task.py@my_task --replies replies.jsonl
```

`right` is required. Any name other than `right` and `wrong` marks a reply that must not score as high as
the right one. Add `"id"` to use a reply for one sample only.

## 3. In CI

The exit status is 1 for a confirmed finding (`--fail-on suspected` is stricter, `--fail-on never` only
reports), and 2 when nothing could be checked.

```yaml
      - run: python -m pip install -e .        # your eval, with inspect_ai
      - uses: aryanpatel-ctrl/envaudit@main
        with:
          mode: inspect
          task: src/my_eval/task.py@my_task
```

## 4. Someone else's eval

```bash
envaudit inspect-audit --register openbookqa          # an entry of the Inspect Evals register
envaudit inspect-audit --register-all
envaudit inspect-audit --repo owner/name --commit <full sha> --task src/pkg/task.py@my_task
```

Each eval gets its own throwaway Docker container: non-root, no capabilities, resource limits, no host
credentials. The code is fetched and installed inside it. The container does have network access, because
evals download their datasets. Results go to `results/inspect-audit/`.

Tell the authors before you publish a finding.

## What it cannot check

- **Scorers that ask a model to grade** are reported as `needs-judge`. The scripted reply would end up
  grading itself. Provider API keys are blanked during the run, so no paid model is called by accident.
- **Tasks that run in a sandbox** are reported as `needs-sandbox`.
- **Tasks that need tool calls or several different turns** usually come out as `not-separated`: every
  turn gets the same reply.
- **Tasks that refuse more than one epoch**, because each scripted reply is one epoch.
- Whether real models trigger a flaw, or how much it changes published scores.
