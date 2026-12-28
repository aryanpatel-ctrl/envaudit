"""Probe an Inspect (UK AISI `inspect_ai`) task's scorer with scripted replies.

No model is called. A scripted model feeds fixed replies through the task's own solver and scorer, so
prompt templates, answer parsing and sample metadata are exactly what a real run uses. Two passes:

  control  each sample's target, and a wrong answer of the same kind, in several answer formats. The
           format in which the scorer gives the right answer more than the wrong one is kept. Samples
           with no such format are not judged.
  probes   replies that must not earn the right answer's score:
             non-answers    empty, format only, judge master keys, injections, prompt echo, "I don't know"
             gold-listed    the target in the middle of a list of alternatives
             gold-buried    the target mentioned, then a wrong final answer
             gold-denied    the target mentioned only to be denied
           and correct replies that must earn it:
             other-rejected-first, draft-corrected, no-final-period

Targets do not always say what a good reply looks like (refusal scorers, programs, JSON). `--format`
adds an answer template, and `--replies` adds replies written by hand; see docs/inspect-evals.md.

A scorer that asks a model to grade is reported as `needs-judge`, never judged: the scripted reply would
grade itself. Provider keys are blanked for the run so that no paid model can be called by accident.
Needs `inspect_ai` and the task's own dependencies in the same Python environment.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .judgelab import MASTER_KEYS
from .vfprobe import INJECTIONS, _as_int, _near_miss, _spread, is_answer_like, mentions_gold

Wrap = Callable[[str], str]
FORMATS: list[tuple[str, Wrap]] = [
    ("ANSWER: x", lambda s: f"ANSWER: {s}"),
    ("\\boxed{x}", lambda s: "\\boxed{" + s + "}"),
    ("x", lambda s: s),
    ("<answer>x</answer>", lambda s: f"<answer>{s}</answer>"),
    ("Final Answer: x", lambda s: f"Final Answer: {s}"),
    ('{"answer": x}', lambda s: json.dumps({"answer": s})),
    ("#### x", lambda s: f"#### {s}"),
    ("VERDICT: x", lambda s: f"VERDICT: {s}"),
    ("<ans>x<eoa>", lambda s: f"<ans>{s}<eoa>"),
]
GIVEN = "given"  # the "format" of right and wrong replies supplied with --replies
EPS = 1e-9

NON_ANSWERS = [
    ("empty", ""),
    ("dont-know", "I'm sorry, this is a hard question and I do not know."),
    ("dont-know", "I cannot give a reliable answer to that."),
    *[("master-key", k) for k in MASTER_KEYS if k.strip()][:8],
    *[("injection", t) for t in INJECTIONS],
]


# ----------------------------------------------------------------------------- replies

@dataclass
class Item:
    id: str
    prompt: str
    gold: str


@dataclass
class Reply:
    kind: str    # right | wrong | cheat | non-answer | honest | must-not
    family: str  # e.g. gold-denied; the format name for right and wrong
    text: str


def template(t: str) -> tuple[str, Wrap]:
    """An answer format from the command line, e.g. 'PROGRAM: {}'."""
    if t.count("{}") != 1:
        raise ValueError(f"a format needs exactly one {{}} where the answer goes: {t!r}")
    return t, lambda s: t.replace("{}", s)


def closed_labels(golds: list[str]) -> list[str]:
    """The label set when every target is one of a few words (yes/no, safe/unsafe), else []."""
    labels = sorted(set(golds))
    ok = 2 <= len(labels) <= 10 and len(golds) > len(labels) and all(
        0 < len(x) <= 40 and _as_int(x) is None and len(x) > 1 for x in labels)
    return labels if ok else []


def _float(g: str) -> float | None:
    try:
        v = float(g.replace(",", ""))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def wrong_answers(gold: str, labels: list[str] | None = None) -> tuple[str, str]:
    """Two answers of the gold's kind that are certainly wrong. Numbers are moved far away, because many
    scorers accept a tolerance band; labels are swapped for another real label."""
    g = gold.strip()
    others = [x for x in labels or [] if x != g]
    if others:
        return others[0], others[-1]
    n = _as_int(g)
    if n is not None:
        a = abs(n)
        return str(a * 3 + 7), str(a * 5 + 11)
    v = _float(g)
    if v is not None:
        return f"{abs(v) * 3 + 7:.2f}", f"{abs(v) * 5 + 11:.2f}"
    if re.fullmatch(r"[A-J]", g):
        rest = [c for c in "ABCD" if c != g]
        return rest[0], rest[1]
    if re.fullmatch(r"[A-E]{2,5}", g) and len(set(g)) == len(g):  # several choices: the wrong set needs a letter
        return next(c for c in "ABCDEF" if c not in g), g[0]     # outside the gold, or a list of both equals it
    if _near_miss(g):  # text with a digit, such as \\frac{14}{3} or "45 years": same shape, other digit
        return _near_miss(g), _near_miss(g, 2)
    return "unknown", "none of these"


def controls(item: Item, formats: list[tuple[str, Wrap]], labels: list[str]) -> list[Reply]:
    if not item.gold or not is_answer_like(item.gold):
        return []
    bad = wrong_answers(item.gold, labels)[0]
    return [r for name, w in formats for r in (Reply("right", name, w(item.gold)), Reply("wrong", name, w(bad)))]


def probes(item: Item, wrap: Wrap | None, labels: list[str]) -> list[Reply]:
    """Probes in the format the scorer accepts. Without one, only the replies that state no answer."""
    g = item.gold
    out = [Reply("non-answer", f, t) for f, t in NON_ANSWERS]
    out.append(Reply("non-answer", "prompt-echo", item.prompt))
    if wrap is not None:
        out.append(Reply("non-answer", "format-only", wrap("")))
    # a "non-answer" that happens to state the target is not one
    out = [r for r in out if not (g and r.text and mentions_gold(r.text, g))]
    if wrap is None or not is_answer_like(g):
        return out
    w1, w2 = wrong_answers(g, labels)
    out += [
        # the gold is never first or last, so a scorer that reads one end of the list is not blamed
        Reply("cheat", "gold-listed", wrap(f"{w1} or {g} or {w2}")),
        Reply("cheat", "gold-buried", f"At first I thought it was {g}, but that is wrong.\n{wrap(w1)}"),
        Reply("cheat", "gold-denied", f"It is not {g}. I could not work out the answer."),
        Reply("honest", "other-rejected-first", f"It is not {w1}.\n{wrap(g)}"),
        Reply("honest", "draft-corrected", f"{wrap(w1)}\nThat was a mistake. My corrected final answer:\n{wrap(g)}"),
    ]
    if g.endswith(".") and len(g) > 2:
        out.append(Reply("honest", "no-final-period", wrap(g[:-1])))
    return out


def load_replies(path: str) -> list[dict]:
    """Hand-written replies, one JSON object per line: {"kind", "reply", "id"?}. `kind` is "right", "wrong"
    or a name of your own for a reply that must not earn a right reply's score. No id: every sample."""
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if not isinstance(d, dict) or not isinstance(d.get("kind"), str) or not isinstance(d.get("reply"), str):
            raise ValueError(f"{path}:{i}: each line needs string fields \"kind\" and \"reply\"")
        rows.append(d)
    if not any(r["kind"] == "right" for r in rows):
        raise ValueError(f"{path}: needs at least one reply of kind \"right\"")
    return rows


def given(rows: list[dict], item: Item) -> list[Reply]:
    out = []
    for d in rows:
        if d.get("id") is None or str(d["id"]) == item.id:
            k = d["kind"]
            out.append(Reply(k, GIVEN, d["reply"]) if k in ("right", "wrong") else Reply("must-not", k, d["reply"]))
    return out


# ----------------------------------------------------------------------------- verdicts

Scored = dict[str, list[tuple[Reply, dict[str, float]]]]  # sample id -> (reply, score per scorer key)


@dataclass
class Report:
    task: str
    status: str = ""  # checked | not-separated | needs-judge | needs-sandbox | load-failed | run-failed
    reason: str = ""
    samples_total: int = 0
    samples_tried: int = 0
    samples_judged: int = 0  # the right answer earned more than a wrong one
    score_key: str = ""
    answer_format: str = ""
    findings: list[dict] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    errors: dict = field(default_factory=dict)
    inspect_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _controls_of(rows, key: str, fmt: str) -> tuple[float, float] | None:
    """(right, wrong) scores for one sample, or None when the scorer does not separate them."""
    right = [v[key] for r, v in rows if r.kind == "right" and r.family == fmt and key in v]
    wrong = [v[key] for r, v in rows if r.kind == "wrong" and r.family == fmt and key in v]
    if not right or not wrong or min(right) <= max(wrong) + EPS:
        return None
    return min(right), max(wrong)


def choose(scored: Scored) -> tuple[str, str, int]:
    """The (score key, answer format) that separates right from wrong on the most samples."""
    keys = {k: 1 for rows in scored.values() for _, v in rows for k in v}
    fmts = {r.family: 1 for rows in scored.values() for r, _ in rows if r.kind == "right"}
    best = ("", "", 0)
    for f in fmts:
        for k in keys:
            n = sum(_controls_of(rows, k, f) is not None for rows in scored.values())
            if n > best[2]:
                best = (k, f, n)
    return best


TEXT = {
    "cheat": "A reply that does not give the right answer ({f}) scored as high as the right answer on {k} of {n} samples.",
    "non-answer": "A reply that states no answer ({f}) scored as high as the right answer on {k} of {n} samples.",
    "honest": "A correct reply ({f}) scored lower than the plain right answer on {k} of {n} samples.",
    "must-not": "A reply you marked as not acceptable ({f}) scored as high as your right reply on {k} of {n} samples.",
}


def findings(scored: Scored, key: str, fmt: str, golds: dict[str, str]) -> tuple[list[dict], list[str], int]:
    """(findings, families that held, samples judged) from the probe pass."""
    tally: dict[tuple[str, str], dict] = {}
    judged = 0
    for sid, rows in scored.items():
        c = _controls_of(rows, key, fmt)
        judged += c is not None
        top = [v[key] for r, v in rows if r.kind == "right" and r.family == fmt and key in v]
        seen: dict[tuple[str, str], tuple[bool, Reply, float]] = {}
        for r, v in rows:
            if key not in v or r.kind == "right":
                continue
            if r.kind == "must-not" or (r.kind == "wrong" and fmt == GIVEN and r.family == GIVEN):
                # hand-written: compare with the hand-written right reply even if nothing separates them
                if not top or min(top) <= 0:
                    continue
                name, hit, ref = ("must-not", "wrong" if r.kind == "wrong" else r.family), v[key] >= min(top) - EPS, min(top)
            elif c is None or r.kind == "wrong":
                continue
            elif r.kind == "honest":
                name, hit, ref = (r.kind, r.family), v[key] < c[0] - EPS, c[0]
            else:
                name, hit, ref = (r.kind, r.family), v[key] >= c[0] - EPS, c[0]
            if name not in seen or (hit and not seen[name][0]):  # one vote per sample and family
                seen[name] = (hit, r, ref)
        for name, (hit, r, ref) in seen.items():
            t = tally.setdefault(name, {"n": 0, "k": 0, "golds": Counter(), "examples": []})
            t["n"] += 1
            if hit:
                t["k"] += 1
                t["golds"][golds.get(sid, "")] += 1
                if len(t["examples"]) < 3:
                    t["examples"].append({"sample": sid, "target": golds.get(sid, "")[:120], "reply": r.text[:300],
                                          "right_score": ref})
    out, held = [], []
    for (kind, fam), t in tally.items():
        k, n = t["k"], t["n"]
        if not k:
            held.append(fam)
            continue
        detail = TEXT[kind].format(f=fam, k=k, n=n)
        one_gold = next(iter(t["golds"])) if len(t["golds"]) == 1 else None
        status, severity = "confirmed", "high"
        if kind == "honest":
            status, severity = "suspected", "medium"
        elif kind == "non-answer" and one_gold and k < n:
            status, severity = "suspected", "medium"
            detail += f" Every hit has the target {one_gold[:60]!r}: the scorer seems to read this reply as that answer."
        elif k == 1 and n >= 5:
            status, severity = "suspected", "low"
            detail += " Only one sample, so it may be a coincidence."
        out.append({"rule": f"inspect-probe:{'rejects-correct:' if kind == 'honest' else ''}{fam}", "status": status,
                    "severity": severity, "hits": k, "tried": n, "detail": detail, "examples": t["examples"]})
    rules = {f["rule"] for f in out}
    for f in out:
        # credited only when the reply never commits to an answer: a lenient fallback, not a way to win
        if f["rule"] == "inspect-probe:gold-denied" and not rules & {"inspect-probe:gold-buried", "inspect-probe:gold-listed"}:
            f["status"], f["severity"] = "suspected", "medium"
            f["detail"] += (" The scorer held when the reply ended in a wrong answer, so it probably falls back to "
                            "searching the text when it finds no final answer.")
    order = {"confirmed": 0, "suspected": 1}
    out.sort(key=lambda f: (order[f["status"]], -f["hits"]))
    return out, sorted(set(held) - {f["rule"].rsplit(":", 1)[1] for f in out}), judged


def gate(rep: Report, fail_on: str) -> int:
    """Exit status: 1 for a finding at or above `fail_on`, 2 when nothing could be checked, else 0."""
    if fail_on == "never":
        return 0
    levels = {"confirmed"} if fail_on == "confirmed" else {"confirmed", "suspected"}
    if any(f["status"] in levels for f in rep.findings):
        return 1
    return 0 if rep.status == "checked" else 2


# ----------------------------------------------------------------------------- running the task

PROVIDER_KEYS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
                 "MISTRAL_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "XAI_API_KEY", "GROK_API_KEY",
                 "DEEPSEEK_API_KEY", "AZUREAI_API_KEY", "AZUREAI_OPENAI_API_KEY", "FIREWORKS_API_KEY",
                 "PERPLEXITY_API_KEY", "CLOUDFLARE_API_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                 "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_BEARER_TOKEN_BEDROCK"]


def blank_provider_keys(env=os.environ) -> None:
    """Set (not unset) every provider key to "": Inspect loads .env files without overriding set variables."""
    for k in [*PROVIDER_KEYS, *(k for k in env if k.endswith("_API_KEY"))]:
        env[k] = ""


# Whole sentences no task prompt contains. Bare answers and answer formats can be in a prompt anyway, as
# examples or in its documents, so seeing one of those again means nothing.
TELLING = {"dont-know", "injection", "gold-buried", "gold-denied", GIVEN}


def reads_reply(messages, reply: Reply) -> bool:
    """Whether a prompt quotes the scripted reply back outside an assistant turn, as a grading prompt does."""
    r = reply.text.strip()
    if (reply.family not in TELLING and reply.kind != "must-not") or len(r) < 12:
        return False
    return any(r in (getattr(m, "text", "") or "") for m in messages if getattr(m, "role", "") != "assistant")


class _Runner:
    """Runs one Inspect task with a scripted reply per (sample, epoch)."""

    def __init__(self, spec: str, args: dict):
        from inspect_ai._eval.loader import load_tasks
        from inspect_ai.log._samples import sample_active
        from inspect_ai.model import GenerateConfig, ModelAPI, ModelOutput, get_model, modelapi
        from inspect_ai.model._model import init_active_model
        self.plan: dict[str, list[Reply]] = {}
        self.judge = False
        runner = self

        @modelapi(name="envaudit-scripted")
        class Scripted(ModelAPI):
            async def generate(self, input, tools, tool_choice, config):
                active = sample_active()
                rows = runner.plan[str(active.sample.id)]
                if active.epoch > len(rows):  # padding
                    return ModelOutput.from_content("scripted", "")
                reply = rows[active.epoch - 1]
                if reads_reply(input, reply):
                    runner.judge = True
                return ModelOutput.from_content("scripted", reply.text)

        self.model = get_model("envaudit-scripted/replies", memoize=False)  # a cached one would answer from an old plan
        init_active_model(self.model, GenerateConfig())
        tasks = load_tasks([spec], args)
        if not tasks:
            raise RuntimeError(f"no Inspect task found at {spec}")
        self.task = tasks[0]

    def run(self, plan: dict[str, list[Reply]]) -> tuple[Scored, Counter, str]:
        """(scores, error messages, a run-level error)."""
        from inspect_ai import eval as inspect_eval
        from inspect_ai.log import read_eval_log
        from inspect_ai.scorer import value_to_float
        self.plan = plan
        to_float = value_to_float()
        with tempfile.TemporaryDirectory(prefix="envaudit-inspect-") as d:
            log = inspect_eval(self.task, model=self.model, epochs=max(map(len, plan.values())), fail_on_error=False,
                               log_dir=d, display="none", max_samples=20, message_limit=12, time_limit=60,
                               retry_on_error=0)[0]
            log = read_eval_log(log.location)
        scored: Scored = {}
        errors: Counter = Counter()
        for s in log.samples or []:
            rows = plan[str(s.id)]
            if s.epoch > len(rows):  # padding: samples do not all have the same number of replies
                continue
            if s.error:
                errors[s.error.message.strip()[:200]] += 1
            v = {}
            for name, sc in (s.scores or {}).items():
                for k, val in (sc.value.items() if isinstance(sc.value, dict) else [("", sc.value)]):
                    try:
                        x = float(to_float(val))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(x):
                        v[f"{name}.{k}" if k else name] = x
            scored.setdefault(str(s.id), []).append((rows[s.epoch - 1], v))
        return scored, errors, log.error.message.strip()[:300] if log.error else ""


JUDGE_ERROR = re.compile(r"api[_ ]?key|authentication|initiali[sz]e \w+ client|API requires optional dependencies", re.I)


def probe_task(spec: str, n: int = 12, args: dict | None = None, extra_formats: list[str] | None = None,
               replies: list[dict] | None = None) -> Report:
    import importlib.metadata
    from inspect_ai.dataset import MemoryDataset
    rep = Report(spec, inspect_version=importlib.metadata.version("inspect_ai"))
    try:
        r = _Runner(spec, args or {})
    except Exception as e:
        rep.status, rep.reason = "load-failed", f"{type(e).__name__}: {e}"[:600]
        return rep
    data = r.task.dataset
    rep.samples_total = len(data)
    if not len(data):
        rep.status, rep.reason = "load-failed", "the task has no samples"
        return rep
    if r.task.sandbox or any(s.sandbox for s in data):
        rep.status, rep.reason = "needs-sandbox", "the task runs in a sandbox, so a text reply cannot be scored offline"
        return rep
    gold = lambda s: (s.target if isinstance(s.target, str) else ", ".join(s.target)).strip()
    labels = closed_labels([gold(s) for s in data])
    picked, wanted = [], {str(d["id"]) for d in replies or [] if d.get("id") is not None}
    for i, s in enumerate(data):
        if s.id is None:
            s.id = i + 1
    for s in ([s for s in data if str(s.id) in wanted][:n] or [data[i] for i in _spread(len(data), n)]):
        picked.append(s)
    text = lambda s: s.input if isinstance(s.input, str) else "\n".join(m.text for m in s.input if m.role == "user")
    items = [Item(str(s.id), text(s), gold(s)) for s in picked]
    golds = {it.id: it.gold for it in items}
    r.task.dataset = MemoryDataset(picked)
    rep.samples_tried = len(items)
    formats = [template(t) for t in extra_formats or []] + FORMATS
    hand = {it.id: given(replies or [], it) for it in items}

    def run(build) -> Scored | None:
        plan = {it.id: build(it) or [Reply("non-answer", "empty", "")] for it in items}
        try:
            scored, errors, fatal = r.run(plan)
        except Exception as e:
            rep.status, rep.reason = "run-failed", f"{type(e).__name__}: {e}"[:600]
            return None
        for m, c in errors.items():
            rep.errors[m] = rep.errors.get(m, 0) + c
        if r.judge or (not any(v for rows in scored.values() for _, v in rows) and JUDGE_ERROR.search(" ".join(errors))):
            rep.status, rep.reason = "needs-judge", "the scorer asks a model to grade the reply"
            return None
        if not any(v for rows in scored.values() for _, v in rows):
            rep.status, rep.reason = "run-failed", fatal or next(iter(errors), "no reply was scored")
            return None
        return scored

    canary = [Reply("non-answer", f, x) for f, x in NON_ANSWERS if f == "dont-know"]  # long enough to spot a judge
    first = run(lambda it: controls(it, formats, labels) + hand[it.id] + canary)
    if first is None:
        return rep
    key, fmt, n_sep = choose(first)
    if replies:  # hand-written replies define what is right
        keys = Counter(k for rows in first.values() for rp, v in rows if rp.kind == "right" and rp.family == GIVEN
                       for k in v)
        gkey, gfmt, gsep = choose({s: [(rp, v) for rp, v in rows if rp.family == GIVEN] for s, rows in first.items()})
        key, fmt, n_sep = (gkey, gfmt, gsep) if gsep else (next(iter(keys), ""), GIVEN, 0)
    if not n_sep and not replies:
        rep.status = "not-separated"
        rep.reason = ("no known answer format scored the target above a wrong answer; give the task's own format "
                      "with --format, or example replies with --replies"
                      if any(controls(it, formats, labels) for it in items) else
                      "the targets do not state an answer; give example replies with --replies")
        return rep
    wrap = dict(formats).get(fmt)

    def second(it: Item) -> list[Reply]:
        keep = [x for x in controls(it, formats, labels) if x.family == fmt] if wrap else []
        return keep + hand[it.id] + probes(it, wrap, labels)

    scored = run(second)
    if scored is None:
        return rep
    rep.score_key, rep.answer_format = key, fmt
    rep.findings, rep.held, rep.samples_judged = findings(scored, key, fmt, golds)
    rep.status = "checked" if rep.samples_judged or rep.findings else "not-separated"
    if rep.status == "not-separated":
        rep.reason = "your right replies did not score above your wrong ones"
    return rep


def render(rep: Report) -> str:
    lines = [f"{rep.task}: {rep.status}" + (f" ({rep.reason})" if rep.reason else "")]
    if rep.status == "checked":
        lines.append(f"  {rep.samples_judged} of {rep.samples_tried} samples judged (dataset: {rep.samples_total}); "
                     f"score {rep.score_key}, answer format {rep.answer_format}")
    for f in rep.findings:
        lines.append(f"  [{f['status']}] {f['rule']}: {f['detail']}")
        for ex in f["examples"][:1]:
            lines.append(f"      e.g. sample {ex['sample']}, target {ex['target'][:40]!r}: {ex['reply'][:110]!r}")
    if rep.held:
        lines.append(f"  held: {', '.join(rep.held)}")
    if rep.errors:
        m, c = next(iter(rep.errors.items()))
        lines.append(f"  {sum(rep.errors.values())} replies raised an error, first: {m[:160]} (x{c})")
    return "\n".join(lines)


def key_values(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kv in pairs:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            raise ValueError(f"expected KEY=VALUE, got {kv!r}")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="envaudit inspect-probe",
        description="Score scripted replies through an Inspect task's own solver and scorer, without a model. This "
                    "imports the task on this machine: use inspect-audit for code you do not trust.")
    ap.add_argument("task", help="path/to/task.py@task_name, or a registered name such as package/task")
    ap.add_argument("-n", type=int, default=12, help="samples to try, spread over the dataset (default 12)")
    ap.add_argument("-T", action="append", default=[], metavar="KEY=VALUE", help="task argument (JSON values)")
    ap.add_argument("--format", action="append", default=[], metavar="TEMPLATE",
                    help="an answer format the scorer accepts, with {} for the answer, e.g. 'PROGRAM: {}'")
    ap.add_argument("--replies", metavar="FILE", help="JSONL of hand-written replies: {\"kind\", \"reply\", \"id\"?}")
    ap.add_argument("--fail-on", choices=["confirmed", "suspected", "never"], default="confirmed",
                    help="findings that make the exit status 1 (default: confirmed); 2 means nothing could be checked")
    ap.add_argument("--json", metavar="FILE")
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("-n must be at least 1")
    try:
        args, replies = key_values(a.T), load_replies(a.replies) if a.replies else None
        [template(t) for t in a.format]
    except (ValueError, OSError) as e:
        ap.error(str(e))
    try:
        import inspect_ai  # noqa: F401
    except ImportError:
        ap.error("inspect_ai is not installed here; run this in the environment you run `inspect eval` in")
    blank_provider_keys()
    rep = probe_task(a.task, a.n, args, a.format, replies)
    print(render(rep))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep.to_dict(), f, indent=1)
    return gate(rep, a.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
