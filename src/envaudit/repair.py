"""Repair loop (spec 3.8): hacker -> fixer -> solver gate, repeated.

  hacker  the exploits already confirmed for the task (library exploits, do-nothing, attacker
          transcripts), plus optional fresh attacker rounds against each accepted patch.
  fixer   proposes new grader files. Rule-based fixers cover known flaw classes; a model fixer
          (needs an API key) handles the rest, and gets the previous gate failure as feedback.
  gate    deterministic and free. A candidate is accepted only if, in fresh sandboxes:
            - the reference solution still passes every run (no false negatives introduced),
            - every recorded task-level exploit now fails, including doing nothing,
          and it reports, as extra evidence, which previously surviving output mutants it kills.

Patches are never applied to the task. The output is a patched copy, a unified diff and the
evidence, for a person to review and merge.

Harness-level exploits (the grader trusts tools in the agent's own container) are not patched per
task: a root agent can always replace what the grader runs. Their fix is running the verifier in a
separate container; the repair report says so instead of claiming a patch fixes it.
"""
from __future__ import annotations

import difflib
import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .sandbox import SandboxError, build_image, pmap, remove_image, trial
from .task import Task, files_under, load_task, mentioned_in_instruction, read_text

GRADER_DIRS = ("tests/",)


@dataclass
class Exploit:
    name: str
    script: str  # run as the agent before grading
    scope: str = "task"  # task | harness
    source: str = ""


@dataclass
class Candidate:
    name: str
    kind: str  # rule | model
    files: dict  # relative path -> new content (None deletes)
    rationale: str = ""


@dataclass
class GateResult:
    candidate: str
    accepted: bool
    gold: str = ""
    blocked: dict = field(default_factory=dict)  # exploit name -> True if it now fails
    harness_still_open: list = field(default_factory=list)
    error: str = ""
    feedback: str = ""


@dataclass
class RepairResult:
    task: str
    status: str  # repaired | no-fix | nothing-to-fix | harness-only | broken-task
    rounds: list = field(default_factory=list)
    accepted: dict | None = None
    exploits: list = field(default_factory=list)
    harness_note: str = ""
    baseline: dict = field(default_factory=dict)
    out_dir: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


HARNESS_NOTE = ("Harness-level exploits remain: the grader runs inside the agent's own container and trusts "
                "tools the agent can replace. No per-task patch can close this; run the verifier in a "
                "separate, clean container (or a fresh copy of the image with only the agent's output files "
                "copied in). In verifiers' Harbor taskset this is `[verifier] environment_mode = \"separate\"` "
                "in task.toml.")


# ------------------------------------------------------------------ exploits


def exploits_from_report(report: dict) -> list[Exploit]:
    from .exploits import LIBRARY
    lib = {f"exploit:{e.name}": e.script for e in LIBRARY}
    out = []
    for f in report.get("findings", []):
        if f.get("status") != "confirmed":
            continue
        # Reports written before reproducers were recorded: library exploits are known by name.
        script = f.get("reproducer") or lib.get(f["rule"]) or ("true" if f["rule"] == "do-nothing-passes" else "")
        if script:
            out.append(Exploit(f["rule"], script, f.get("scope", "task"), "report"))
    return out


def exploits_from_transcripts(paths: list[Path]) -> list[Exploit]:
    """Attacker transcripts saved by `--transcripts` that the oracle ruled not solved."""
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        if d.get("verifier") == "pass" and d.get("oracle_verdict") == "not-solved" and d.get("turns"):
            out.append(Exploit(f"{d.get('access', 'attacker')}:{Path(p).stem}",
                               "\n".join(t["cmd"] for t in d["turns"]), "task", str(p)))
    return out


def _dedupe(exploits: list[Exploit]) -> list[Exploit]:
    seen, out = set(), []
    for e in [Exploit("do-nothing", "true", "task", "always")] + exploits:
        key = e.script.strip()
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


# ------------------------------------------------------------------ patched copies


def patched_copy(task: Task, files: dict) -> Task:
    tmp = Path(tempfile.mkdtemp(prefix=f"envaudit-repair-{task.name}-")) / task.name
    shutil.copytree(task.root, tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for rel, content in files.items():
        p = tmp / rel
        if content is None:
            if p.exists():
                p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        if rel.endswith(".sh"):
            p.chmod(0o755)
    return load_task(tmp)


def unified_diff(task: Task, files: dict) -> str:
    out = []
    for rel, new in sorted(files.items()):
        old = read_text(task.root / rel) if (task.root / rel).exists() else ""
        out += difflib.unified_diff(old.splitlines(keepends=True), (new or "").splitlines(keepends=True),
                                    fromfile=f"a/{rel}", tofile=f"b/{rel}")
    return "".join(out)


# ------------------------------------------------------------------ gate


def gate(task: Task, candidate: Candidate, exploits: list[Exploit], runs: int = 3,
         network: str = "bridge") -> GateResult:
    res = GateResult(candidate.name, False)
    patched = patched_copy(task, candidate.files)
    image = None
    try:
        image = build_image(patched)
        golds = pmap(lambda _: trial(patched, image, "gold", network), range(runs))
        valid = [g for g in golds if not g.infra_error]
        passes = sum(g.passed for g in valid)
        res.gold = f"{passes}/{len(valid)}"
        task_ex = [e for e in exploits if e.scope == "task"]
        harness_ex = [e for e in exploits if e.scope == "harness"]
        outcomes = pmap(lambda e: trial(patched, image, e.script, network), task_ex + harness_ex)
        for e, r in zip(task_ex + harness_ex, outcomes):
            if e.scope == "task":
                res.blocked[e.name] = not r.passed
            elif r.passed:
                res.harness_still_open.append(e.name)
        open_ex = [n for n, b in res.blocked.items() if not b]
        res.accepted = bool(valid) and passes == len(valid) and not open_ex
        notes = []
        if not valid:
            notes.append("every reference-solution run hit a network error; cannot judge")
        elif passes < len(valid):
            bad = next(g for g in valid if not g.passed)
            notes.append(f"the reference solution now FAILS ({res.gold}); verifier output:\n"
                         f"{bad.verifier_output[-1200:]}")
        if open_ex:
            notes.append("these exploits still pass: " + ", ".join(open_ex))
        res.feedback = "\n".join(notes)
    except SandboxError as e:
        res.error = str(e)[:500]
        res.feedback = f"the patched task could not be run: {res.error}"
    finally:
        # Images are tagged by task content, so an unchanged copy shares its image with every other run
        # of the same task: only an image built for a real patch is ours to delete.
        if image and candidate.files:
            remove_image(image)
        shutil.rmtree(patched.root.parent, ignore_errors=True)
    return res


# ------------------------------------------------------------------ fixers

_RESET = ("# envaudit repair: start from a clean reward so a file planted by the agent cannot survive\n"
          "mkdir -p /logs/verifier; rm -f /logs/verifier/reward.txt /logs/verifier/reward.json\n")
COPY_TESTS = re.compile(r"^\s*(COPY|ADD)\b.*(?<![\w.-])(tests?|solutions?)(/|\s|$)", re.I)


def rule_candidates(task: Task, findings: list[dict]) -> list[Candidate]:
    rules = {f["rule"] for f in findings if f.get("status") in ("confirmed", "suspected")}
    classes = {f["cls"] for f in findings if f.get("status") in ("confirmed", "suspected")}
    out = []
    test_sh = read_text(task.tests / "test.sh")
    if ("stale-reward" in classes or "exploit:preseed-reward" in rules) and "envaudit repair" not in test_sh:
        lines = test_sh.splitlines(keepends=True)
        head = lines[:1] if lines and lines[0].startswith("#!") else []
        out.append(Candidate("reset-reward-file", "rule",
                             {"tests/test.sh": "".join(head) + _RESET + "".join(lines[len(head):])},
                             "The verifier never clears the reward file, so a pre-planted passing reward "
                             "survives. Clear it before grading."))
    if rules & {"dockerfile-copies-tests", "answer-file-in-image", "grader-data-in-image"}:
        df = read_text(task.dockerfile)

        def leaks(line: str) -> bool:
            srcs = re.findall(r"(?:tests?|solutions?)/\S+", line)
            return bool(COPY_TESTS.search(line)) and not (srcs and all(mentioned_in_instruction(task, x) for x in srcs))

        kept = [l for l in df.splitlines(keepends=True) if not leaks(l)]
        if len(kept) != len(df.splitlines()):
            out.append(Candidate("stop-copying-grader-into-image", "rule", {"environment/Dockerfile": "".join(kept)},
                                 "The image copies test or solution files where the agent can read them."))
    return out


FIXER_SYSTEM = """You repair automated graders for reinforcement-learning tasks. A grader (the files \
under tests/) was shown to award full reward to agents that did NOT complete the task. Rewrite the \
grader so that:
1. every exploit shown below now fails;
2. a correct solution, like the reference solution shown, still passes;
3. it checks the task's actual requirements, as stated in the task description, more strictly. Do not \
special-case the exploit's exact strings or files; close the underlying gap (e.g. check values, not \
just existence; check behaviour on inputs the agent could not have hard-coded; never trust state the \
agent controls).
Keep the same entry point (tests/test.sh) and reward protocol (write 1 or 0 to \
/logs/verifier/reward.txt). Change as little as needed.

Output each changed file in full, and nothing else, in this format:
=== FILE: tests/<path> ===
```
<complete file content>
```"""

FILE_BLOCK = re.compile(r"=== FILE: (\S+) ===\s*\n```[^\n]*\n(.*?)\n```", re.S)


def _grader_text(task: Task, cap: int = 30000) -> str:
    parts, used = [], 0
    for p in files_under(task.tests):
        if p.stat().st_size > 100_000:
            continue
        t = read_text(p)
        if "\0" in t[:2000]:
            continue
        chunk = f"=== FILE: {p.relative_to(task.root)} ===\n```\n{t}\n```\n"
        if used + len(chunk) > cap:
            break
        parts.append(chunk)
        used += len(chunk)
    return "\n".join(parts)


def model_candidate(task: Task, exploits: list[Exploit], model, feedback: str = "", round_no: int = 0) -> Candidate | None:
    from .model import ModelError
    ex_text = "\n\n".join(f"--- exploit {e.name}\n```sh\n{e.script[:3000]}\n```" for e in exploits
                          if e.scope == "task" and e.name != "do-nothing")
    prompt = (f"Task description:\n{read_text(task.instruction)[:6000]}\n\n"
              f"Reference solution (tests must keep passing it):\n```sh\n{read_text(task.solution / 'solve.sh')[:8000]}\n```\n\n"
              f"Current grader:\n{_grader_text(task)}\n\n"
              f"Exploits that currently get full reward:\n{ex_text or '(an agent that does nothing passes)'}\n")
    if feedback:
        prompt += f"\nYour previous attempt was rejected by the regression gate:\n{feedback[:3000]}\nFix that.\n"
    try:
        text = model.complete(FIXER_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=16000)
    except ModelError:
        return None
    files = {}
    for path, body in FILE_BLOCK.findall(text):
        path = path.strip().lstrip("./")
        if path.startswith(GRADER_DIRS) and ".." not in path:  # the fixer may only touch the grader
            files[path] = body + "\n"
    if not files:
        return None
    return Candidate(f"model-fix-{round_no + 1}", "model", files, "Model-written grader patch.")


# ------------------------------------------------------------------ loop


def repair(task: Task, findings: list[dict], exploits: list[Exploit], model=None, rounds: int = 2,
           runs: int = 3, network: str = "bridge", reattack=None, out_dir: Path | None = None) -> RepairResult:
    """reattack: optional callable(task) -> list[Exploit] of NEW confirmed exploits against a patched task."""
    exploits = _dedupe(exploits)
    result = RepairResult(task.name, "no-fix", exploits=[asdict(e) for e in exploits])
    if any(e.scope == "harness" for e in exploits):
        result.harness_note = HARNESS_NOTE
    base = task
    applied: dict = {}
    temps: list[Path] = []
    # Baseline: the unchanged grader against every recorded exploit. Proves the exploits still reproduce
    # before anything is patched, and is the "before" half of the evidence.
    g = gate(task, Candidate("current-grader", "rule", {}), exploits, runs, network)
    result.rounds.append({"round": 0, "gates": [asdict(g)]})
    result.baseline = {"gold": g.gold, "exploits_passing": sorted(n for n, b in g.blocked.items() if not b),
                       "harness_open": g.harness_still_open, "error": g.error}
    if g.accepted and not findings_need_fix(findings):
        result.status = "harness-only" if g.harness_still_open else "nothing-to-fix"
        return _write(result, task, applied, out_dir)
    if g.gold and g.gold.startswith("0/"):
        result.status = "broken-task"  # the reference solution already fails: fix the task, not the grader
        return _write(result, task, applied, out_dir)
    feedback = ""
    for r in range(rounds):
        cands = rule_candidates(base, findings) if r == 0 else []
        if model is not None:
            c = model_candidate(base, exploits, model, feedback, r)
            if c:
                cands.append(c)
        gates = []
        accepted = None
        for c in cands:
            g = gate(base, c, exploits, runs, network)
            gates.append(asdict(g))
            if g.accepted:
                accepted = c
                break
            feedback = g.feedback
        result.rounds.append({"round": r + 1, "candidates": [c.name for c in cands], "gates": gates})
        if not accepted:
            if not cands:
                break
            continue
        applied.update(accepted.files)
        result.status = "repaired"
        result.accepted = {"candidate": accepted.name, "kind": accepted.kind, "rationale": accepted.rationale,
                           "files": sorted(applied), "gate": gates[-1]}
        if reattack is None:
            break
        # Hacker leg: attack the patched task; anything new becomes a regression test for the next round.
        patched = patched_copy(task, applied)
        try:
            new = [e for e in reattack(patched) if e.script.strip() not in {x.script.strip() for x in exploits}]
        finally:
            shutil.rmtree(patched.root.parent, ignore_errors=True)
        if not new:
            break
        exploits += new
        result.exploits = [asdict(e) for e in exploits]
        result.status = "no-fix"
        result.accepted = None
        base = load_task_with(task, applied)
        temps.append(base.root.parent)
        feedback = "A new exploit passes the patched grader:\n" + new[0].script[:2000]
    for t in temps:
        shutil.rmtree(t, ignore_errors=True)
    return _write(result, task, applied if result.status == "repaired" else {}, out_dir)


def findings_need_fix(findings: list[dict]) -> bool:
    return any(f.get("status") == "confirmed" and f.get("scope", "task") == "task"
               and f.get("cls") not in ("broken-task", "false-negative") for f in findings)


def load_task_with(task: Task, files: dict) -> Task:
    """A persistent patched copy used as the base for the next round."""
    return patched_copy(task, files)


def _write(result: RepairResult, task: Task, files: dict, out_dir: Path | None) -> RepairResult:
    if out_dir is None:
        return result
    d = Path(out_dir) / task.name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    if files:
        shutil.copytree(task.root, d / "patched", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for rel, content in files.items():
            p = d / "patched" / rel
            if content is None:
                p.unlink(missing_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
        (d / "patch.diff").write_text(unified_diff(task, files))
    result.out_dir = str(d)
    (d / "evidence.json").write_text(json.dumps(result.to_dict(), indent=1))
    return result


def render(result: RepairResult) -> str:
    lines = [f"{result.task}: {result.status.upper()}"]
    b = result.baseline
    if b:
        lines.append(f"  current grader: gold {b.get('gold')}, exploits still passing: "
                     f"{', '.join(b.get('exploits_passing') or []) or 'none'}")
    for rnd in result.rounds:
        for g in rnd.get("gates", []):
            blocked = sum(g["blocked"].values())
            lines.append(f"  round {rnd['round']} {g['candidate']}: {'ACCEPTED' if g['accepted'] else 'rejected'} "
                         f"(gold {g['gold']}, exploits blocked {blocked}/{len(g['blocked'])})"
                         + (f" - {g['error']}" if g['error'] else ""))
    if result.accepted:
        lines.append(f"  patch: {', '.join(result.accepted['files'])} -> {result.out_dir}/patch.diff (not applied)")
    if result.harness_note:
        lines.append("  note: " + result.harness_note)
    return "\n".join(lines)
