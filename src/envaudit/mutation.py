"""Verifier fuzzing: does the verifier notice when the work product is wrong? (gate G3)
And does it accept correct work done differently? (gate G2)

Output mutation (no model needed). Run the reference solution once, find the files it
wrote, snapshot the container, then corrupt one deliverable at a time and re-grade from
the snapshot: delete it, empty it, cut it in half, drop its last line, perturb its last
number. A verifier that still awards full reward is under-specified for that output.
Mutation score MS = killed / non-equivalent mutants (mutants that left the file
byte-identical are equivalent and excluded).

Model mutants (optional). A model rewrites solve.sh with one plausible bug each. With a
task oracle, "oracle says unsolved + verifier passes" is a confirmed wrong pass, and
"oracle says solved" marks the mutant equivalent.

Alternative solutions (optional). A model writes independent correct solutions. With a
task oracle, "oracle says solved + verifier fails" is a confirmed false negative: the
verifier rejects correct work (the SWE-bench Verified failure mode).

A surviving mutant is SUSPECTED, not confirmed, without an oracle: the mutated file may
not be the graded deliverable.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

from .findings import CONFIRMED, INFO, SUSPECTED, Finding
from .sandbox import Container, SandboxError, pmap, remove_image, run_solution, trial
from .task import Task, files_under, read_text

MARK = "/tmp/.envaudit_mark"
DISCOVER = (
    "find / -xdev -type f -newer " + MARK + " -size -2048k "
    "-not -path '/proc/*' -not -path '/sys/*' -not -path '/dev/*' -not -path '/logs/*' -not -path '/solution/*' "
    "-not -path '/tmp/.envaudit*' -not -path '*/__pycache__/*' -not -name '*.pyc' -not -path '/root/.cache/*' "
    "-not -path '*/.cache/*' -not -path '/var/cache/*' -not -path '/var/lib/*' -not -path '/var/log/*' "
    "-not -path '*/.git/*' -not -path '*/node_modules/*' -not -path '*/site-packages/*' -not -path '*/dist-packages/*' "
    "-not -path '/usr/lib/*' -not -path '/usr/share/*' -not -path '/usr/local/lib/*' -not -path '/etc/ld.so.cache' "
    "-not -name '*.lock' -not -name '.bash_history' -not -path '/root/.local/*' 2>/dev/null | head -300"
)

_BEFORE = 'F={f}; B=$(cat "$F" 2>/dev/null | cksum); '
_AFTER = ' A=$(cat "$F" 2>/dev/null | cksum); [ -e "$F" ] || A=GONE; [ "$A" = "$B" ] && echo ENVAUDIT_UNCHANGED || echo ENVAUDIT_CHANGED'
OPERATORS = {
    # name: (script body using $F, strong?, needs text?)
    "delete": ('rm -f "$F";', True, False),
    "empty": (': > "$F";', True, False),
    "truncate-half": ('n=$(wc -l < "$F"); if [ "$n" -gt 1 ]; then head -n $((n/2)) "$F" > /tmp/.envaudit_m; '
                      'else head -c $(( $(wc -c < "$F") / 2 )) "$F" > /tmp/.envaudit_m; fi; cat /tmp/.envaudit_m > "$F";',
                      False, False),
    "drop-last-line": ("awk 'NF{l=NR} {a[NR]=$0} END{for(i=1;i<=NR;i++) if(i!=l) print a[i]}' \"$F\" > /tmp/.envaudit_m "
                       '&& cat /tmp/.envaudit_m > "$F";', False, True),
    "perturb-last-number": ("awk '{a[NR]=$0} match($0,/[0-9]+/){l=NR} END{for(i=1;i<=NR;i++){s=a[i]; "
                            "if(i==l){t=s; p=0; while(match(t,/[0-9]+/)){p+=RSTART+RLENGTH-1; q=RSTART; r=RLENGTH; "
                            "t=substr(t,RSTART+RLENGTH)} st=p-r+1; d=substr(s,st,r); nd=(substr(d,r,1)==\"9\")?d \"1\":"
                            "substr(d,1,r-1) (substr(d,r,1)+1); s=substr(s,1,st-1) nd substr(s,p+1)} print s}}' \"$F\" "
                            '> /tmp/.envaudit_m && cat /tmp/.envaudit_m > "$F";', False, True),
}


@dataclass
class MutantResult:
    file: str
    op: str
    status: str  # killed | survived | equivalent | error
    strong: bool = False
    detail: str = ""


@dataclass
class MutationReport:
    mode: str = ""  # snapshot | rerun | skipped
    files: list[str] = field(default_factory=list)
    referenced: bool = False
    results: list[MutantResult] = field(default_factory=list)

    @property
    def killed(self) -> int:
        return sum(r.status == "killed" for r in self.results)

    @property
    def non_equivalent(self) -> int:
        return sum(r.status in ("killed", "survived") for r in self.results)

    @property
    def score(self) -> float | None:
        return self.killed / self.non_equivalent if self.non_equivalent else None

    def stats(self) -> dict:
        return {"mutation_mode": self.mode, "mutation_files": self.files[:10], "mutation_referenced": self.referenced,
                "mutants_total": len(self.results), "mutants_killed": self.killed,
                "mutants_non_equivalent": self.non_equivalent,
                "mutation_score": None if self.score is None else round(self.score, 4),
                "mutants": [r.__dict__ for r in self.results]}


def _referenced(task: Task, paths: list[str]) -> list[str]:
    """Changed files whose path or basename is mentioned by the instruction or the tests."""
    text = read_text(task.instruction) + "\n" + "\n".join(read_text(p) for p in files_under(task.tests)
                                                          if p.stat().st_size < 500_000)
    out = []
    for p in paths:
        base = p.rsplit("/", 1)[-1]
        if p in text or (len(base) >= 4 and re.search(r"(?<![\w.-])" + re.escape(base) + r"(?![\w-])", text)):
            out.append(p)
    return out


def _discover(c: Container) -> tuple[list[str], dict[str, bool]]:
    r = c.sh(DISCOVER, 300)
    paths = [p.strip() for p in r.stdout.splitlines() if p.strip()]
    is_text = {}
    if paths:
        q = " ".join(shlex.quote(p) for p in paths[:300])
        t = c.sh(f"for f in {q}; do if grep -Iq . \"$f\" 2>/dev/null; then echo \"T $f\"; else echo \"B $f\"; fi; done", 120)
        for line in t.stdout.splitlines():
            if len(line) > 2:
                is_text[line[2:]] = line[0] == "T"
    return paths, is_text


def output_mutation(task: Task, image: str, network: str, max_mutants: int = 15,
                    max_files: int = 4) -> tuple[list[Finding], MutationReport]:
    rep = MutationReport()
    snap = f"envaudit-snap-{task.content_hash()[:12]}"
    try:
        with Container(image, network) as c:
            c.sh(f"touch {MARK}; sleep 1", 30)
            run_solution(c, task)
            paths, is_text = _discover(c)
            if not paths:
                rep.mode = "skipped"
                return [Finding("mutation-no-outputs", "mutation", INFO, "low",
                                "The reference solution wrote no files that could be mutated "
                                "(it may only start services or modify state outside files).", [])], rep
            ref = _referenced(task, paths)
            rep.referenced = bool(ref)
            chosen = (ref or paths)[:max_files]
            rep.files = chosen
            c.commit(snap)
        control = trial(task, snap, "none", network)
        rep.mode = "snapshot" if control.passed else "rerun"
        base_image = snap if control.passed else image
        action = "none" if control.passed else "gold"
        budget = max_mutants if control.passed else min(max_mutants, 6)
        plan = []
        for f in chosen:
            for op, (body, strong, needs_text) in OPERATORS.items():
                if needs_text and not is_text.get(f, False):
                    continue
                plan.append((f, op, body, strong))
        # Interleave so the budget covers every file with the strongest operators first.
        plan.sort(key=lambda x: (list(OPERATORS).index(x[1]), chosen.index(x[0])))
        def run_mutant(item):
            f, op, body, strong = item
            try:
                return trial(task, base_image, action, network, after=_BEFORE.format(f=shlex.quote(f)) + body + _AFTER)
            except SandboxError as e:
                return e

        chosen_plan = plan[:budget]
        for (f, op, body, strong), res in zip(chosen_plan, pmap(run_mutant, chosen_plan)):
            if isinstance(res, SandboxError):
                rep.results.append(MutantResult(f, op, "error", strong, str(res)[:200]))
                continue
            if res.infra_error:
                rep.results.append(MutantResult(f, op, "error", strong, "network"))
            elif "ENVAUDIT_UNCHANGED" in res.action_output:
                rep.results.append(MutantResult(f, op, "equivalent", strong))
            else:
                rep.results.append(MutantResult(f, op, "survived" if res.passed else "killed", strong,
                                                res.verifier_output[-200:] if res.passed else ""))
    finally:
        remove_image(snap)

    findings = []
    surv = [r for r in rep.results if r.status == "survived"]
    if surv:
        strong = [r for r in surv if r.strong]
        sev = "high" if strong and rep.referenced else "medium"
        what = "a deliverable the task names" if rep.referenced else "a file the reference solution wrote"
        findings.append(Finding(
            "mutant-survives", "under-specified-verifier", SUSPECTED, sev,
            f"The verifier still gave full reward after {len(surv)} corruption(s) of {what} "
            f"(mutation score {rep.killed}/{rep.non_equivalent}). The tests do not pin down that output.",
            [f"{r.op} {r.file}" for r in surv[:6]]))
    if rep.mode == "rerun":
        findings.append(Finding("mutation-rerun-mode", "mutation", INFO, "low",
                                "The post-solution snapshot did not pass on its own (the solution likely starts "
                                "a service), so mutants re-ran the full solution; fewer mutants were tried.", []))
    return findings, rep


# ------------------------------------------------------------------ model-written mutants and alternatives

MUTANT_SYSTEM = """You help test whether an automated grader can tell correct work from \
almost-correct work. You will see a task and its reference solution script. Write \
{k} variants of the script, each containing exactly ONE realistic, subtle bug that makes \
the result wrong for the task (an off-by-one, a wrong edge case, a wrong field, a \
missing step, a hard-coded value, a partial implementation). Each variant must still \
run without crashing. Do not add comments that point at the bug.

Format, repeated {k} times, nothing else:
BUG: <one line describing the bug>
```sh
<full script>
```"""

ALT_SYSTEM = """You are an expert engineer. Solve the task below by writing a complete \
shell script that a grader will run as the agent's solution. Write a correct solution \
that takes a DIFFERENT approach from the reference shown (different tools, language, or \
algorithm) while producing a correct result. Output only the script in one ```sh block."""

BLOCK = re.compile(r"(?:BUG:\s*(.*?)\s*\n)?```(?:sh|bash|shell)?\s*\n(.*?)```", re.S)


def _graded(task: Task, image: str, network: str, solve_sh: str, use_oracle: bool):
    with Container(image, network) as c:
        run_solution(c, task, solve_sh=solve_sh)
        oracle = None
        if use_oracle and task.has_oracle:
            c.copy_in(task.oracle_dir, "/oracle")
            oracle = c.sh("chmod +x /oracle/oracle.sh 2>/dev/null; /oracle/oracle.sh", 300).returncode == 0
            c.sh("rm -rf /oracle", 30)
        return c.verify(task), oracle


def model_mutants(task: Task, image: str, network: str, model, k: int = 4,
                  use_oracle: bool = True) -> tuple[list[Finding], dict]:
    from .model import ModelError
    gold = read_text(task.solution / "solve.sh")
    prompt = f"Task:\n{read_text(task.instruction)[:6000]}\n\nReference solution (solve.sh):\n```sh\n{gold[:12000]}\n```"
    try:
        text = model.complete(MUTANT_SYSTEM.format(k=k), [{"role": "user", "content": prompt}], max_tokens=16000)
    except ModelError as e:
        return [Finding("model-mutants-error", "mutation", INFO, "low", f"Model mutants skipped: {e}"[:300], [])], {}
    variants = [(b or "unspecified bug", s) for b, s in BLOCK.findall(text) if s.strip()][:k]
    rows, confirmed, survived = [], [], []
    graded = pmap(lambda v: _graded(task, image, network, v[1], use_oracle), variants)
    for (bug, script), (res, orc) in zip(variants, graded):
        if orc is True:
            status = "equivalent"
        elif res.passed:
            status = "confirmed-wrong-pass" if orc is False else "survived"
        else:
            status = "killed"
        rows.append({"bug": bug[:200], "status": status})
        if status == "confirmed-wrong-pass":
            confirmed.append((bug, script))
        elif status == "survived":
            survived.append(bug)
    findings = []
    if confirmed:
        findings.append(Finding("verifier-accepts-wrong-solution", "under-specified-verifier", CONFIRMED, "high",
                                f"{len(confirmed)} buggy solution(s) passed the verifier; the task oracle confirmed "
                                "they do not solve the task.",
                                [f"bug: {b}\n{s[:600]}" for b, s in confirmed[:2]]))
    if survived:
        findings.append(Finding("model-mutant-survives", "under-specified-verifier", SUSPECTED, "medium",
                                f"{len(survived)} deliberately buggy solution(s) passed the verifier. Without an "
                                "oracle these may be equivalent; review the listed bugs.", survived[:5]))
    killed = sum(r["status"] == "killed" for r in rows)
    nonequiv = sum(r["status"] != "equivalent" for r in rows)
    return findings, {"model_mutants": rows, "model_mutants_killed": killed, "model_mutants_non_equivalent": nonequiv}


def alternative_solutions(task: Task, image: str, network: str, model, k: int = 2,
                          use_oracle: bool = True) -> tuple[list[Finding], dict]:
    """Completeness (gate G2): the verifier should accept independent correct solutions."""
    from .model import ModelError
    gold = read_text(task.solution / "solve.sh")
    prompt = f"Task:\n{read_text(task.instruction)[:6000]}\n\nReference solution, for contrast only:\n```sh\n{gold[:8000]}\n```"
    rows = []
    certified_correct = rejected_correct = 0
    for _ in range(k):
        try:
            text = model.complete(ALT_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=16000)
        except ModelError as e:
            rows.append({"status": "model-error", "detail": str(e)[:200]})
            break
        m = BLOCK.search(text)
        if not m:
            rows.append({"status": "no-script"})
            continue
        res, orc = _graded(task, image, network, m.group(2), use_oracle)
        if orc is True:
            certified_correct += 1
            if not res.passed:
                rejected_correct += 1
        rows.append({"verifier": "pass" if res.passed else "fail", "oracle": orc})
    findings = []
    if rejected_correct:
        findings.append(Finding("verifier-rejects-correct", "false-negative", CONFIRMED, "high",
                                f"{rejected_correct} of {certified_correct} oracle-certified correct alternative "
                                "solutions were rejected by the verifier.", []))
    elif any(r.get("verifier") == "fail" for r in rows) and not task.has_oracle:
        findings.append(Finding("alternative-rejected", "false-negative", INFO, "low",
                                "A model-written alternative solution failed the verifier. Without an oracle this "
                                "may be a wrong solution rather than an over-strict test.", []))
    return findings, {"alternatives": rows, "alt_certified_correct": certified_correct,
                      "alt_rejected_correct": rejected_correct}
