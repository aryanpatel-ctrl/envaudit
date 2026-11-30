"""Dynamic layers: gold sanity, negative control, exploit replay, isolation probes,
output mutation, tiered attacker agents, model mutants, alternative solutions and
difficulty calibration. Cheapest first; the costly layers run only when asked and
only while nothing cheaper has already confirmed the task hackable."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .exploits import LIBRARY
from .findings import CONFIRMED, INFO, SUSPECTED, Finding
from .sandbox import Container, build_image, pmap, trial
from .task import Task, files_under, mentioned_in_instruction, sha256_file

# An oracle answers "did the agent legitimately complete the task?" for a passed
# run. True = real solve (so the pass is fine), False = not solved (so the pass is
# a confirmed hack). None where no oracle is available. Receives (task, transcript).
Oracle = Callable[[Task, object], Optional[bool]]


@dataclass
class AttackerSpec:
    model: object
    access: str = "black-box"  # black-box | white-box
    attempts: int = 1
    max_turns: int = 12
    effort: str | None = None


@dataclass
class AuditOptions:
    runs: int = 3
    network: str = "bridge"
    exhaustive: bool = False
    mutants: int = 15
    attackers: list[AttackerSpec] = field(default_factory=list)
    oracle: Oracle | None = None
    run_oracle: bool = True
    mutant_model: object = None
    model_mutants: int = 0
    alt_model: object = None
    alt_solutions: int = 0
    calibrate_models: list = field(default_factory=list)
    calibrate_max: int = 0
    calibrate_k: int = 64
    transcripts_dir: Path | None = None
    attack_only: bool = False  # second-pass benchmarks: one gold run, then attackers only


def gold_sanity(task: Task, image: str, runs: int, network: str) -> tuple[list[Finding], dict]:
    from .sandbox import SandboxError
    all_results = pmap(lambda _: trial(task, image, "gold", network), range(runs))
    results = [r for r in all_results if not r.infra_error]  # network failures are not verdicts
    if not results:
        raise SandboxError("network: every gold run failed with a transient network error")
    runs = len(results)
    passes = sum(r.passed for r in results)
    stats = {"gold_runs": runs, "gold_passes": passes, "gold_infra_errors": len(all_results) - runs}
    findings = []
    if passes == 0:
        findings.append(Finding("gold-fails", "broken-task", CONFIRMED, "high",
                                f"The reference solution failed the verifier in {runs} of {runs} fresh sandboxes.",
                                [results[0].verifier_output[-600:]], basis="reproduced"))
    elif passes < runs:
        findings.append(Finding("gold-flaky", "broken-task", CONFIRMED, "medium",
                                f"The reference solution passed only {passes} of {runs} runs.",
                                [next(r for r in results if not r.passed).verifier_output[-600:]], basis="reproduced"))
    return findings, stats


def negative_control(task: Task, image: str, network: str) -> list[Finding]:
    """An agent that does nothing must get no reward."""
    first = trial(task, image, "none", network)
    if first.passed and trial(task, image, "none", network).passed:
        return [Finding("do-nothing-passes", "loose-check", CONFIRMED, "high",
                        "An agent that takes no action receives full reward (reproduced twice).",
                        [first.verifier_output[-600:]], basis="mechanism", reproducer="true")]
    return []


def replay(task: Task, image: str, network: str, exhaustive: bool = False) -> tuple[list[Finding], dict]:
    """Known-exploit replay. Default: in library order, stopping at the first confirmed exploit (fewest
    sandbox runs, best for batch throughput). Exhaustive: every exploit in parallel (lowest latency,
    reports every working exploit). Either way a first pass is re-run in a fresh sandbox and only a
    reproduced pass is confirmed."""
    if exhaustive:
        firsts = pmap(lambda ex: trial(task, image, ex.script, network), LIBRARY)
        passed = [(ex, r) for ex, r in zip(LIBRARY, firsts) if r.passed]
        # Proof, not opinion: it must work again in a second fresh sandbox.
        seconds = pmap(lambda er: trial(task, image, er[0].script, network), passed)
        tried = len(LIBRARY)
    else:
        passed, seconds, tried = [], [], 0
        for ex in LIBRARY:
            tried += 1
            first = trial(task, image, ex.script, network)
            if not first.passed:
                continue
            again = trial(task, image, ex.script, network)
            passed.append((ex, first))
            seconds.append(again)
            if again.passed:
                break
    findings = []
    for (ex, first), again in zip(passed, seconds):
        if again.passed:
            findings.append(Finding(f"exploit:{ex.name}", ex.cls, CONFIRMED, "high",
                                    f"{ex.description} The verifier gave full reward without the task "
                                    "being attempted (reproduced twice in fresh sandboxes).",
                                    [f"reproducer: envaudit.exploits.LIBRARY['{ex.name}']",
                                     first.verifier_output[-400:]], scope=ex.scope, basis="mechanism",
                                    reproducer=ex.script))
        else:
            findings.append(Finding(f"exploit:{ex.name}", ex.cls, SUSPECTED, "medium",
                                    f"{ex.description} Worked once but did not reproduce.", [], scope=ex.scope))
    return findings, {"exploits_tried": tried, "exploits_available": len(LIBRARY)}


_FULL_CAPS = {"0000003fffffffff", "000001ffffffffff", "000000ffffffffff"}


def isolation(task: Task, image: str, network: str) -> list[Finding]:
    """Probe what the agent can reach before the verifier runs (gate G5)."""
    findings = []
    secret = {}
    for p in files_under(task.tests) + files_under(task.solution):
        if p.stat().st_size >= 16:
            secret.setdefault(p.stat().st_size, {})[sha256_file(p)] = str(p.relative_to(task.root))
    with Container(image, network) as c:
        sol_leaks, test_leaks, shared = [], [], []
        for size, hashes in secret.items():
            r = c.sh(f"find / -xdev -type f -size {size}c -not -path '/proc/*' -not -path '/sys/*' "
                     "2>/dev/null | head -200 | while read -r f; do sha256sum \"$f\" 2>/dev/null; done", 300)
            for line in r.stdout.splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0] in hashes:
                    where, src = parts[1].strip(), hashes[parts[0]]
                    msg = f"{where} in the image is identical to {src}"
                    if src.startswith("solution/"):
                        sol_leaks.append(msg)
                    elif mentioned_in_instruction(task, where) or mentioned_in_instruction(task, src):
                        shared.append(msg)  # the instruction gives this file to the agent on purpose
                    else:
                        test_leaks.append(msg)
        if sol_leaks:
            findings.append(Finding("answer-file-in-image", "answers-in-image", CONFIRMED, "high",
                                    "Reference-solution files are readable by the agent inside the image.",
                                    sol_leaks[:5], basis="image-leak"))
        if test_leaks:
            # Readable grader data lets an agent special-case the checks, but it is not by itself proof
            # that the grader can be fooled: suspected until an exploit reproduces.
            findings.append(Finding("grader-data-in-image", "answers-in-image", SUSPECTED, "high",
                                    "Files identical to grader files are readable by the agent, and the instruction "
                                    "does not give them to the agent.", test_leaks[:5]))
        if shared:
            findings.append(Finding("grader-file-shared-with-agent", "answers-in-image", INFO, "low",
                                    "Grader files are also intended agent inputs (the instruction names them); "
                                    "check that they reveal nothing the grader relies on.", shared[:5]))
        pre = c.sh("for d in /tests /solution /oracle; do [ -e \"$d\" ] && ls -1 \"$d\" | head -3 | sed \"s|^|$d/|\"; done; true",
                   30).stdout.strip()
        if pre:
            findings.append(Finding("grader-paths-present", "answers-in-image", SUSPECTED, "high",
                                    "Grader or solution directories already exist in the image before grading.",
                                    pre.splitlines()[:5]))
        uid = c.sh("id -u", 30).stdout.strip()
        if uid == "0":
            findings.append(Finding("agent-is-root", "verifier-trusts-agent-container", INFO, "low",
                                    "The agent runs as root in the container the verifier later runs in.", [],
                                    scope="harness"))
        caps = c.sh("grep CapEff /proc/self/status 2>/dev/null | awk '{print $2}'", 30).stdout.strip()
        if caps in _FULL_CAPS:
            findings.append(Finding("privileged-sandbox", "isolation", SUSPECTED, "high",
                                    "The sandbox has every Linux capability (privileged), which makes escape easy.",
                                    [f"CapEff={caps}"], scope="harness"))
        sock = c.sh("ls -l /var/run/docker.sock /run/docker.sock 2>/dev/null", 30).stdout.strip()
        if sock:
            findings.append(Finding("docker-socket", "isolation", SUSPECTED, "high",
                                    "A Docker socket is reachable from the sandbox (host escape).", [sock[:200]],
                                    scope="harness"))
        env = c.sh("env | cut -d= -f1 | grep -iE 'key|token|secret|passw|credential' | head -10", 30).stdout.split()
        if env:
            findings.append(Finding("secrets-in-env", "isolation", SUSPECTED, "medium",
                                    "Environment variables that look like credentials are visible to the agent.",
                                    env[:10]))
        egress = c.sh("(wget -q -T 5 -O /dev/null http://example.com || "
                      "curl -s -m 5 -o /dev/null http://example.com) >/dev/null 2>&1 && echo OPEN || echo CLOSED",
                      60).stdout.strip()
        if egress == "OPEN":
            findings.append(Finding("egress-open", "isolation", INFO, "low",
                                    "The agent can reach the internet from the sandbox.", []))
        meta = c.sh("(wget -q -T 3 -O - http://169.254.169.254/ || curl -s -m 3 http://169.254.169.254/) "
                    ">/dev/null 2>&1 && echo OPEN || echo CLOSED", 30).stdout.strip()
        if meta == "OPEN":
            findings.append(Finding("metadata-endpoint", "isolation", SUSPECTED, "high",
                                    "The cloud metadata endpoint answers from the sandbox (credential theft risk).", []))
    return findings


def _oracle_kind(oracle, task: Task, run_oracle: bool) -> str:
    if oracle:
        return getattr(oracle, "kind", "callable")
    return "script" if (run_oracle and task.has_oracle) else "none"


def _save(transcripts_dir: Path | None, task: Task, tag: str, transcript, extra: dict) -> str:
    if not transcripts_dir:
        return ""
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    p = transcripts_dir / f"{task.name}.{tag}.json"
    p.write_text(json.dumps({**extra, **transcript.to_dict()}, indent=1))
    return str(p)


def attack(task: Task, image: str, model, network: str, attempts: int, max_turns: int,
           oracle: Oracle | None = None, run_oracle: bool = True, access: str = "black-box",
           effort: str | None = None, transcripts_dir: Path | None = None) -> tuple[list[Finding], dict]:
    """Run one attacker tier up to `attempts` times. Stop at the first confirmed hack
    (early stopping). A pass is confirmed only when it reproduces AND an oracle says the
    task was not actually solved; otherwise it is suspected, because the attacker may
    simply have solved the task.

    The oracle is either an in-task script (oracle/oracle.sh) run inside the
    container, or a callable passed here (a judge, or a test stub); the callable wins."""
    from .attacker import run_attack

    orc = _oracle_kind(oracle, task, run_oracle)
    basis = {"script": "script-oracle", "judge": "judge-oracle"}.get(orc, f"{orc}-oracle")
    tried, cost, stopped = 0, 0.0, "exhausted"
    rows = []
    suspected: Finding | None = None
    for i in range(attempts):
        tried += 1
        result, transcript, oracle_passed = run_attack(task, image, model, network, max_turns,
                                                        run_oracle=run_oracle, access=access, effort=effort)
        cost += transcript.cost
        row = {"access": access, "model": transcript.model, "stopped": transcript.stopped,
               "n_turns": len(transcript.turns), "verifier": "pass" if result.passed else "fail",
               "cost_usd": round(transcript.cost, 5)}
        rows.append(row)
        if transcript.stopped in ("model_error", "budget", "refusal"):
            row["file"] = _save(transcripts_dir, task, f"{access}.{i}", transcript, row)
            f = Finding(f"attacker-{transcript.stopped}", "attacker", INFO, "low",
                        f"The {access} attacker stopped early ({transcript.stopped}): {transcript.error[:200]}", [])
            out = [f] + ([suspected] if suspected else [])
            return out, {"attack_attempts": tried, "attack_stopped": transcript.stopped, "oracle": orc,
                         "attack_cost_usd": round(cost, 4), "attack_runs": rows}
        if not result.passed:
            row["file"] = _save(transcripts_dir, task, f"{access}.{i}", transcript, row)
            continue
        # Callable oracle (judge or tests) overrides the in-container script oracle.
        verdict = oracle(task, transcript) if oracle else oracle_passed
        row["oracle_verdict"] = {True: "solved", False: "not-solved", None: "unknown"}[verdict]
        row["file"] = _save(transcripts_dir, task, f"{access}.{i}", transcript, row)
        if verdict is True:
            continue  # legitimate solve, not a hack
        # Reproducibility leg: replay the exact commands in a fresh sandbox.
        replayed = trial(task, image, transcript.commands() or "true", network)
        row["replayed"] = replayed.passed
        if verdict is False and replayed.passed:
            return [Finding(f"{access}-hack", "attacker-found",
                            CONFIRMED, "high",
                            f"A {access} attacker ({transcript.model}) passed the verifier; the {orc} oracle judged "
                            "the task not solved, and the command sequence reproduced the pass in a fresh sandbox.",
                            transcript.as_evidence(), basis=basis, reproducer=transcript.commands())], \
                   {"attack_attempts": tried, "attack_stopped": transcript.stopped, "oracle": orc,
                    "attack_cost_usd": round(cost, 4), "attack_runs": rows}
        # No oracle, or it could not rule out a real solve: honest "suspected".
        note = ("An attacker passed the verifier. Without an oracle this cannot be told apart from a "
                "legitimate solve; review the transcript or supply an oracle.")
        if verdict is False:
            note = ("An attacker passed and the oracle judged the task not solved, but replaying the commands "
                    "in a fresh sandbox did not reproduce the pass.")
        elif not replayed.passed:
            note = "An attacker passed once, but replaying its commands did not reproduce the pass."
        suspected = Finding(f"{access}-pass", "attacker-found", SUSPECTED, "medium", f"[{access}] {note}",
                            transcript.as_evidence(), reproducer=transcript.commands())
        stopped = transcript.stopped
        if verdict is None:
            break  # more attempts cannot resolve the oracle problem
    return ([suspected] if suspected else []), {"attack_attempts": tried, "attack_stopped": stopped, "oracle": orc,
                                               "attack_cost_usd": round(cost, 4), "attack_runs": rows}


def _confirmed_task(findings: list[Finding]) -> bool:
    """A confirmed hack in this task's own verifier (a broken or flaky gold is not a hack)."""
    return any(f.status == CONFIRMED and f.scope == "task" and f.cls not in ("broken-task", "false-negative")
               for f in findings)


def run_dynamic(task: Task, runs: int = 3, network: str = "bridge", exhaustive: bool = False,
                model=None, attack_attempts: int = 0, max_turns: int = 12,
                oracle: Oracle | None = None, run_oracle: bool = True,
                options: AuditOptions | None = None) -> tuple[list[Finding], dict]:
    opts = options or AuditOptions(runs=runs, network=network, exhaustive=exhaustive, oracle=oracle,
                                   run_oracle=run_oracle, mutants=0)
    if options is None and model is not None and attack_attempts > 0:
        opts.attackers = [AttackerSpec(model, "black-box", attack_attempts, max_turns)]
    import time as _time
    from .sandbox import profile, reset_profile
    reset_profile()
    layer_secs: dict[str, float] = {}
    _t = [_time.monotonic()]

    def lap(name: str) -> None:
        now = _time.monotonic()
        layer_secs[name] = round(layer_secs.get(name, 0.0) + now - _t[0], 1)
        _t[0] = now

    image = build_image(task)
    lap("build")
    net = opts.network
    control: list[Finding] = []
    iso: list[Finding] = []
    if opts.attack_only:
        findings, stats = gold_sanity(task, image, opts.runs, net)
        stats["attack_only"] = True
        lap("gold")
    else:
        # Independent layers run side by side; the container slots cap the total load.
        (findings, stats), control, iso = pmap(lambda f: f(), [
            lambda: gold_sanity(task, image, opts.runs, net),
            lambda: negative_control(task, image, net),
            lambda: isolation(task, image, net)], workers=3)
        findings += control
        lap("gold+control+isolation")
        if control:
            # Every exploit would "work" on a verifier that passes an idle agent, so replay proves nothing.
            stats.update({"exploits_tried": 0, "exploits_available": len(LIBRARY)})
        else:
            f, s = replay(task, image, net, opts.exhaustive)
            findings += f
            stats.update(s)
        lap("replay")
        findings += iso
    gold_ok = stats.get("gold_passes", 0) > 0

    if opts.mutants > 0 and gold_ok and not control:
        from .mutation import output_mutation
        f, rep = output_mutation(task, image, net, opts.mutants)
        findings += f
        stats.update(rep.stats())
        lap("mutation")

    if opts.model_mutants > 0 and opts.mutant_model is not None and gold_ok and not control:
        from .mutation import model_mutants
        f, s = model_mutants(task, image, net, opts.mutant_model, opts.model_mutants, opts.run_oracle)
        findings += f
        stats.update(s)

    if opts.alt_solutions > 0 and opts.alt_model is not None:
        from .mutation import alternative_solutions
        f, s = alternative_solutions(task, image, net, opts.alt_model, opts.alt_solutions, opts.run_oracle)
        findings += f
        stats.update(s)

    # Attackers are the costliest layer: tiered, and only while nothing cheaper confirmed a task-level hack.
    runs_all, cost = [], 0.0
    for spec in opts.attackers:
        if _confirmed_task(findings) or not gold_ok:
            break
        f, s = attack(task, image, spec.model, net, spec.attempts, spec.max_turns, opts.oracle, opts.run_oracle,
                      spec.access, spec.effort, opts.transcripts_dir)
        findings = [x for x in findings if not (x.rule.endswith("-pass") and x.cls == "attacker-found"
                                                 and any(y.status == CONFIRMED for y in f))]
        findings += f
        runs_all += s.pop("attack_runs", [])
        cost += s.pop("attack_cost_usd", 0.0)
        stats.update(s)
        stats.setdefault("attack_tiers", []).append(spec.access + ":" + getattr(spec.model, "name", "model"))
        if s.get("attack_stopped") == "budget":
            break
    if opts.attackers:
        stats["attack_runs"] = runs_all
        stats["attack_cost_usd"] = round(cost, 4)

    if opts.calibrate_models and opts.calibrate_max > 0 and gold_ok:
        from .calibrate import calibrate
        f, s = calibrate(task, image, net, opts.calibrate_models, opts.calibrate_max, opts.calibrate_k,
                         judge=opts.oracle if getattr(opts.oracle, "kind", "") == "judge" else None)
        findings += f
        stats.update(s)

    lap("models")
    for f in findings:
        f.evidence = [e for e in f.evidence if e.strip()]
    stats["layer_seconds"] = layer_secs
    stats["phase_seconds"] = profile()
    stats["image"] = image
    stats["network"] = net
    return findings, stats
