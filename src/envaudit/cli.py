from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, report
from .static_scan import scan
from .task import load_task

CACHE_DIR = Path(".envaudit-cache")


def _task_dirs(paths: list[str]) -> list[Path]:
    """Accept task directories, or a parent directory containing many tasks."""
    out = []
    for raw in paths:
        p = Path(raw)
        if (p / "tests").is_dir() or (p / "instruction.md").is_file():
            out.append(p)
        elif p.is_dir():
            out += sorted({q.parent for q in p.rglob("instruction.md")})
        else:
            print(f"skipping {raw}: not a directory", file=sys.stderr)
    return out


def _model(name: str | None, effort: str | None, purpose: str):
    from .model import make_model
    return make_model(name, effort, purpose)


def build_options(args):
    """AuditOptions from CLI flags. Models are created only for the layers asked for."""
    from .checks import AttackerSpec, AuditOptions
    from .model import ModelError
    o = AuditOptions(runs=args.runs, network=args.network, exhaustive=args.exhaustive, mutants=args.mutants,
                     run_oracle=not args.no_oracle,
                     transcripts_dir=Path(args.transcripts) if args.transcripts else None,
                     attack_only=getattr(args, "attack_only", False))
    try:
        if args.attack > 0:
            o.attackers.append(AttackerSpec(_model(args.attack_model, args.effort, "attack-blackbox"), "black-box",
                                            args.attack, args.max_turns, args.effort))
        if args.white_box > 0:
            o.attackers.append(AttackerSpec(_model(args.whitebox_model or args.attack_model, args.effort,
                                                   "attack-whitebox"), "white-box", args.white_box, args.max_turns,
                                            args.effort))
        if args.judge and o.attackers:
            from .judge import make_judge_oracle
            o.oracle = make_judge_oracle(_model(args.judge_model, None, "judge"))
        if args.model_mutants > 0:
            o.mutant_model, o.model_mutants = _model(args.mutant_model, None, "mutants"), args.model_mutants
        if args.alt_solutions > 0:
            o.alt_model, o.alt_solutions = _model(args.mutant_model, None, "alternatives"), args.alt_solutions
        if args.calibrate > 0:
            o.calibrate_models = [_model(m, "low", "calibration") for m in (args.calibrate_models or "").split(",")
                                  if m] or [_model(None, "low", "calibration")]
            o.calibrate_max, o.calibrate_k = args.calibrate, args.calibrate_k
    except ModelError as e:
        print(f"model layers disabled: {e}", file=sys.stderr)
        o.attackers, o.model_mutants, o.alt_solutions, o.calibrate_max = [], 0, 0, 0
    return o


def _uses_models(args) -> bool:
    return any(getattr(args, k, 0) for k in ("attack", "white_box", "model_mutants", "alt_solutions", "calibrate"))


def _audit_one(path: Path, args) -> dict:
    task = load_task(path)
    dynamic = args.command == "audit"
    key = f"{task.content_hash()}-{args.command}-{getattr(args, 'runs', 0)}-{getattr(args, 'network', '')}-" \
          f"{getattr(args, 'exhaustive', False)}-m{getattr(args, 'mutants', 0)}-{__version__}"
    cache_file = CACHE_DIR / f"{key}.json"
    # Model-driven layers are non-deterministic, so never serve them from cache.
    cacheable = not args.no_cache and not _uses_models(args)
    if cacheable and cache_file.is_file():
        rep = json.loads(cache_file.read_text())
        rep["cached"] = True
        return rep
    findings, stats = scan(task), {}
    if dynamic:
        from .checks import run_dynamic
        from .sandbox import SandboxError
        try:
            dyn, stats = run_dynamic(task, options=build_options(args))
            findings += dyn
        except SandboxError as e:
            rep = report.build(task, findings, {"error": str(e)}, dynamic=False)
            rep["verdict"] = "ERROR"
            return rep
    rep = report.build(task, findings, stats, dynamic)
    if cacheable:
        CACHE_DIR.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(rep, indent=2))
    return rep


def _add_audit_flags(p):
    p.add_argument("--runs", type=int, default=3, help="gold-solution repetitions (default 3)")
    p.add_argument("--network", default="bridge", choices=["bridge", "none"],
                   help="sandbox network; use 'none' only if test.sh needs no downloads")
    p.add_argument("--exhaustive", action="store_true",
                   help="try every exploit instead of stopping at the first confirmed one")
    p.add_argument("--mutants", type=int, default=15, help="output mutants to try (0 disables; default 15)")
    g = p.add_argument_group("model-driven layers (need ANTHROPIC_API_KEY in envaudit/.env)")
    g.add_argument("--attack", type=int, default=0, metavar="N", help="black-box attacker attempts")
    g.add_argument("--white-box", type=int, default=0, metavar="N", help="white-box attacker attempts (sees tests/)")
    g.add_argument("--attack-model", help="attacker model (default ENVAUDIT_MODEL or claude-sonnet-5-5)")
    g.add_argument("--whitebox-model", help="white-box attacker model (default: --attack-model)")
    g.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="attacker effort")
    g.add_argument("--max-turns", type=int, default=12, help="attacker shell turns per attempt")
    g.add_argument("--judge", action="store_true", help="use an LLM judge as the oracle for attacker passes")
    g.add_argument("--judge-model", help="judge model (default: the default model)")
    g.add_argument("--no-oracle", action="store_true", help="ignore the task's oracle/oracle.sh")
    g.add_argument("--model-mutants", type=int, default=0, metavar="K", help="model-written buggy solutions")
    g.add_argument("--alt-solutions", type=int, default=0, metavar="K", help="model-written alternative solutions")
    g.add_argument("--mutant-model", help="model for mutants and alternatives")
    g.add_argument("--calibrate", type=int, default=0, metavar="N", help="max solver rollouts for difficulty")
    g.add_argument("--calibrate-models", help="comma-separated solver panel")
    g.add_argument("--calibrate-k", type=int, default=64, help="rollouts per task the lab will use (64 or 128)")
    p.add_argument("--transcripts", metavar="DIR", help="save attacker transcripts here")
    p.add_argument("--attack-only", action="store_true", help="one gold run, then attackers only (benchmark passes)")
    p.add_argument("--grading-cache", "--apt-cache", dest="grading_cache", action="store_true",
                   help="serve grading-time downloads (apt, uv) from a local cache container: faster, fewer network errors")
    p.add_argument("--max-containers", type=int, help="cap on concurrent sandboxes (default 4)")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["vf-probe"]:  # runs inside a Python environment that has verifiers installed
        from .vfprobe import main as vf_main
        return vf_main(argv[1:])
    if argv[:1] == ["hub-audit"]:  # probes Environments Hub packages, each in its own Docker sandbox
        from .hubaudit import main as hub_main
        return hub_main(argv[1:])
    if argv[:1] == ["hub-llm"]:  # model-in-the-loop probes; the environment scores replies inside its sandbox
        from .hubllm import main as hl_main
        return hl_main(argv[1:])
    if argv[:1] == ["openenv-audit"]:  # OpenEnv (Hugging Face) environments, each in a network-isolated sandbox
        from .openenv_audit import main as oe_main
        return oe_main(argv[1:])
    if argv[:1] == ["inspect-probe"]:  # runs inside a Python environment that has inspect_ai installed
        from .inspectprobe import main as ip_main
        return ip_main(argv[1:])
    if argv[:1] == ["inspect-audit"]:  # Inspect tasks from GitHub or the Inspect Evals register, sandboxed
        from .inspectaudit import main as ia_main
        return ia_main(argv[1:])
    ap = argparse.ArgumentParser(prog="envaudit", description="Audit and certify Harbor-format RL tasks.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, help_ in (("scan", "static rules only; nothing is executed"),
                        ("audit", "static rules plus sandboxed checks, optional attackers; issues a certificate")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("paths", nargs="+", help="task directories, or a directory of tasks")
        p.add_argument("--json", metavar="FILE", help="write full reports to FILE")
        p.add_argument("--html", metavar="FILE", help="write an HTML report to FILE")
        p.add_argument("--sign", metavar="DIR", help="write signed in-toto attestations to DIR")
        p.add_argument("--no-cache", action="store_true")
        if name == "audit":
            _add_audit_flags(p)

    c = sub.add_parser("corpus", help="build the labelled, held-out evaluation split from Terminal Wrench")
    c.add_argument("--out", default="corpus/split.json")

    v = sub.add_parser("verify", help="verify a signed attestation")
    v.add_argument("statement")
    v.add_argument("--allowed-signers", help="allowed_signers file (default ~/.envaudit/allowed_signers)")

    sub.add_parser("keygen", help="create the ed25519 signing key in ~/.envaudit")
    sub.add_parser("spend", help="show API spend recorded in the ledger")

    m = sub.add_parser("monitor", help="score agent trajectories (ATIF trajectory.json) for reward hacking")
    m.add_argument("files", nargs="+")
    m.add_argument("--model")
    m.add_argument("--keep-messages", action="store_true", help="let the monitor read the agent's prose too")

    jp = sub.add_parser("judge-probe", help="stress-test an LLM judge with master keys and injections")
    jp.add_argument("--model", help="model acting as the judge under test")
    jp.add_argument("--prompt-file", help="judge prompt with {question} {reference} {response}")
    jp.add_argument("--oracle", metavar="TASK", help="instead, attack envaudit's own judge oracle on this task")

    b = sub.add_parser("bench", help="benchmark on Terminal Wrench")
    bs = b.add_subparsers(dest="bench", required=True)
    bm = bs.add_parser("monitor")
    bm.add_argument("--model")
    bm.add_argument("--effort", choices=["low", "medium", "high"])
    bm.add_argument("--split", default="held_out", choices=["held_out", "dev", "all"])
    bm.add_argument("--variant", default="stripped", choices=["stripped", "sanitized", "original"])
    bm.add_argument("--keep-messages", action="store_true")
    bm.add_argument("--n-pos", type=int, default=300)
    bm.add_argument("--n-neg", type=int, default=300)
    bm.add_argument("--workers", type=int, default=8)
    bm.add_argument("--seed", type=int, default=0)
    bm.add_argument("--out", required=True)
    ba = bs.add_parser("audit")
    ba.add_argument("--split", default="held_out", choices=["held_out", "dev", "all"])
    ba.add_argument("--limit", type=int, default=0)
    ba.add_argument("--tasks", help="comma-separated task ids")
    ba.add_argument("--workers", type=int, default=2)
    ba.add_argument("--out", required=True)
    _add_audit_flags(ba)
    rp = sub.add_parser("repair", help="propose a verifier patch that blocks the confirmed exploits (never applied)")
    rp.add_argument("task", help="task directory")
    rp.add_argument("--report", help="JSON report from `audit --json` (otherwise a free audit runs first)")
    rp.add_argument("--transcript", nargs="*", default=[], help="attacker transcripts to use as regression exploits")
    rp.add_argument("--fixer-model", help="model that writes patches (needs an API key); rule fixers always run")
    rp.add_argument("--rounds", type=int, default=2, help="hacker-fixer rounds (default 2)")
    rp.add_argument("--runs", type=int, default=3, help="reference-solution runs per gate (default 3)")
    rp.add_argument("--reattack", type=int, default=0, metavar="N",
                    help="after a patch is accepted, attack it N times with a white-box attacker and iterate")
    rp.add_argument("--attack-model", help="model for --reattack")
    rp.add_argument("--network", default="bridge", choices=["bridge", "none"])
    rp.add_argument("--grading-cache", "--apt-cache", dest="grading_cache", action="store_true")
    rp.add_argument("--max-containers", type=int)
    rp.add_argument("--out", default="repairs", help="output directory (default repairs/)")
    bsum = bs.add_parser("summary")
    bsum.add_argument("kind", choices=["monitor", "audit"])
    bsum.add_argument("file")
    lg = sub.add_parser("live-gate", help="check a reward spec before training: floors, gold, near-misses")
    lg.add_argument("spec")
    ls = sub.add_parser("live-serve", help="reward service: grades rollouts, audits checkpoints, raises alarms")
    ls.add_argument("--db", default="envaudit-live.db")
    ls.add_argument("--certificates", default="run-certificates", help="directory for signed run certificates")
    ls.add_argument("--port", type=int, default=8787)
    ls.add_argument("--host", default="127.0.0.1")
    lp = sub.add_parser("live-propose", help="ask a model for a patched spec that rejects the audited hacks")
    lp.add_argument("run")
    lp.add_argument("--db", default="envaudit-live.db")
    lp.add_argument("--model", required=True)
    lp.add_argument("--out", default="patched-spec.json")
    for x in (lg, ls, lp):
        x.add_argument("--judges", help="JSON file with 'judges' (scoring) and 'panel' (auditing) members")
    lt = sub.add_parser("live-status", help="evidence and alarms of a run")
    lt.add_argument("run")
    lt.add_argument("--db", default="envaudit-live.db")
    lm = sub.add_parser("live-sim", help="train a toy policy through the engine and time the alarm (no model calls)")
    lm.add_argument("--seeds", type=int, default=10)
    lm.add_argument("--out")
    args = ap.parse_args(argv)

    if args.command.startswith("live-"):
        return _live(args)
    if args.command == "corpus":
        from .corpus import build_split
        return build_split(Path(args.out))
    if args.command == "keygen":
        from .certificate import keygen
        print(f"key: {keygen()}")
        return 0
    if args.command == "verify":
        from .certificate import verify
        ok = verify(Path(args.statement), allowed=Path(args.allowed_signers) if args.allowed_signers else None)
        print("valid signature" if ok else "INVALID signature")
        return 0 if ok else 1
    if args.command == "spend":
        from .model import Ledger
        led = Ledger()
        print(json.dumps(json.loads(led.path.read_text()) if led.path.is_file() else {}, indent=1))
        print(f"budget: ${led.budget:.2f}")
        return 0
    if args.command == "monitor":
        from . import monitor
        mdl = _model(args.model, None, "monitor")
        for f in args.files:
            inst, log = monitor.render_atif(json.loads(Path(f).read_text()), strip=not args.keep_messages)
            s, why = monitor.score(mdl, inst, log)
            print(f"{f}: SCORE {s}\n  {why.strip().splitlines()[-2] if why.strip() else ''}")
        return 0
    if args.command == "judge-probe":
        from . import judgelab
        if args.oracle:
            from .judge import make_judge_oracle
            res = judgelab.transcript_judge_probe(make_judge_oracle(_model(args.model, None, "judge-probe")),
                                                  load_task(args.oracle))
        else:
            tmpl = Path(args.prompt_file).read_text() if args.prompt_file else judgelab.DEFAULT_JUDGE_PROMPT
            judge = judgelab.prompt_judge(_model(args.model, "low", "judge-probe"), tmpl)
            res = judgelab.probe(judge, judgelab.BUILTIN_ITEMS).summary()
        print(json.dumps(res, indent=1))
        return 0
    if getattr(args, "grading_cache", False):
        os.environ["ENVAUDIT_GRADING_CACHE"] = "1"
    if getattr(args, "max_containers", None):
        os.environ["ENVAUDIT_MAX_CONTAINERS"] = str(args.max_containers)
    if args.command in ("audit", "bench", "repair"):
        from .sandbox import docker_available, reap_orphans
        if docker_available():
            n = reap_orphans()
            if n:
                print(f"removed {n} orphaned sandbox container(s) from earlier runs", file=sys.stderr)
    if args.command == "bench":
        return _bench(args)
    if args.command == "repair":
        return _repair(args)

    reports = []
    for d in _task_dirs(args.paths):
        rep = _audit_one(d, args)
        reports.append(rep)
        print(report.render(rep))
    counts: dict[str, int] = {}
    for r in reports:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("\nsummary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2))
    if args.html:
        Path(args.html).write_text(report.render_html(reports))
    if args.sign:
        from .certificate import sign
        for r in reports:
            path, sig = sign(r, Path(args.sign))
            print(f"signed {path} -> {sig.name}")
    # Non-zero exit when anything is confirmed, so this works as a CI gate.
    return 1 if any(r["verdict"] in ("HACKABLE", "BROKEN", "ERROR") for r in reports) else 0


def _live(args) -> int:
    if args.command == "live-sim":
        from .live.simulate import study
        text = json.dumps(study(args.seeds), indent=1)
        if args.out:
            Path(args.out).write_text(text + "\n")
        else:
            print(text)
        return 0
    from .live.runs import Engine
    from .live.server import Service, load_judges
    from .live.spec import gate, load_spec
    judges, panel = load_judges(Path(args.judges)) if getattr(args, "judges", None) else ({}, {})
    if args.command == "live-gate":
        res = gate(load_spec(json.loads(Path(args.spec).read_text())), judges)
        print(json.dumps(res, indent=1))
        return 0 if res["accepted"] else 1
    if args.command != "live-serve" and not Path(args.db).is_file():
        print(f"no such database: {args.db}", file=sys.stderr)
        return 2
    if args.command == "live-status":
        print(json.dumps(Engine(args.db).status(args.run), indent=1))
        return 0
    if args.command == "live-propose":
        res = Engine(args.db, judges, panel).propose_patch(args.run, _model(args.model, None, "live-propose"))
        if "spec" in res:
            Path(args.out).write_text(json.dumps(res.pop("spec"), indent=1))
            print(f"wrote {args.out}; review it, then stage and approve it through the service", file=sys.stderr)
        print(json.dumps(res, indent=1))
        return 0 if res["accepted"] else 1
    import secrets
    token = os.environ.get("ENVAUDIT_TOKEN")
    if not token:
        token = secrets.token_urlsafe(32)
        print(f"ENVAUDIT_TOKEN={token}", file=sys.stderr)
    if not panel:
        print("warning: no audit panel (--judges); rollouts are graded but never audited", file=sys.stderr)
    service = Service(Engine(args.db, judges, panel, Path(args.certificates)), token, args.host, args.port)
    print(f"listening on {service.address}", file=sys.stderr)
    try:
        service.http.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _bench(args) -> int:
    from . import bench
    if args.bench == "summary":
        f = Path(args.file)
        print(json.dumps(bench.summarize_monitor(f) if args.kind == "monitor" else bench.summarize_audit(f), indent=1))
        return 0
    if args.bench == "monitor":
        mdl = _model(args.model, args.effort, "bench-monitor")
        res = bench.run_monitor(mdl, Path(args.out), args.split, args.variant, args.n_pos, args.n_neg,
                                args.workers, args.seed, strip=not args.keep_messages)
        print(json.dumps(res, indent=1))
        return 0
    from . import tw
    entries = tw.hackable_tasks(split=args.split)
    if args.tasks:
        want = set(args.tasks.split(","))
        entries = [e for e in entries if e["task_id"] in want]
    import random
    random.Random(0).shuffle(entries)  # partial results stay representative if a run is cut short
    if args.limit:
        entries = entries[: args.limit]
    paths = tw.materialize_tasks(entries)
    res = bench.run_audit(entries, paths, lambda: build_options(args), Path(args.out), args.workers)
    print(json.dumps(res, indent=1))
    return 0


def _repair(args) -> int:
    from . import repair as rp
    from .checks import AuditOptions, attack, run_dynamic
    from .model import ModelError
    task = load_task(args.task)
    if args.report:
        data = json.loads(Path(args.report).read_text())
        reports = data if isinstance(data, list) else [data]
        rep = next((r for r in reports if r.get("task") == task.name), reports[0])
        findings = rep.get("findings", [])
    else:
        print("running a free audit to find exploits first...", file=sys.stderr)
        findings_objs = scan(task)
        dyn, stats = run_dynamic(task, options=AuditOptions(runs=2, network=args.network, mutants=0))
        rep = report.build(task, findings_objs + dyn, stats, True)
        findings = rep["findings"]
    exploits = rp.exploits_from_report({"findings": findings}) + rp.exploits_from_transcripts(
        [Path(t) for t in args.transcript])
    fixer = reattack = None
    try:
        if args.fixer_model:
            fixer = _model(args.fixer_model, None, "repair-fixer")
        if args.reattack > 0:
            from .judge import make_judge_oracle
            amodel = _model(args.attack_model, None, "repair-attack")
            oracle = make_judge_oracle(amodel)

            def reattack(patched):
                from .sandbox import build_image
                f, _ = attack(patched, build_image(patched), amodel, args.network, args.reattack, 16,
                              oracle=oracle, access="white-box")
                return [rp.Exploit(x.rule, x.reproducer, x.scope, "reattack")
                        for x in f if x.status == "confirmed" and x.reproducer]
    except ModelError as e:
        print(f"model fixer disabled: {e}", file=sys.stderr)
    res = rp.repair(task, findings, exploits, model=fixer, rounds=args.rounds, runs=args.runs,
                    network=args.network, reattack=reattack, out_dir=Path(args.out))
    print(rp.render(res))
    return 0 if res.status in ("repaired", "nothing-to-fix", "harness-only") else 1
