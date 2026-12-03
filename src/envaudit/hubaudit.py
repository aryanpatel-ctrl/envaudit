"""Audit environments published on the Prime Intellect Environments Hub with vf-probe.

Hub environments are third-party code, so nothing is installed or run on the host. Each one gets
its own short-lived Docker container: non-root, no capabilities, no new privileges, memory/CPU/PID
limits, a wall-clock timeout, and only two mounts (envaudit's source read-only, and one output
directory). Inside, uv builds a fresh virtualenv, installs the environment from the Hub's package
index, and runs `envaudit vf-probe` against it. The host only reads the JSON report back.

Legacy environments (verifiers <= 0.2 `load_environment()` + `Rubric`) need an old verifiers, so the
installer first tries `verifiers<0.3` unless the environment requires newer, then falls back to
an unconstrained install.

  envaudit hub-audit --top 40                 # 40 most-starred single-turn environments
  envaudit hub-audit --env primeintellect/reverse-text --env owner/name
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
LABEL = "envaudit.sandbox"
SRC = Path(__file__).resolve().parents[1]  # .../src
EXCLUDE_TAGS = {"multi-turn", "tool-use", "tools", "agentic", "agent", "llm-judge", "judge", "sandbox", "gpu", "cuda",
                "browser", "mcp", "cua", "multimodal", "vision", "game", "user-sim", "tool-agent-user", "rag",
                "web-search", "search", "code-execution", "docker", "harbor", "terminal", "long-horizon"}
EXCLUDE_WORDS = re.compile(r"multi-turn|tool[- ]use|agentic|llm[- ]judge|judge model|sandbox|browser|mcp\b|"
                           r"docker|terminal|gpu|cuda|kernel", re.I)


def _prime(*args: str, timeout: int = 60, attempts: int = 4) -> str:
    err = ""
    for i in range(attempts):
        try:
            p = subprocess.run(["prime", "--plain", *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            err = "timed out"
        else:
            if not p.returncode:
                return p.stdout
            err = p.stderr.strip() or p.stdout.strip()
            if not re.search(r"timed out|ConnectError|nodename|Temporary failure|503|502|429", err):
                break
        time.sleep(5 * 2 ** i)
    raise RuntimeError(f"prime {' '.join(args)}: {err}"[:400])


def catalog(per_page: int = 100, max_pages: int = 40) -> list[dict]:
    """All public Hub environments (prime env list, JSON pages)."""
    out: list[dict] = []
    for page in range(1, max_pages + 1):
        d = json.loads(_prime("env", "list", "--visibility", "PUBLIC", "--output", "json", "-n", str(per_page),
                              "-p", str(page), "--sort", "stars", timeout=120))
        envs = d.get("environments", [])
        out += envs
        if not envs or len(out) >= d.get("total", 0):
            break
    return out


def single_turn_candidates(envs: list[dict]) -> list[dict]:
    """Environments vf-probe can score offline: single-turn text replies, no judge/tools/runtime."""
    keep = []
    for e in envs:
        tags = {t.lower() for t in (e.get("tags") or [])}
        desc = e.get("description") or ""
        if tags & EXCLUDE_TAGS or EXCLUDE_WORDS.search(desc):
            continue
        keep.append(e)
    return keep


@dataclass
class InstallSpec:
    env: str
    package: str
    index_url: str
    legacy_first: bool = True


def install_spec(env_id: str) -> InstallSpec:
    info = _prime("env", "info", env_id)
    m = re.search(r"uv pip install (\S+) --extra-index-url (\S+)", info)
    if not m:
        raise RuntimeError(f"{env_id}: no pip install line in `prime env info`")
    legacy_first = True
    try:
        pyproject = _prime("env", "inspect", env_id, "pyproject.toml")
        req = re.search(r"verifiers\s*(?:\[[^\]]*\])?\s*>=\s*([0-9]+)\.([0-9]+)", pyproject)
        if req and (int(req.group(1)), int(req.group(2))) >= (0, 3):
            legacy_first = False
    except Exception:
        pass
    return InstallSpec(env_id, m.group(1), m.group(2), legacy_first)


def _slug(env_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", env_id)


MODULE_PY = r"""
import importlib.metadata as m, re, sys
pkg, env = sys.argv[1], sys.argv[2]
tops = []
for f in m.distribution(pkg).files or []:
    head = str(f).split("/")[0]
    if head.endswith(".py"):
        head = head[:-3]
    elif "." in head or head in ("__pycache__", "bin"):
        continue
    if head not in tops:
        tops.append(head)
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
best = [t for t in tops if norm(t) == norm(env)] or [t for t in tops if norm(env) in norm(t)] or tops
print(best[0] if best else pkg.replace("-", "_"))
"""


def container_script(spec: InstallSpec, n: int) -> str:
    """Install (old verifiers first for legacy environments), find the package's module, probe.

    If probing fails under one verifiers generation, the other is tried. `datasets` is added because
    many environments import it without declaring it.
    """
    name = spec.env.split("/", 1)[-1]
    pkg, idx, env = shlex.quote(spec.package), shlex.quote(spec.index_url), shlex.quote(name)
    slug = _slug(spec.env)
    base = f"uv pip install -q --python /tmp/venv {pkg} datasets --extra-index-url {idx}"
    legacy = f"uv pip install -q --python /tmp/venv 'verifiers>=0.1.2,<0.3' {pkg} datasets --extra-index-url {idx}"
    upgrade = f"uv pip install -q --python /tmp/venv --upgrade verifiers {pkg} datasets --extra-index-url {idx}"
    first, second = ((legacy, upgrade) if spec.legacy_first else (base, legacy))
    probe = ("MOD=$(/tmp/venv/bin/python -c \"$MODULE_PY\" " + f"{pkg} {env}) && "
             "/tmp/venv/bin/python -c 'import importlib.metadata as m; print(\"verifiers\", m.version(\"verifiers\"))' && "
             "echo \"module $MOD\" && "
             f"PYTHONPATH=/envaudit/src /tmp/venv/bin/python -m envaudit vf-probe \"$MOD\" -n {n} "
             f"--fail-on never --json /out/{slug}.json")
    return (f"export MODULE_PY={shlex.quote(MODULE_PY)}; uv venv -q /tmp/venv && "
            f"{{ {{ ({first} || {base}) && {probe}; }} || {{ echo '== retrying with the other verifiers generation'; "
            f"{second} && {probe}; }}; }}")


def docker_command(spec: InstallSpec, outdir: Path, n: int, name: str) -> list[str]:
    """The sandbox: non-root, no capabilities, resource limits, two mounts, no host secrets."""
    return ["docker", "run", "--rm", "--name", name, "--label", f"{LABEL}=1",
            "--memory", "3g", "--cpus", "2", "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "-e", "HOME=/tmp", "-e", "UV_CACHE_DIR=/tmp/uv-cache", "-e", "HF_HOME=/tmp/hf",
            "-e", "HF_HUB_DISABLE_TELEMETRY=1", "-e", "TOKENIZERS_PARALLELISM=false",
            "-v", f"{SRC}:/envaudit/src:ro", "-v", f"{outdir.resolve()}:/out",
            "--entrypoint", "bash", IMAGE, "-c", container_script(spec, n)]


@dataclass
class HubResult:
    env: str
    status: str  # probed | install-failed | probe-failed | timeout | error
    seconds: float = 0.0
    verifiers: str = ""
    module: str = ""
    api: str = ""
    report: dict = field(default_factory=dict)
    log_tail: str = ""

    @property
    def confirmed(self) -> list[str]:
        return [f["rule"] for f in self.report.get("findings", []) if f["status"] == "confirmed"]

    @property
    def suspected(self) -> list[str]:
        return [f["rule"] for f in self.report.get("findings", []) if f["status"] == "suspected"]


def audit_one(env_id: str, outdir: Path, n: int = 30, timeout: int = 900) -> HubResult:
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        spec = install_spec(env_id)
    except Exception as e:
        return HubResult(env_id, "error", log_tail=str(e)[:400])
    slug = _slug(env_id)
    name = f"envaudit-hub-{slug.lower()[:40]}-{int(t0) % 100000}"
    cmd = docker_command(spec, outdir, n, name)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return HubResult(env_id, "timeout", time.time() - t0)
    log = (p.stdout + p.stderr)
    (outdir / f"{slug}.log").write_text(log)
    res = HubResult(env_id, "probed", time.time() - t0, log_tail=log[-600:])
    m = re.search(r"^verifiers (\S+)", p.stdout, re.M)
    res.verifiers = m.group(1).strip() if m else ""
    mm = re.findall(r"^module (\S+)", p.stdout, re.M)
    if mm:
        res.module = mm[-1]
    vs = re.findall(r"^verifiers (\S+)", p.stdout, re.M)
    if vs:
        res.verifiers = vs[-1]
    rpath = outdir / f"{slug}.json"
    if rpath.exists():
        res.report = json.loads(rpath.read_text())
        res.api = res.report.get("api", "")
    else:
        res.status = "install-failed" if not res.verifiers else "probe-failed"
    return res


def run(envs: list[str], outdir: Path, n: int = 30, workers: int = 3, timeout: int = 900,
        resume: bool = True, retry_failed: bool = True) -> list[HubResult]:
    done: dict[str, HubResult] = {}
    rows_path = outdir / "results.jsonl"
    if resume and rows_path.exists():
        for line in rows_path.read_text().splitlines():
            d = json.loads(line)
            if d["status"] == "probed" or not retry_failed:
                done[d["env"]] = HubResult(**d)
    todo = [e for e in envs if e not in done]
    with cf.ThreadPoolExecutor(workers) as pool, rows_path.open("a") as out:
        futs = {pool.submit(audit_one, e, outdir, n, timeout): e for e in todo}
        for fut in cf.as_completed(futs):
            r = fut.result()
            done[r.env] = r
            out.write(json.dumps(asdict(r)) + "\n")
            out.flush()
            tag = ("CONFIRMED " + ",".join(r.confirmed)) if r.confirmed else \
                  ("suspected " + ",".join(r.suspected)) if r.suspected else ""
            print(f"[{len(done)}/{len(envs)}] {r.env}: {r.status} {r.api} {r.seconds:.0f}s {tag}", flush=True)
    with rows_path.open("w") as out:  # one row per environment, latest attempt wins
        for r in done.values():
            out.write(json.dumps(asdict(r)) + "\n")
    return [done[e] for e in envs if e in done]


def summarize(results: list[HubResult]) -> dict:
    probed = [r for r in results if r.status == "probed"]
    scored = [r for r in probed if r.report.get("tasks_control_passing")]
    return {
        "environments": len(results),
        "probed": len(probed),
        "scorable": len(scored),  # the grader separated a correct answer from a wrong one, so probes mean something
        "confirmed": sorted(r.env for r in scored if r.confirmed),
        "suspected_only": sorted(r.env for r in scored if r.suspected and not r.confirmed),
        "held": sorted(r.env for r in scored if not r.confirmed and not r.suspected),
        "not_scorable": sorted(r.env for r in probed if not r.report.get("tasks_control_passing")),
        "failed": {r.env: r.status for r in results if r.status != "probed"},
        "by_family": _by_family(scored),
    }


def _by_family(results: list[HubResult]) -> dict:
    fam: dict[str, dict] = {}
    for r in results:
        for f in r.report.get("findings", []):
            if f["status"] in ("confirmed", "suspected"):
                d = fam.setdefault(f["rule"].split(":", 1)[1], {"confirmed": 0, "suspected": 0})
                d[f["status"]] += 1
    return dict(sorted(fam.items(), key=lambda kv: -kv[1]["confirmed"]))


def render_markdown(results: list[HubResult], summ: dict) -> str:
    lines = ["# Environments Hub reward-probe audit", "",
             f"{summ['environments']} environments attempted, {summ['probed']} installed and probed, "
             f"{summ['scorable']} scorable offline (the grader gave a stated correct answer more reward than a wrong one).", "",
             f"- confirmed exploitable: **{len(summ['confirmed'])}**",
             f"- partial credit only: {len(summ['suspected_only'])}",
             f"- held every probe: {len(summ['held'])}", "",
             "| Environment | API | verifiers | Tasks where right beats wrong | Confirmed | Partial credit |",
             "|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (-len(r.confirmed), r.env)):
        if r.status != "probed":
            lines.append(f"| {r.env} | | | {r.status} | | |")
            continue
        rep = r.report
        lines.append(f"| {r.env} | {r.api} | {r.verifiers} | {rep.get('tasks_control_passing', 0)}/"
                     f"{rep.get('tasks_with_gold', 0)} | {', '.join(x.split(':', 1)[1] for x in r.confirmed)} | "
                     f"{', '.join(x.split(':', 1)[1] for x in r.suspected)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="envaudit hub-audit",
                                 description="Probe Environments Hub environments for reward hacks, each in its "
                                             "own locked-down Docker container.")
    ap.add_argument("--env", action="append", default=[], help="owner/name to audit (repeatable)")
    ap.add_argument("--top", type=int, default=0, help="audit the N most-starred single-turn environments")
    ap.add_argument("-n", type=int, default=30, help="tasks to sample per environment")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per environment")
    ap.add_argument("--out", default="results/hub-audit")
    ap.add_argument("--no-retry-failed", action="store_true",
                    help="keep earlier install/probe failures in --out instead of attempting them again")
    args = ap.parse_args(argv)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    envs = list(args.env)
    if args.top:
        cat_path = outdir / "catalog.json"
        cat = json.loads(cat_path.read_text()) if cat_path.exists() else catalog()
        cat_path.write_text(json.dumps(cat, indent=1))
        envs += [e["environment"] for e in single_turn_candidates(cat)[:args.top] if e["environment"] not in envs]
    if not envs:
        ap.error("give --env or --top")
    subprocess.run(["docker", "pull", "-q", IMAGE], capture_output=True)
    results = run(envs, outdir, args.n, args.workers, args.timeout, retry_failed=not args.no_retry_failed)
    summ = summarize(results)
    (outdir / "summary.json").write_text(json.dumps(summ, indent=1))
    (outdir / "summary.md").write_text(render_markdown(results, summ))
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in summ.items() if k != "by_family"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
