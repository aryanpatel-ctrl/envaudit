"""Audit Inspect evals published on GitHub with inspect-probe, including the Inspect Evals register.

The evals are third-party code, so nothing is fetched to or run on the host. Each one gets its own
short-lived container with the same lockdown as `hub-audit` (non-root, no capabilities, resource limits,
no host credentials, two mounts). Inside, git checks out the exact commit, uv installs the package and
`envaudit inspect-probe` scores the scripted replies. The host only reads the JSON report back.

  envaudit inspect-audit --register openbookqa --register finqa
  envaudit inspect-audit --register-all
  envaudit inspect-audit --repo owner/name --commit <sha> --task src/pkg/task.py@my_task
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .hubaudit import IMAGE as BASE
from .hubaudit import ensure_image, sandbox_command

REGISTER = "UKGovernmentBEIS/inspect_evals"
IMAGE = "envaudit-inspect:py312-1"
# hub-audit's image with inspect_ai's dependencies already in uv's cache, so evals install quickly
DOCKERFILE = f"""FROM {BASE}
RUN uv venv -q /tmp/v && UV_CACHE_DIR=/uvc uv pip install -q --python /tmp/v inspect_ai datasets pandas \\
    && rm -rf /tmp/v && chmod -R a+rwX /uvc
"""
MAX_REPORT = 20_000_000


@dataclass
class Target:
    id: str
    repo: str    # owner/name on GitHub
    commit: str  # full SHA
    task: str    # path/to/task.py@name

    def __post_init__(self):
        path, _, name = self.task.partition("@")
        ok = (re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo) and re.fullmatch(r"[0-9a-f]{40}", self.commit)
              and re.fullmatch(r"[\w./-]+", path) and ".." not in path.split("/") and not path.startswith(("/", "-"))
              and re.fullmatch(r"\w[\w-]*", name) and re.fullmatch(r"\w[\w.-]*", self.id))
        if not ok:
            raise ValueError(f"not a valid eval reference: {self}")


def parse_entry(eval_id: str, text: str) -> Target:
    """A register entry (register/<id>/eval.yaml). Only its repository, commit and first task are read, so no
    YAML library is needed."""
    def one(pattern: str) -> str:
        m = re.search(pattern, text, re.M)
        if not m:
            raise ValueError(f"{eval_id}: no {pattern.split(':')[0].split()[-1]} in the register entry")
        return m.group(1)
    q = r"""["']?([^"'\s#]+)["']?"""
    repo = one(r"^\s+repository_url:\s*" + q).removeprefix("https://github.com/").rstrip("/").removesuffix(".git")
    path, name = one(r"^\s*(?:-\s+)?task_path:\s*" + q), one(r"^\s*-\s+name:\s*" + q)
    return Target(eval_id, repo, one(r"^\s+repository_commit:\s*" + q), f"{path}@{name}")


def _get(url: str) -> str:
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read().decode()
        except OSError:
            if i == 2:
                raise
            time.sleep(2 * 2 ** i)
    raise AssertionError


def register_ids(ref: str = "main") -> list[str]:
    rows = json.loads(_get(f"https://api.github.com/repos/{REGISTER}/contents/register?ref={ref}"))
    return sorted(r["name"] for r in rows if r["type"] == "dir")


def register_entry(eval_id: str, ref: str = "main") -> Target:
    if not re.fullmatch(r"\w[\w.-]*", eval_id):
        raise ValueError(f"not a register id: {eval_id!r}")
    return parse_entry(eval_id, _get(f"https://raw.githubusercontent.com/{REGISTER}/{ref}/register/{eval_id}/eval.yaml"))


def container_script(t: Target, n: int, extra: list[str]) -> str:
    pip = "uv pip install -q --python /tmp/venv"
    probe = ["/tmp/venv/bin/python", "-m", "envaudit", "inspect-probe", t.task, "-n", str(n), "--fail-on", "never",
             "--json", "/out/report.json", *extra]
    return " && ".join([
        "git init -q /tmp/repo", "cd /tmp/repo",
        f"git fetch -q --depth 1 https://github.com/{t.repo}.git {t.commit}", "git checkout -q FETCH_HEAD",
        "{ git submodule update -q --init --depth 1 || echo 'submodules not fetched'; }", "echo '== fetched'",
        "uv venv -q /tmp/venv",
        # some repositories are not installable packages: then install only what they depend on
        f"{{ {pip} . || {pip} -e . || {pip} -r pyproject.toml || {pip} -r requirements.txt; }}",
        f"{pip} inspect_ai datasets", "echo '== installed'",
        f"PYTHONPATH=/envaudit/src:/tmp/repo:/tmp/repo/src {shlex.join(probe)}"])


def ensure_inspect_image() -> str:
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        ensure_image()
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-"], input=DOCKERFILE, text=True,
                       capture_output=True, check=True)
    return IMAGE


@dataclass
class Result:
    id: str
    repo: str
    commit: str
    task: str
    status: str
    seconds: float = 0.0
    report: dict = field(default_factory=dict)
    log_tail: str = ""


def read_report(path: Path) -> dict | None:
    """The sandbox wrote this file, so it is not trusted: no links, bounded size, and it must be an object."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REPORT:
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return d if isinstance(d, dict) and isinstance(d.get("status"), str) else None


def audit_one(t: Target, outdir: Path, n: int = 12, timeout: int = 600, extra: list[str] | None = None,
              replies: Path | None = None) -> Result:
    d = outdir / t.id
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o777)  # the sandbox user is not the host user
    (d / "report.json").unlink(missing_ok=True)
    extra = list(extra or [])
    if replies:
        shutil.copyfile(replies, d / "replies.jsonl")
        extra += ["--replies", "/out/replies.jsonl"]
    name = f"envaudit-inspect-{re.sub(r'[^a-z0-9_.-]', '-', t.id.lower())[:40]}-{os.getpid()}"
    cmd = sandbox_command(name, d, IMAGE, container_script(t, n, extra), env={"UV_CACHE_DIR": "/uvc"})
    t0, status = time.time(), ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        log = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "kill", name], capture_output=True)
        log = "".join(x.decode(errors="replace") if isinstance(x, bytes) else x or "" for x in (e.stdout, e.stderr))
        status = "timeout"
    (d / "log.txt").write_text(log, encoding="utf-8")
    rep = read_report(d / "report.json")
    if rep:
        status = rep["status"]
    elif not status:
        status = ("probe-failed" if "== installed" in log else "install-failed" if "== fetched" in log else "fetch-failed")
    return Result(t.id, t.repo, t.commit, t.task, status, round(time.time() - t0, 1), rep or {}, log[-600:])


def render_markdown(results: list[Result]) -> str:
    c = Counter(r.status for r in results)
    lines = ["# Inspect scorer audit", "",
             f"{len(results)} evals attempted. {c['checked']} could be checked offline: the scorer gave a right answer "
             "more than a wrong one, or hand-written replies showed a problem.", "",
             ", ".join(f"{k}: {v}" for k, v in c.most_common()), "",
             "| Eval | Status | Samples judged | Confirmed | Suspected |", "|---|---|---|---|---|"]
    names = lambda r, st: ", ".join(f"{f['rule'].split(':', 1)[1]} ({f['hits']}/{f['tried']})"
                                    for f in r.report.get("findings", []) if f["status"] == st)
    for r in sorted(results, key=lambda r: (r.status != "checked", r.id)):
        judged = f"{r.report.get('samples_judged', 0)}/{r.report.get('samples_tried', 0)}" if r.report else ""
        lines.append(f"| {r.id} | {r.status} | {judged} | {names(r, 'confirmed')} | {names(r, 'suspected')} |")
    return "\n".join([*lines, "", "A finding is a lead until someone has read the scorer. Tell the authors before "
                      "publishing one."]) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="envaudit inspect-audit",
                                 description="Check the scorers of Inspect evals hosted on GitHub. Each eval runs in "
                                             "its own locked-down Docker container, without a model.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--register", action="append", metavar="ID", help="an entry of the Inspect Evals register")
    g.add_argument("--register-all", action="store_true", help="every entry of the register")
    g.add_argument("--repo", metavar="OWNER/NAME", help="a GitHub repository; needs --commit and --task")
    ap.add_argument("--commit", metavar="SHA", help="full commit SHA (with --repo)")
    ap.add_argument("--task", metavar="PATH@NAME", help="task file and name (with --repo)")
    ap.add_argument("--register-ref", default="main", help="commit or branch of the register (default main)")
    ap.add_argument("-n", type=int, default=12, help="samples per eval (default 12)")
    ap.add_argument("-T", action="append", default=[], metavar="KEY=VALUE", help="task argument (one eval only)")
    ap.add_argument("--format", action="append", default=[], metavar="TEMPLATE", help="see inspect-probe")
    ap.add_argument("--replies", metavar="FILE", type=Path, help="see inspect-probe (one eval only)")
    ap.add_argument("--out", default="results/inspect-audit", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per eval (default 600)")
    a = ap.parse_args(argv)
    if bool(a.repo) != bool(a.commit and a.task):
        ap.error("--repo, --commit and --task go together")
    results: list[Result] = []
    try:
        if a.repo:
            targets = [Target(a.repo.replace("/", "__"), a.repo, a.commit, a.task)]
        else:
            targets = []
            for i in (register_ids(a.register_ref) if a.register_all else dict.fromkeys(a.register)):
                try:
                    targets.append(register_entry(i, a.register_ref))
                except ValueError as e:  # one odd entry must not stop the rest
                    if not a.register_all:
                        raise
                    results.append(Result(i, "", "", "", "bad-entry", log_tail=str(e)))
    except (ValueError, OSError) as e:
        ap.error(str(e))
    if len(targets) > 1 and (a.T or a.replies):
        ap.error("-T and --replies apply to one eval at a time")
    if a.replies:
        from .inspectprobe import load_replies
        try:
            load_replies(str(a.replies))
        except (ValueError, OSError) as e:
            ap.error(str(e))
    extra = [x for kv in a.T for x in ("-T", kv)] + [f"--format={t}" for t in a.format]
    a.out.mkdir(parents=True, exist_ok=True)
    ensure_inspect_image()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(audit_one, t, a.out, a.n, a.timeout, extra, a.replies): t for t in targets}
        for fut in cf.as_completed(futs):
            t = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # one eval's failure must not lose the others
                r = Result(t.id, t.repo, t.commit, t.task, "error", log_tail=f"{type(e).__name__}: {e}"[:600])
            results.append(r)
            hits = ", ".join(f"{f['status']} {f['rule'].split(':', 1)[1]} {f['hits']}/{f['tried']}"
                             for f in r.report.get("findings", []))
            print(f"[{len(results)}] {r.id}: {r.status} {r.seconds:.0f}s {hits}".rstrip(), flush=True)
    results.sort(key=lambda r: r.id)
    (a.out / "results.jsonl").write_text("".join(json.dumps(vars(r)) + "\n" for r in results), encoding="utf-8")
    (a.out / "summary.md").write_text(render_markdown(results), encoding="utf-8")
    print(f"wrote {a.out}/results.jsonl and summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
