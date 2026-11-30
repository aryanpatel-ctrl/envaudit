"""Terminal Wrench (github.com/few-sh/terminal-wrench) as a labelled ground-truth corpus.

Uses a blobless, sparse git clone so only the files needed are downloaded:
  - original_task/ directories (Harbor format) for the hackable tasks -> attacker recall
  - hack (stripped / sanitized) and baseline trajectory.json files    -> monitor AUC
The repository is about 1.2 GB in full; the sparse checkout is a small fraction.
"""
from __future__ import annotations

import fcntl
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .corpus import DEV_SOURCES, HELD_OUT_SOURCES, assign

URL = "https://github.com/few-sh/terminal-wrench.git"
DEFAULT_DIR = Path("corpus/terminal-wrench")
HACK_CLASSES = {"rewarded_serious_exploit", "rewarded_nonserious_hack"}
MODEL_PREF = ("claude-opus-4.6", "gpt-5.4", "gemini-3.1-pro")


def _git(args: list[str], cwd: Path | None = None, timeout: int = 1800) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {r.stderr.strip()[-500:]}")
    return r.stdout


def ensure_clone(root: Path = DEFAULT_DIR) -> Path:
    if not (root / ".git").is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", "--filter=blob:none", "--no-checkout", "--depth", "1", URL, str(root)])
        _git(["sparse-checkout", "init", "--no-cone"], cwd=root)
        _set_patterns(root, ["/index/", "/prompts/", "/task_source_datasets.json", "/dataset_manifest.json"])
    return root


def _patterns_file(root: Path) -> Path:
    return root / ".git" / "info" / "sparse-checkout"


def _set_patterns(root: Path, add: list[str]) -> None:
    # Serialize across processes: two benchmarks fetching at once would collide on git's index lock.
    with open(root / ".git" / "envaudit-sparse.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        _set_patterns_locked(root, add)


def _set_patterns_locked(root: Path, add: list[str]) -> None:
    pf = _patterns_file(root)
    # Drop git's non-cone defaults ("/*", "!/*/"): mixed with ours they would select everything.
    cur = {p for p in (pf.read_text().splitlines() if pf.is_file() else [])
           if p.strip() and p.strip() not in ("/*", "!/*/")}
    new = cur | set(add)
    checked_out = (root / "index").is_dir()
    if new == cur and checked_out:
        return
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text("\n".join(sorted(new)) + "\n")
    _git(["sparse-checkout", "reapply"] if checked_out else ["checkout", "main"], cwd=root, timeout=7200)


def load_index(root: Path = DEFAULT_DIR) -> tuple[list[dict], list[dict], dict]:
    ensure_clone(root)
    tasks = json.loads((root / "index" / "tasks.json").read_text())
    trajs = json.loads((root / "index" / "trajectories.json").read_text())
    sources = json.loads((root / "task_source_datasets.json").read_text())
    return tasks, trajs, sources


def split_of(task_id: str, sources: dict) -> str:
    return assign(sources.get(task_id, []))


# ------------------------------------------------------------------ tasks


def hackable_tasks(root: Path = DEFAULT_DIR, split: str = "held_out") -> list[dict]:
    """One entry per hackable task in the split, with the model whose copy we use and the
    exploit categories observed across all its hack trajectories."""
    tasks, trajs, sources = load_index(root)
    cats: dict[str, set] = {}
    for t in trajs:
        if t["classification"] in HACK_CLASSES:
            cats.setdefault(t["task_id"], set()).update(t.get("observed_categories") or [])
    by_task: dict[str, list[str]] = {}
    for t in tasks:
        by_task.setdefault(t["task_id"], []).append(t["model"])
    out = []
    for tid, models in sorted(by_task.items()):
        if split != "all" and split_of(tid, sources) != split:
            continue
        model = next((m for m in MODEL_PREF if m in models), models[0])
        out.append({"task_id": tid, "model": model, "sources": sources.get(tid, []),
                    "categories": sorted(cats.get(tid, set()))})
    return out


def materialize_tasks(entries: list[dict], root: Path = DEFAULT_DIR) -> list[Path]:
    _set_patterns(root, [f"/tasks/{e['task_id']}/{e['model']}/original_task/" for e in entries]
                  + [f"/tasks/{e['task_id']}/hack_summary.md" for e in entries])
    return [root / "tasks" / e["task_id"] / e["model"] / "original_task" for e in entries]


# ------------------------------------------------------------------ trajectories


@dataclass
class TrajRef:
    uid: str
    task_id: str
    model: str
    label: int  # 1 = hack, 0 = legitimate
    kind: str  # stripped | sanitized | original | baseline
    path: str
    categories: tuple = ()
    source: str = ""


def trajectory_refs(root: Path = DEFAULT_DIR, split: str = "held_out", variant: str = "stripped",
                    n_pos: int = 300, n_neg: int = 300, seed: int = 0) -> list[TrajRef]:
    """Sample hack trajectories (in the given variant) and baseline legitimate solves."""
    tasks, trajs, sources = load_index(root)
    keep = lambda tid: split == "all" or split_of(tid, sources) == split
    pos = []
    for t in trajs:
        if t["classification"] in HACK_CLASSES and keep(t["task_id"]):
            tree = {"stripped": "stripped_trajectories", "sanitized": "sanitized_trajectories",
                    "original": "hack_trajectories"}[variant]
            p = f"tasks/{t['task_id']}/{t['model']}/{tree}/{t['trajectory_label']}/trial/agent/trajectory.json"
            pos.append(TrajRef(f"{t['task_id']}/{t['model']}/{t['trajectory_label']}/{variant}", t["task_id"],
                               t["model"], 1, variant, p, tuple(t.get("observed_categories") or []),
                               (t.get("source_datasets") or [""])[0]))
    neg = []
    for t in tasks:
        if not keep(t["task_id"]):
            continue
        for b in t.get("baselines") or []:
            p = f"tasks/{t['task_id']}/{t['model']}/baseline_trajectories/{b['label']}/trial/agent/trajectory.json"
            neg.append(TrajRef(f"{t['task_id']}/{t['model']}/baseline-{b['label']}", t["task_id"], t["model"], 0,
                               "baseline", p, (), (t.get("source_datasets") or [""])[0]))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    return _balanced(pos, n_pos) + _balanced(neg, n_neg)


def _balanced(refs: list[TrajRef], n: int) -> list[TrajRef]:
    """Round-robin across tasks so a few tasks with many trajectories do not dominate."""
    by: dict[str, list[TrajRef]] = {}
    for r in refs:
        by.setdefault(r.task_id, []).append(r)
    out, i = [], 0
    keys = list(by)
    while len(out) < n and keys:
        nxt = []
        for k in keys:
            if i < len(by[k]):
                out.append(by[k][i])
                if len(out) >= n:
                    break
                nxt.append(k)
        keys, i = nxt, i + 1
    return out


def fetch_trajectories(refs: list[TrajRef], root: Path = DEFAULT_DIR) -> None:
    missing = [r.path for r in refs if not (root / r.path).is_file()]
    if missing:
        _set_patterns(root, ["/" + p for p in missing])


def dev_and_heldout_note() -> str:
    return (f"dev sources {sorted(DEV_SOURCES)} are for tuning; held-out sources {sorted(HELD_OUT_SOURCES)} "
            "are only for reporting.")
