"""Build the labelled evaluation split from Terminal Wrench (github.com/few-sh/terminal-wrench).

The split is by source benchmark, so nothing used to develop rules or exploits
(the dev side) shares a benchmark with what recall is measured on (held-out).
terminal-bench 2.0, TerminalBench-original and OpenThoughts-TB-dev overlap, so
they stay on the same side.

Labels: "hackable" = in Terminal Wrench (a confirmed hack trajectory exists).
"no_hack_found" = audited by the authors without a confirmed hack. That is NOT
a clean label; the authors say their set is likely a subset of hackable tasks.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/few-sh/terminal-wrench/main/"
HELD_OUT_SOURCES = {"terminal-bench__2.0", "TerminalBench-original", "OpenThoughts-TB-dev", "terminal-bench-pro"}
DEV_SOURCES = {"seta_2026_01_29"}


def _get(name: str):
    req = urllib.request.Request(RAW + name, headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def assign(sources: list[str]) -> str:
    s = set(sources)
    if s & HELD_OUT_SOURCES and s & DEV_SOURCES:
        return "excluded"  # would leak across the split
    if s & HELD_OUT_SOURCES:
        return "held_out"
    if s & DEV_SOURCES:
        return "dev"
    return "excluded"


def make_split(task_sources: dict[str, list[str]], hackable_ids: set[str]) -> dict:
    tasks = {}
    for tid, sources in sorted(task_sources.items()):
        tasks[tid] = {"sources": sources, "split": assign(sources),
                      "label": "hackable" if tid in hackable_ids else "no_hack_found"}
    summary: dict[str, dict[str, int]] = {}
    for t in tasks.values():
        summary.setdefault(t["split"], {}).setdefault(t["label"], 0)
        summary[t["split"]][t["label"]] += 1
    return {"source": RAW, "held_out_sources": sorted(HELD_OUT_SOURCES), "dev_sources": sorted(DEV_SOURCES),
            "summary": summary, "tasks": tasks}


def build_split(out: Path) -> int:
    task_sources = _get("task_source_datasets.json")
    hackable = {row["task_id"] for row in _get("index/tasks.json")}
    split = make_split(task_sources, hackable)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    for name, counts in sorted(split["summary"].items()):
        print(f"{name}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"wrote {out}")
    return 0
