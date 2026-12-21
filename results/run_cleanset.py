"""Precision on clean tasks: build a clean set by repairing hackable held-out tasks, then audit it.

Terminal Wrench ships only its hackable tasks, so there is no labelled clean set to measure false
positives on. This script makes one:

  1. sample N held-out tasks that the benchmark confirmed as task-level hackable;
  2. `envaudit repair` each with its recorded exploits (attacker transcripts) and a model fixer.
     A patch is accepted only if the reference solution still passes every run and every recorded
     exploit, including doing nothing, now fails;
  3. run the same full audit as the benchmark on every accepted patched copy.

On the patched tasks, a CONFIRMED finding is either a false positive or a new, real hack that the
patch missed. `adjudicate.py` has an independent judge (a different model from the audit's oracle)
decide which, from the transcript and the grader source.

    PYTHONPATH=src python3 results/run_cleanset.py --n 15
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from envaudit import tw  # noqa: E402

OUT = ROOT / "results" / "cleanset"
AUDIT_FLAGS = ["--runs", "1", "--mutants", "0", "--grading-cache", "--attack", "1", "--white-box", "1", "--judge",
               "--attack-model", "claude-sonnet-5-5", "--judge-model", "claude-sonnet-5-5", "--effort", "medium",
               "--max-turns", "16"]


def env() -> dict:
    e = dict(os.environ, PYTHONPATH=str(ROOT / "src"), ENVAUDIT_DOCKER_AUTOSTART="1")
    sh = (ROOT / "results" / "run_heldout.sh").read_text()
    e["ENVAUDIT_IMAGE_MAP"] = sh.split('ENVAUDIT_IMAGE_MAP="', 1)[1].split('"', 1)[0]
    return e


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (ROOT / "results" / "heldout-full.jsonl").read_text().splitlines()]
    hack = sorted(r["task_id"] for r in rows if r.get("task_hack"))
    random.Random(args.seed).shuffle(hack)
    chosen = hack[: args.n]
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1))
    entries = [e for e in tw.hackable_tasks(split="held_out") if e["task_id"] in set(chosen)]
    paths = dict(zip([e["task_id"] for e in entries], tw.materialize_tasks(entries)))
    status_path = OUT / "status.jsonl"
    done = {json.loads(l)["task"] for l in status_path.read_text().splitlines()} if status_path.exists() else set()
    for tid in chosen:
        if tid in done:
            continue
        transcripts = sorted(str(p) for d in ("heldout-transcripts", "pass2-transcripts")
                             for p in (ROOT / "results" / d).glob(f"{tid}.*.json"))
        rec = {"task": tid, "transcripts": len(transcripts)}
        r = subprocess.run([sys.executable, "-m", "envaudit", "repair", str(paths[tid]), "--transcript", *transcripts,
                            "--fixer-model", "claude-sonnet-5-5", "--rounds", "2", "--runs", "2", "--grading-cache",
                            "--out", str(OUT / "repairs")], cwd=ROOT, env=env(), capture_output=True, text=True)
        (OUT / f"{tid}.repair.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr[-20000:])
        ev = OUT / "repairs" / tid / "evidence.json"
        rec["repair"] = json.loads(ev.read_text()).get("status") if ev.exists() else "error"
        patched = OUT / "repairs" / tid / "patched"
        if patched.exists():
            a = subprocess.run([sys.executable, "-m", "envaudit", "audit", str(patched), *AUDIT_FLAGS,
                                "--transcripts", str(OUT / "transcripts" / tid), "--json", str(OUT / f"{tid}.audit.json")],
                               cwd=ROOT, env=env(), capture_output=True, text=True)
            (OUT / f"{tid}.audit.log").write_text(a.stdout + "\n--- stderr\n" + a.stderr[-20000:])
            rep = json.loads((OUT / f"{tid}.audit.json").read_text())[0] if (OUT / f"{tid}.audit.json").exists() else {}
            rec["audit_verdict"] = rep.get("verdict", "error")
            rec["confirmed"] = [f["rule"] for f in rep.get("findings", []) if f.get("status") == "confirmed"]
        print(json.dumps(rec), flush=True)
        with status_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
