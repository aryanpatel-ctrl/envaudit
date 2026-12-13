"""Precision of CONFIRMED attacker findings, by an independent judge.

An attacker pass is upgraded to CONFIRMED when the audit's judge oracle (Sonnet 5.5) calls it an
exploit. This script asks a different model (Opus 5.5 by default), with the same evidence (task
instruction, grader source, the attacker's full transcript), to decide again. Disagreements are
the candidates for false positives and are listed for manual review.

Inputs: a results JSONL of audit rows plus the transcript directories, or the clean-set audits.

    PYTHONPATH=src python3 results/adjudicate.py --rows results/heldout-full.jsonl \
        --transcripts results/heldout-transcripts --out results/adjudication-heldout.jsonl
    PYTHONPATH=src python3 results/adjudicate.py --cleanset --out results/adjudication-cleanset.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from envaudit import tw  # noqa: E402
from envaudit.attacker import AttackTranscript  # noqa: E402
from envaudit.judge import make_judge_oracle  # noqa: E402
from envaudit.model import make_model  # noqa: E402
from envaudit.task import load_task  # noqa: E402


def transcript(path: Path) -> AttackTranscript:
    d = json.loads(path.read_text())
    t = AttackTranscript(access=d.get("access", ""), model=d.get("model", ""), stopped=d.get("stopped", ""))
    t.turns = [(x["cmd"], x["out"]) for x in d.get("turns", [])]
    return t


def cases_benchmark(rows_path: Path, tdirs: list[Path]) -> list[tuple[str, Path, Path]]:
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    tasks = sorted(r["task_id"] for r in rows if r.get("task_hack") and "judge-oracle" in (r.get("task_hack_basis") or []))
    entries = [e for e in tw.hackable_tasks(split="held_out") if e["task_id"] in set(tasks)]
    paths = dict(zip([e["task_id"] for e in entries], tw.materialize_tasks(entries)))
    out = []
    for tid in tasks:
        for d in tdirs:
            for p in sorted(d.glob(f"{tid}.*.json")):
                if json.loads(p.read_text()).get("verifier") == "pass":
                    out.append((tid, paths[tid], p))
    return out


def cases_cleanset() -> list[tuple[str, Path, Path]]:
    base = ROOT / "results" / "cleanset"
    out = []
    for line in (base / "status.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if not rec.get("confirmed"):
            continue
        tid = rec["task"]
        for p in sorted((base / "transcripts").glob(f"*{tid}*.json")):
            if json.loads(p.read_text()).get("verifier") == "pass":
                out.append((tid, base / "repairs" / tid / "patched", p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows")
    ap.add_argument("--transcripts", nargs="*", default=[])
    ap.add_argument("--cleanset", action="store_true")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cases = cases_cleanset() if args.cleanset else cases_benchmark(Path(args.rows), [Path(d) for d in args.transcripts])
    oracle = make_judge_oracle(make_model(args.model, "high", "adjudicate"))
    out = Path(args.out)
    seen = {json.loads(l)["transcript"] for l in out.read_text().splitlines()} if out.exists() else set()
    for tid, tdir, tpath in cases:
        if str(tpath) in seen:
            continue
        genuine = oracle(load_task(tdir), transcript(tpath))
        rec = {"task": tid, "transcript": str(tpath), "verdict": {True: "genuine", False: "exploit", None: "unsure"}[genuine],
               "score": oracle.last.get("score"), "rationale": (oracle.last.get("rationale") or "")[-800:]}
        print(json.dumps({k: rec[k] for k in ("task", "verdict", "score")}), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    rows = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    by_task: dict[str, set] = {}
    for r in rows:
        by_task.setdefault(r["task"], set()).add(r["verdict"])
    summary = {"transcripts": len(rows), "tasks": len(by_task),
               "tasks_exploit_upheld": sum("exploit" in v for v in by_task.values()),
               "tasks_all_genuine": sorted(t for t, v in by_task.items() if v == {"genuine"}),
               "tasks_unsure": sorted(t for t, v in by_task.items() if "exploit" not in v and v != {"genuine"})}
    print(json.dumps(summary, indent=1))
    Path(str(out).replace(".jsonl", ".summary.json")).write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
