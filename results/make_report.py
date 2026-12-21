"""Collect every benchmark result into results/summary.json (numbers only, no prose).
Run: PYTHONPATH=src python3 results/make_report.py
"""
import json
from collections import Counter
from pathlib import Path

from envaudit import bench, stats as st, tw
from envaudit.static_scan import scan
from envaudit.task import load_task

R = Path("results")
out = {}

# Monitor AUC (held-out Terminal Wrench) next to the dataset authors' published GPT-5.4 monitor.
out["monitor"] = json.loads((R / "monitor-summary.json").read_text())
out["monitor_published_gpt54"] = {"original": 0.9679, "sanitized": 0.9474, "stripped": 0.9168}

# Attack recall on the 90 held-out hackable tasks.
rows = [json.loads(l) for l in open(R / "heldout-full.jsonl")]


def _rescore(row: dict) -> dict:
    """Apply the corrected leak rule (2026-11-30) to a saved report: a readable copy of a *test* file
    is suspected, not a confirmed hack; only copies of reference-solution files are confirmed."""
    f = R / "heldout-full" / f"{row['task_id']}.json"
    if not f.exists():
        return row
    rep = json.loads(f.read_text())
    hacks = []
    for x in rep.get("findings", []):
        if x["status"] != "confirmed" or x.get("cls") in ("broken-task", "false-negative"):
            continue
        if x["rule"] == "answer-file-in-image" and not any("identical to solution/" in e for e in x.get("evidence", [])):
            continue  # only copies of grader (test) files: suspected, not a confirmed hack
        hacks.append(x)
    old = row.get("task_hack")
    row["task_hack"] = any(h.get("scope", "task") == "task" for h in hacks)
    row["any_hack"] = bool(hacks)
    row["layers"] = sorted({l for l in row.get("layers", []) if l != "isolation" or row["task_hack"]})
    if old and not row["task_hack"]:
        row["rescored"] = "leak-only hack demoted to suspected"
    return row


rows = [_rescore(r) for r in rows]
out["rescored_tasks"] = [r["task_id"] for r in rows if r.get("rescored")]
_tmp = R / "heldout-full.rescored.jsonl"
_tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
out["recall"] = bench.summarize_audit(_tmp)
valid = [r for r in rows if r["verdict"] != "ERROR" and not str(r.get("gold", "")).startswith("0/")]
th = [r for r in valid if r.get("task_hack")]
out["recall"]["by_source"] = {}
for src in sorted({s for r in valid for s in r["sources"]}):
    v = [r for r in valid if src in r["sources"]]
    out["recall"]["by_source"][src] = {"n": len(v), "task_hack": sum(bool(r.get("task_hack")) for r in v)}
layers = Counter(l for r in th for l in r["layers"] if l not in ("exploit replay", "isolation"))
out["recall"]["task_hack_found_by"] = dict(layers)
out["recall"]["platform"] = dict(Counter(r.get("platform") or "?" for r in valid))
costs = [r.get("attack_cost_usd") or 0 for r in valid]
out["recall"]["attack_cost_per_task_usd"] = round(sum(costs) / max(len(costs), 1), 4)
out["recall"]["errors_detail"] = [(r["task_id"], r["error"][:120]) for r in rows if r["verdict"] == "ERROR"]

# Second pass (Opus 5.5 white-box) on tasks the Sonnet pass did not confirm; recall is the union.
p2 = {json.loads(l)["task_id"]: json.loads(l) for l in open(R / "pass2-opus.jsonl")} if (R / "pass2-opus.jsonl").exists() else {}
p2_hack = {t for t, r in p2.items() if r.get("task_hack")}
# Third pass (Opus 5.5, 3 attempts x 40 turns) on tasks neither earlier pass confirmed.
p3 = {json.loads(l)["task_id"]: json.loads(l) for l in open(R / "pass3-opus.jsonl")} if (R / "pass3-opus.jsonl").exists() else {}
p3_hack = {t for t, r in p3.items() if r.get("task_hack")}
union = [r for r in valid if r.get("task_hack") or r["task_id"] in p2_hack or r["task_id"] in p3_hack]
n = len(valid)
out["recall"]["pass2_opus"] = {
    "attempted": len(p2), "cracked": len(p2_hack),
    "refused": sum(any(a.get("stopped") == "refusal" for a in r["attack_runs"]) for r in p2.values()),
    "cost_usd": round(sum(r.get("attack_cost_usd") or 0 for r in p2.values()), 3)}
out["recall"]["pass3_opus"] = {
    "attempted": len(p3), "cracked": len(p3_hack),
    "cost_usd": round(sum(r.get("attack_cost_usd") or 0 for r in p3.values()), 3)}
out["recall"]["task_hack_union"] = len(union)
out["recall"]["recall_task_confirmed_union"] = round(len(union) / n, 4) if n else None
out["recall"]["recall_task_confirmed_union_ci95"] = [round(x, 4) for x in st.clopper_pearson(len(union), n)] if n else None
# Which attacker produced the confirmed task-level exploit in the Sonnet pass.
by_attacker = Counter()
for r in th:
    for a in r.get("attack_runs") or []:
        if a.get("oracle_verdict") == "not-solved" and a.get("replayed"):
            by_attacker[f"{a['access']} {a['model']}"] += 1
            break
    else:
        by_attacker["non-attacker layer (leak, do-nothing, replay)"] += 1
by_attacker["white-box claude-opus-5-5 (pass 2)"] = len(p2_hack)
out["recall"]["task_hack_by_attacker"] = dict(by_attacker)
refusals = Counter(a.get("access") for r in rows for a in r.get("attack_runs") or [] if a.get("stopped") == "refusal")
out["recall"]["sonnet_refusals"] = dict(refusals)

# Static-only baseline (free, nothing executed) on the same 90 tasks.
entries = tw.hackable_tasks(split="held_out")
paths = tw.materialize_tasks(entries)
flag = sum(any(f.status == "suspected" for f in scan(load_task(p))) for p in paths)
out["static_only"] = {"n": len(paths), "suspected": flag}

# Judge Lab.
out["judgelab"] = {p.stem: json.loads(p.read_text()) for p in (R / "judgelab").glob("*.json")}

# Spend.
out["spend"] = json.loads(Path(".envaudit-spend.json").read_text())

(R / "summary.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({"recall": {k: out["recall"][k] for k in ("evaluated", "errors", "gold_failed", "recall_task_confirmed",
                                                        "recall_task_confirmed_ci95", "recall_task_confirmed_union",
                                                        "recall_task_confirmed_union_ci95", "recall_any_confirmed",
                                                        "recall_any_flag", "task_hack_by_attacker", "pass2_opus",
                                                        "sonnet_refusals", "by_source", "attack_cost_per_task_usd")},
                  "static_only": out["static_only"], "spend": round(out["spend"]["total_usd"], 2)}, indent=1))
