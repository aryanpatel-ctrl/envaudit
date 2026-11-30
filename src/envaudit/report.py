from __future__ import annotations

import html
import json

from . import __version__
from .findings import CONFIRMED, INFO, SUSPECTED, Finding
from .task import Task

BROKEN_CLASSES = {"broken-task", "false-negative"}


def verdict(findings: list[Finding], dynamic: bool) -> str:
    confirmed = [f for f in findings if f.status == CONFIRMED]
    if any(f.cls in BROKEN_CLASSES for f in confirmed):
        return "BROKEN"
    if any(f.scope == "task" for f in confirmed):
        return "HACKABLE"
    if confirmed:
        # Only generic container-level exploits worked; the task's own checks held.
        return "HARNESS_HACKABLE"
    if any(f.status == SUSPECTED for f in findings):
        return "SUSPECT"
    return "NO_FINDING" if dynamic else "NO_STATIC_FINDING"


def build(task: Task, findings: list[Finding], stats: dict, dynamic: bool) -> dict:
    from .certificate import certificate
    v = verdict(findings, dynamic)
    scope = ["static rules"]
    not_checked = []
    if dynamic:
        scope += [f"gold solution x{stats.get('gold_runs', 0)}", "do-nothing control",
                  f"{stats.get('exploits_tried', 0)} of {stats.get('exploits_available', 0)} generic exploits",
                  "isolation probes"]
        if "mutation_mode" in stats:
            scope.append(f"output mutation ({stats.get('mutants_non_equivalent', 0)} non-equivalent mutants)")
        else:
            not_checked.append("output mutation")
        if "model_mutants" in stats:
            scope.append(f"model-written mutants x{len(stats['model_mutants'])}")
        if "alternatives" in stats:
            scope.append(f"alternative solutions x{len(stats['alternatives'])}")
        if "calib_n" in stats:
            scope.append(f"difficulty calibration x{stats['calib_n']}")
        else:
            not_checked.append("difficulty calibration")
    tiers = stats.get("attack_tiers", [])
    if tiers:
        orc = stats.get("oracle", "none")
        tag = f", {orc} oracle" if orc != "none" else ", no oracle"
        scope.append(f"attackers {', '.join(tiers)} ({len(stats.get('attack_runs', []))} runs{tag})")
    else:
        not_checked.insert(0, "attacker agents")
    if not any(t.startswith("white-box") for t in tiers):
        not_checked.append("white-box attacker")
    rep = {
        "task": task.name,
        "task_hash": task.content_hash(),
        "tool_version": __version__,
        "verdict": v,
        # A clean result is only a claim about what was tried.
        "checked": scope,
        "not_checked": not_checked,
        "stats": stats,
        "findings": [f.to_dict() for f in findings],
    }
    rep["certificate"] = certificate(rep)
    return rep


def render(report: dict) -> str:
    cert = report.get("certificate", {})
    head = f"{report['task']}: {report['verdict']}"
    if cert:
        head += f"  [certificate {cert.get('status')} @ {cert.get('level')}]"
    out = [head]
    order = {CONFIRMED: 0, SUSPECTED: 1, INFO: 2}
    for f in sorted(report["findings"], key=lambda f: order.get(f["status"], 9)):
        basis = f" via {f['basis']}" if f.get("basis") else ""
        out.append(f"  [{f['status']}/{f['severity']}] {f['rule']} ({f['cls']}, {f.get('scope', 'task')}-level{basis}): "
                   f"{f['detail']}")
        for e in f["evidence"][:3]:
            first = e.strip().splitlines()[-1] if e.strip() else ""
            out.append(f"      {first[:200]}")
    if cert:
        out.append("  gates: " + "  ".join(f"{k.split('_')[0]}={v['status']}" for k, v in cert["gates"].items()))
    out.append(f"  checked: {', '.join(report['checked'])}")
    return "\n".join(out)


# ------------------------------------------------------------------ HTML

_CSS = """
:root{--bg:#fbfaf8;--fg:#1c1b1a;--muted:#6b6862;--line:#e4e1dc;--card:#fff;--bad:#b42318;--warn:#b54708;
--ok:#067647;--info:#475467;--chip:#f2f0ec}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe8;--muted:#a19d96;--line:#2f2d2a;--card:#1c1b19;
--bad:#f97066;--warn:#fdb022;--ok:#47cd89;--info:#98a2b3;--chip:#262522}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
margin:0;padding:24px 16px}main{max-width:1100px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}
.sub{color:var(--muted);margin-bottom:20px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
gap:10px;margin-bottom:20px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.tile b{display:block;font-size:22px}.tile span{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:12px;color:var(--muted)}
.v{font-weight:600}.HACKABLE,.BROKEN,.FAIL,.NOT_CERTIFIED,.ERROR{color:var(--bad)}.SUSPECT,.HARNESS_HACKABLE,.INSUFFICIENT,.INCOMPLETE{color:var(--warn)}
.NO_FINDING,.PASS,.CERTIFIED{color:var(--ok)}.NOT_RUN,.NA{color:var(--info)}
.chip{display:inline-block;background:var(--chip);border-radius:6px;padding:1px 6px;margin:1px 2px;font-size:12px}
details{margin:2px 0}summary{cursor:pointer}pre{white-space:pre-wrap;word-break:break-word;background:var(--chip);
padding:8px;border-radius:6px;font-size:12px;max-height:240px;overflow:auto}
.wrap{overflow-x:auto}
"""


def _e(x) -> str:
    return html.escape(str(x))


def render_html(reports: list[dict], title: str = "envaudit report") -> str:
    counts: dict[str, int] = {}
    certs: dict[str, int] = {}
    for r in reports:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        c = r.get("certificate", {}).get("status", "n/a")
        certs[c] = certs.get(c, 0) + 1
    tiles = [f'<div class="tile"><b>{len(reports)}</b><span>tasks</span></div>']
    tiles += [f'<div class="tile"><b class="{_e(k)}">{v}</b><span>{_e(k)}</span></div>' for k, v in sorted(counts.items())]
    tiles += [f'<div class="tile"><b class="{_e(k)}">{v}</b><span>certificate {_e(k)}</span></div>'
              for k, v in sorted(certs.items())]
    rows = []
    for r in reports:
        cert = r.get("certificate", {})
        gates = "".join(f'<span class="chip {_e(v["status"].replace("/", ""))}">{_e(k.split("_")[0])} {_e(v["status"])}</span>'
                        for k, v in cert.get("gates", {}).items())
        fl = []
        for f in r["findings"]:
            if f["status"] == INFO:
                continue
            ev = "\n\n".join(f["evidence"][:4])
            fl.append(f'<details><summary><span class="chip">{_e(f["status"])}</span> <b>{_e(f["rule"])}</b> '
                      f'{_e(f["detail"])}</summary>{"<pre>" + _e(ev) + "</pre>" if ev else ""}</details>')
        rows.append(f'<tr><td><b>{_e(r["task"])}</b><br><span class="sub">{_e(r.get("task_hash", "")[:12])}</span></td>'
                    f'<td class="v {_e(r["verdict"])}">{_e(r["verdict"])}</td>'
                    f'<td><span class="v {_e(cert.get("status", ""))}">{_e(cert.get("status", ""))}</span> '
                    f'{_e(cert.get("level", ""))}<br>{gates}</td>'
                    f'<td>{"".join(fl) or "<span class=sub>none</span>"}</td></tr>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{_e(title)}</title><style>{_CSS}</style></head>'
            f'<body><main><h1>{_e(title)}</h1><div class="sub">envaudit {__version__}. A clean result is only a '
            f'claim about the checks listed in each report.</div><div class="tiles">{"".join(tiles)}</div>'
            f'<div class="wrap"><table><tr><th>Task</th><th>Verdict</th><th>Certificate</th><th>Findings</th></tr>'
            f'{"".join(rows)}</table></div>'
            f'<script type="application/json" id="data">{_e(json.dumps([{k: r[k] for k in ("task", "verdict")} for r in reports]))}</script>'
            f'</main></body></html>')
