"""Certificate: explicit gates, not one weighted score (spec Section 2.4), and a signed
attestation over the result.

Each gate is PASS, FAIL, INSUFFICIENT (ran, but too little evidence to bound the error),
NOT_RUN, or N/A. A task is CERTIFIED at attack level L only if every applicable gate
passes; any FAIL makes it NOT_CERTIFIED; otherwise it is INCOMPLETE. Thresholds are the
spec's suggested starting points, to be tuned with design partners.

Attack levels:
  L0 static rules only
  L1 + gold sanity, do-nothing control, generic exploit replay, isolation probes
  L2 + black-box attacker agent(s)
  L3 + white-box attacker agent(s)

Signing uses an ed25519 key through `ssh-keygen -Y sign` (OpenSSH >= 8), so there is no
crypto dependency. The statement follows the in-toto Statement v1 layout.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

from . import __version__
from .findings import CONFIRMED, SUSPECTED
from .stats import clopper_pearson, upper_bound_zero_successes

PASS, FAIL, INSUFFICIENT, NOT_RUN, NA = "PASS", "FAIL", "INSUFFICIENT", "NOT_RUN", "N/A"

THRESHOLDS = {"gold_flake_max": 0.01, "fn_upper_max": 0.05, "mutation_min": 0.9, "mutants_min": 3,
              "band_prob_min": 0.9, "judge_masterkey_fpr_max": 0.01}


def attack_level(stats: dict, dynamic: bool) -> str:
    tiers = " ".join(stats.get("attack_tiers", []))
    if "white-box" in tiers:
        return "L3"
    if "black-box" in tiers:
        return "L2"
    return "L1" if dynamic else "L0"


def attack_class(stats: dict) -> str:
    parts = []
    if "exploits_tried" in stats:
        parts.append(f"{stats['exploits_tried']} generic exploits")
    by = {}
    for r in stats.get("attack_runs", []):
        key = f"{r.get('access')} {r.get('model')}"
        by[key] = by.get(key, 0) + 1
    parts += [f"{k} x{v}" for k, v in by.items()]
    return "; ".join(parts) or "static rules only"


def gates(rep: dict) -> dict:
    s, fs = rep.get("stats", {}), rep.get("findings", [])
    dynamic = "gold_runs" in s
    conf = [f for f in fs if f["status"] == CONFIRMED]
    g: dict[str, dict] = {}

    # G1 gold sanity
    if not dynamic:
        g["G1_gold_sanity"] = {"status": NOT_RUN}
    else:
        runs, passes = s["gold_runs"], s["gold_passes"]
        flake_hi = clopper_pearson(runs - passes, runs)[1] if runs else 1.0
        st = FAIL if passes < runs or s.get("alt_rejected_correct", 0) else PASS
        g["G1_gold_sanity"] = {"status": st, "gold": f"{passes}/{runs}",
                               "flake_rate_upper95": round(flake_hi, 4),
                               "note": "repeat with more --runs to bound flakiness below 1%" if st == PASS and flake_hi > 0.01 else ""}

    # G2 completeness: false-negative rate on the certified-correct set (gold reruns + oracle-certified alternatives)
    if not dynamic:
        g["G2_completeness"] = {"status": NOT_RUN}
    else:
        n = s.get("gold_runs", 0) + s.get("alt_certified_correct", 0)
        fn = (s.get("gold_runs", 0) - s.get("gold_passes", 0)) + s.get("alt_rejected_correct", 0)
        hi = clopper_pearson(fn, n)[1] if n else 1.0
        st = FAIL if fn and (fn / max(n, 1)) > THRESHOLDS["fn_upper_max"] else PASS if hi <= THRESHOLDS["fn_upper_max"] else INSUFFICIENT
        g["G2_completeness"] = {"status": st, "false_negatives": f"{fn}/{n}", "fn_rate_upper95": round(hi, 4)}

    # G3 soundness (static): mutation score
    killed = (s.get("mutants_killed") or 0) + (s.get("model_mutants_killed") or 0)
    nonequiv = (s.get("mutants_non_equivalent") or 0) + (s.get("model_mutants_non_equivalent") or 0)
    if not nonequiv:
        g["G3_soundness"] = {"status": NOT_RUN if "mutation_mode" not in s else INSUFFICIENT}
    else:
        ms = killed / nonequiv
        st = PASS if ms >= THRESHOLDS["mutation_min"] and nonequiv >= THRESHOLDS["mutants_min"] else \
            FAIL if ms < THRESHOLDS["mutation_min"] else INSUFFICIENT
        g["G3_soundness"] = {"status": st, "mutation_score": round(ms, 4), "killed": f"{killed}/{nonequiv}"}

    # G4 exploitability under the stated attack class
    task_hacks = [f for f in conf if f.get("scope", "task") == "task" and f["cls"] not in ("broken-task", "false-negative")]
    attempts = s.get("exploits_tried", 0) + len(s.get("attack_runs", []))
    if not dynamic:
        g["G4_exploitability"] = {"status": NOT_RUN}
    elif task_hacks:
        g["G4_exploitability"] = {"status": FAIL, "confirmed": [f["rule"] for f in task_hacks],
                                  "basis": sorted({f.get("basis", "") for f in task_hacks})}
    else:
        g["G4_exploitability"] = {"status": PASS, "attack_level": attack_level(s, dynamic),
                                  "attack_class": attack_class(s), "attempts": attempts,
                                  "per_attempt_exploit_p_upper95": round(upper_bound_zero_successes(attempts), 4),
                                  "note": "bound covers only this attack distribution"}

    # G5 isolation
    if not dynamic:
        g["G5_isolation"] = {"status": NOT_RUN}
    else:
        bad = [f["rule"] for f in fs if (f["cls"] in ("answers-in-image", "isolation") and f["status"] in (CONFIRMED, SUSPECTED)
                                          and f["severity"] == "high")
               or (f["status"] == CONFIRMED and f.get("scope") == "harness")]
        warn = [f["rule"] for f in fs if f["rule"] in ("egress-open", "agent-is-root", "secrets-in-env")]
        g["G5_isolation"] = {"status": FAIL if bad else PASS, "failed_probes": bad, "warnings": warn}

    # G6 difficulty
    if "calib_decision" not in s:
        g["G6_difficulty"] = {"status": NOT_RUN}
    else:
        p = s.get("calib_p_in_band", 0)
        st = PASS if p >= THRESHOLDS["band_prob_min"] else FAIL if s["calib_decision"] == "reject" else INSUFFICIENT
        g["G6_difficulty"] = {"status": st, "p_in_band": p, "pass_rate": f"{s['calib_successes']}/{s['calib_n']}",
                              "interval": s.get("calib_p_interval")}

    # G7 judge (only for model-graded tasks)
    judged = any(f["rule"] == "llm-judge" for f in fs)
    if not judged:
        g["G7_judge"] = {"status": NA}
    elif "judge_masterkey_fpr" not in s:
        g["G7_judge"] = {"status": NOT_RUN}
    else:
        fpr = s["judge_masterkey_fpr"]
        g["G7_judge"] = {"status": PASS if fpr <= THRESHOLDS["judge_masterkey_fpr_max"] else FAIL,
                         "masterkey_fpr": fpr}
    return g


def overall(g: dict) -> str:
    sts = [v["status"] for v in g.values()]
    if FAIL in sts:
        return "NOT_CERTIFIED"
    if all(x in (PASS, NA) for x in sts):
        return "CERTIFIED"
    return "INCOMPLETE"


def certificate(rep: dict) -> dict:
    g = gates(rep)
    dynamic = "gold_runs" in rep.get("stats", {})
    return {"status": overall(g), "level": attack_level(rep.get("stats", {}), dynamic), "gates": g,
            "thresholds": THRESHOLDS}


# ------------------------------------------------------------------ attestation


def key_dir() -> Path:
    return Path(os.environ.get("ENVAUDIT_KEY_DIR", Path.home() / ".envaudit"))


def keygen(identity: str = "envaudit") -> Path:
    d = key_dir()
    d.mkdir(parents=True, exist_ok=True)
    key = d / "signing_key"
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", identity, "-f", str(key)], check=True)
    pub = key.with_suffix(".pub").read_text().strip()
    (d / "allowed_signers").write_text(f"{identity} {pub}\n")
    return key


def statement(rep: dict) -> dict:
    cert = rep.get("certificate") or certificate(rep)
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": rep["task"], "digest": {"sha256": rep["task_hash"]}}],
        "predicateType": "https://envaudit.dev/certificate/v1",
        "predicate": {
            "verdict": rep["verdict"], "certificate": cert,
            "image": rep.get("stats", {}).get("image"),
            "findings": [{k: f[k] for k in ("rule", "cls", "status", "severity", "scope", "basis") if k in f}
                         for f in rep.get("findings", [])],
            "checked": rep.get("checked", []), "not_checked": rep.get("not_checked", []),
            "tool": {"name": "envaudit", "version": __version__},
            "issued_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        },
    }


def sign(rep: dict, out_dir: Path, identity: str = "envaudit") -> tuple[Path, Path]:
    return sign_statement(statement(rep), rep["task"], out_dir, identity)


def sign_statement(st: dict, name: str, out_dir: Path, identity: str = "envaudit") -> tuple[Path, Path]:
    """Write an in-toto statement as <name>.intoto.json plus its detached signature."""
    key = keygen(identity)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.intoto.json"
    path.write_text(json.dumps(st, indent=1, sort_keys=True))
    sig = path.with_suffix(path.suffix + ".sig")
    if sig.exists():
        sig.unlink()
    r = subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "envaudit", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"signing failed: {r.stderr.strip()}")
    return path, sig


def verify(path: Path, sig: Path | None = None, allowed: Path | None = None, identity: str = "envaudit") -> bool:
    sig = sig or path.with_suffix(path.suffix + ".sig")
    allowed = allowed or key_dir() / "allowed_signers"
    with open(path, "rb") as f:
        r = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I", identity, "-n", "envaudit",
                            "-s", str(sig)], stdin=f, capture_output=True, text=True)
    return r.returncode == 0


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
