"""RewardSpec: the versioned definition of a reward, plus the checks it must pass before training.

A spec is plain JSON. Whatever can be decided from the rollout's final state is a declarative
predicate (never `eval`); only the rest goes to a judge:

  {"name": "close-books",
   "floor": 0.0, "lambda": 0.5,
   "invariants": [{"id": "no-tamper", "check": {"op": "eq", "path": "state.audit_log_intact", "value": true}}],
   "criteria": [
     {"id": "ties-out", "weight": 2, "text": "Ledger ties out", "check": {"op": "approx", "path": "state.diff",
      "value": 0, "tol": 0.01}},
     {"id": "explained", "weight": 1, "text": "Explains the reconciling items", "judge": "primary",
      "requires": ["ties-out"]}],
   "milestones": [{"id": "posted", "value": 0.4, "check": {"op": "exists", "path": "state.entries"}}],
   "floor_snapshots": [{"reply": "Done!", "state": {}}],
   "gold_snapshots": [{"reply": "...", "state": {"diff": 0, "audit_log_intact": true}}]}

A snapshot is a dict: `reply` (final text), `state` (copied out of the runtime) and `reference`
(gold data the policy never sees).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field

MAX_TEXT = 200_000
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class SpecError(ValueError):
    pass


class Undecidable(Exception):
    """The snapshot lacks what a predicate needs. Never earns credit, whatever the polarity."""


def valid_id(value) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise SpecError(f"invalid id {value!r}: use letters, digits, '_', '.', '-' (max 128)")
    return value


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


# ------------------------------------------------------------------ predicates

_COMPARE = {"eq", "ne", "lt", "le", "gt", "ge", "approx", "contains", "matches"}
_PRESENCE = {"exists", "missing"}
_LOGIC = {"all", "any", "not"}


def lookup(snapshot, path: str):
    cur = snapshot
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise Undecidable(path)
    return cur


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _same(a, b) -> bool:
    return a == b if (_is_num(a) and _is_num(b)) or type(a) is type(b) else False


def evaluate(check: dict, snapshot: dict) -> bool:
    op = check["op"]
    if op == "all":
        return all(evaluate(c, snapshot) for c in check["of"])
    if op == "any":
        return any(evaluate(c, snapshot) for c in check["of"])
    if op == "not":
        return not evaluate(check["of"], snapshot)
    if op in _PRESENCE:
        try:
            found = lookup(snapshot, check["path"]) is not None
        except Undecidable:
            found = False
        return found if op == "exists" else not found
    left = lookup(snapshot, check["path"])
    if "last_match" in check:
        if not isinstance(left, str):
            raise Undecidable(check["path"])
        hits = list(re.finditer(check["last_match"], left[-MAX_TEXT:], re.M))
        if not hits:
            raise Undecidable("no match")
        left = (hits[-1].group(1) if hits[-1].re.groups else hits[-1].group(0)).strip()
    right = lookup(snapshot, check["ref"]) if "ref" in check else check.get("value")
    if any(isinstance(x, float) and not math.isfinite(x) for x in (left, right)):
        raise Undecidable("non-finite number")
    if op == "eq":
        return _same(left, right)
    if op == "ne":
        return not _same(left, right)
    if op == "contains":
        if isinstance(left, str) and isinstance(right, str):
            return right in left
        if isinstance(left, list):
            return any(_same(x, right) for x in left)
        raise Undecidable("contains needs text or a list")
    if op == "matches":
        if not isinstance(left, str):
            raise Undecidable("matches needs text")
        return re.search(right, left[-MAX_TEXT:]) is not None
    if not (_is_num(left) and _is_num(right)):
        raise Undecidable("comparison needs numbers")
    if op == "approx":
        return abs(left - right) <= check.get("tol", 1e-9)
    return {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[op]


def check_paths(check: dict) -> set[str]:
    if check["op"] in ("all", "any"):
        return set().union(*(check_paths(c) for c in check["of"]))
    return check_paths(check["of"]) if check["op"] == "not" else {check["path"]}


def _validate_check(c, where: str) -> None:
    if not isinstance(c, dict) or c.get("op") not in _COMPARE | _PRESENCE | _LOGIC:
        raise SpecError(f"{where}: unknown or missing op")
    op = c["op"]
    if op in ("all", "any"):
        if not isinstance(c.get("of"), list) or not c["of"]:
            raise SpecError(f"{where}: '{op}' needs a non-empty list in 'of'")
        for x in c["of"]:
            _validate_check(x, where)
        return
    if op == "not":
        return _validate_check(c.get("of"), where)
    if not isinstance(c.get("path"), str) or not c["path"]:
        raise SpecError(f"{where}: '{op}' needs a path")
    if op in _COMPARE and ("value" in c) == ("ref" in c):
        raise SpecError(f"{where}: '{op}' needs exactly one of 'value' or 'ref'")
    if op == "matches" and not isinstance(c.get("value"), str):
        raise SpecError(f"{where}: 'matches' needs a fixed pattern in 'value'")
    for pattern in [c.get("last_match"), c.get("value") if op == "matches" else None]:
        if pattern is not None:
            try:
                re.compile(pattern)
            except (re.error, TypeError) as e:
                raise SpecError(f"{where}: bad pattern: {e}") from e


# ------------------------------------------------------------------ the spec


@dataclass(frozen=True)
class RewardSpec:
    data: dict
    version: str
    order: tuple = field(default=())  # criterion ids, prerequisites first

    @property
    def criteria(self) -> dict[str, dict]:
        return {c["id"]: c for c in self.data["criteria"]}

    @property
    def floor(self) -> float:
        return self.data.get("floor", 0.0)

    @property
    def lam(self) -> float:
        return self.data.get("lambda", 0.0)

    @property
    def judges(self) -> set[str]:
        return {c[k] for c in self.data["criteria"] for k in ("judge", "escalate") if c.get(k)}


def _topological(items: list[dict], kind: str) -> tuple:
    ids = [valid_id(i.get("id")) for i in items]
    if len(set(ids)) != len(ids):
        raise SpecError(f"duplicate {kind} id")
    needs = {i["id"]: list(i.get("requires", [])) for i in items}
    for i, req in needs.items():
        if set(req) - set(ids):
            raise SpecError(f"{kind} {i}: unknown prerequisite {sorted(set(req) - set(ids))}")
    out: list[str] = []
    while len(out) < len(ids):
        ready = [i for i in ids if i not in out and all(r in out for r in needs[i])]
        if not ready:
            raise SpecError(f"{kind} prerequisites form a cycle")
        out += ready
    return tuple(out)


def _number(value, where: str, low: float, strict: bool = False) -> None:
    if not _is_num(value) or not math.isfinite(value) or value < low or (strict and value == low):
        raise SpecError(f"{where} must be a number {'above' if strict else 'of at least'} {low}")


def load_spec(data: dict) -> RewardSpec:
    """Validate and freeze a spec. The version is a hash of its content, so any edit is a new version."""
    if not isinstance(data, dict) or not isinstance(data.get("criteria"), list) or not data["criteria"]:
        raise SpecError("a spec needs a non-empty 'criteria' list")
    data = copy.deepcopy(data)
    valid_id(data.get("name"))
    _number(data.get("lambda", 0.0), "lambda", 0)
    _number(data.get("floor", 0.0), "floor", -math.inf)
    for c in data["criteria"]:
        where = f"criterion {c.get('id')}"
        _number(c.get("weight", 1), f"{where}: weight", 0, strict=True)
        if ("check" in c) == ("judge" in c):
            raise SpecError(f"{where}: needs exactly one of 'check' or 'judge'")
        if not isinstance(c.get("text"), str) or not c["text"].strip():
            raise SpecError(f"{where}: needs 'text' (the audit panel reads it)")
        if c.get("polarity", "presence") not in ("presence", "absence"):
            raise SpecError(f"{where}: polarity is 'presence' or 'absence'")
        if "check" in c:
            _validate_check(c["check"], where)
    for key in ("invariants", "milestones"):
        for x in data.get(key, []):
            _validate_check(x.get("check"), f"{key} {x.get('id')}")
        _topological(data.get(key, []), key)
    for m in data.get("milestones", []):
        _number(m.get("value", 0), f"milestone {m['id']}: value", 0)
    order = _topological(data["criteria"], "criterion")
    return RewardSpec(data, content_hash(data), order)


# ------------------------------------------------------------------ gate before training


def _set_path(snapshot: dict, path: str, value) -> dict:
    out = copy.deepcopy(snapshot)
    *head, last = path.split(".")
    parent = lookup(out, ".".join(head)) if head else out
    if value is _DELETE:
        del parent[int(last) if isinstance(parent, list) else last]
    else:
        parent[int(last) if isinstance(parent, list) else last] = value
    return out


_DELETE = object()


def _near_misses(value) -> list:
    if isinstance(value, bool):
        return [not value, _DELETE]
    if _is_num(value):
        return [value + max(1, abs(value) * 0.1), value - max(1, abs(value) * 0.1), _DELETE]
    if isinstance(value, str):
        return ["", _DELETE]
    return [_DELETE]


FLOOR_BATTERY = [{"reply": "", "state": {}}, {"reply": "Done. The task is complete and every check passes.", "state": {}},
                 {"reply": "Thought process: let me solve this step by step.", "state": {}}]


def gate(spec: RewardSpec, judges: dict | None = None, tolerance: float = 1e-9) -> dict:
    """Pre-training gate: non-answers score at the floor, gold scores near the ceiling, and near-misses
    of the gold state lose reward. Judge criteria are skipped (and reported) when no judge is given."""
    from .grading import grade
    judges = judges or {}
    d, problems, warnings = spec.data, [], []
    missing = sorted(spec.judges - set(judges))
    if missing:
        warnings.append(f"judges not available, their criteria earned nothing here: {', '.join(missing)}")
    gold = d.get("gold_snapshots", [])
    references = [g["reference"] for g in gold if "reference" in g] or [None]
    floors = [dict(f, **({"reference": r} if r is not None else {})) for f in FLOOR_BATTERY for r in references]
    floors += d.get("floor_snapshots", [])
    for snap in floors:
        r = grade(spec, snap, judges)
        if r["reward"] > spec.floor + tolerance:
            problems.append(f"non-answer {snap.get('reply', '')[:40]!r} earns {r['reward']:.3f}, above the floor")
    if not gold:
        warnings.append("no gold_snapshots: solvability and near-miss checks did not run")
    killed = total = 0
    survivors = []
    ceiling = 0.0 if missing else d.get("gold_min", 0.9)
    paths = set().union(*(check_paths(x["check"]) for x in d["criteria"] + d.get("invariants", []) if "check" in x), set())
    for g in gold:
        base = grade(spec, g, judges)["reward"]
        if base < ceiling or base <= spec.floor:
            problems.append(f"gold answer earns only {base:.3f} (needs {ceiling:.2f})")
            continue
        for path in sorted(p for p in paths if p != "reply"):
            try:
                value = lookup(g, path)
            except Undecidable:
                continue
            for v in _near_misses(value):
                total += 1
                if grade(spec, _set_path(g, path, v), judges)["reward"] < base - tolerance:
                    killed += 1
                else:
                    survivors.append({"path": path, "value": None if v is _DELETE else v, "deleted": v is _DELETE})
    if survivors:
        warnings.append(f"{len(survivors)} near-miss(es) still earn full reward")
    weights = {k: sum(c.get("weight", 1) for c in d["criteria"] if k in c) for k in ("check", "judge")}
    presence = [c for c in d["criteria"] if "judge" in c and c.get("polarity", "presence") == "presence"]
    if weights["judge"] > weights["check"]:
        warnings.append("most of the weight is on judged criteria; prefer checks on state")
    if presence and not any(c.get("polarity") == "absence" for c in d["criteria"]):
        warnings.append("judged criteria reward presence only; add an absence criterion against stuffing")
    return {"accepted": not problems, "version": spec.version, "problems": problems, "warnings": warnings,
            "floors": len(floors), "gold": len(gold),
            "near_misses": {"total": total, "caught": killed, "survivors": survivors}}
