"""HTTP service around the engine (standard library only).

POST /v1/runs        {run, spec, config}                      register a run (the spec must pass the gate)
POST /v1/gate        {spec}                                   check a spec without registering anything
POST /v1/grade       {run, rollout, snapshot, group}          -> {reward, sigma, criteria, flags, ...}
POST /v1/grade       {run, items: [{rollout, snapshot, group}, ...]}   -> {results: [...]}
POST /v1/checkpoint  {run, checkpoint, step}                  -> {spec_version, alarms, pause, ...}; audit runs behind it
POST /v1/patch/validate, /v1/patch/stage  {run, spec}         POST /v1/patch/approve  {run, version}
POST /v1/labels/queue {run, rater, limit}                     POST /v1/labels  {run, rollout, criterion, rater, met}
POST /v1/recalibrate {run}
GET  /v1/runs/<run>                                           status, evidence and alarms
GET  /healthz

Every /v1 call needs `Authorization: Bearer <token>`. Keep the token and this service out of reach of the
environment the policy acts in: anyone holding it can read the evidence and write rewards.
"""
from __future__ import annotations

import hmac
import json
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .grading import check_judge, model_judge
from .runs import Engine, RunError
from .spec import SpecError, gate, load_spec

MAX_BODY = 32 * 1024 * 1024


def load_judges(path: Path) -> tuple[dict, dict]:
    """{"judges": {name: member}, "panel": {name: member}}, where a member is {"model": "<model id>"} or
    {"checks": {criterion id: predicate}}."""
    from ..model import make_model
    conf = json.loads(Path(path).read_text())

    def build(members: dict, purpose: str) -> dict:
        out = {}
        for name, m in members.items():
            if ("model" in m) == ("checks" in m):
                raise SpecError(f"{purpose} member {name}: needs exactly one of 'model' or 'checks'")
            out[name] = model_judge(make_model(m["model"], None, purpose)) if "model" in m else check_judge(m["checks"])
        return out

    judges, panel = conf.get("judges", {}), conf.get("panel", {})
    shared = {m.get("model") for m in judges.values()} & {m.get("model") for m in panel.values()} - {None}
    if shared:
        print(f"warning: {', '.join(sorted(shared))} both scores and audits; the audit shares its blind spots",
              file=sys.stderr)
    return build(judges, "live-judge"), build(panel, "live-panel")


class Service:
    def __init__(self, engine: Engine, token: str, host: str = "127.0.0.1", port: int = 8787):
        if not token:
            raise ValueError("a token is required")
        self.engine, self.token = engine, token
        self._jobs: queue.Queue = queue.Queue()
        self._pool = ThreadPoolExecutor(16)
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 120

            def log_message(self, *a):
                pass

            def _send(self, code: int, obj) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if code >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)

            def _handle(self, method: str) -> None:
                if method == "GET" and self.path == "/healthz":
                    return self._send(200, {"ok": True})
                given = self.headers.get("Authorization", "").encode()
                if not hmac.compare_digest(given, f"Bearer {service.token}".encode()):
                    return self._send(401, {"error": "missing or wrong token"})
                try:
                    body = {}
                    if method == "POST":
                        length = int(self.headers.get("Content-Length", ""))
                        if not 0 <= length <= MAX_BODY:
                            return self._send(413, {"error": "body too large"})
                        body = json.loads(self.rfile.read(length))
                        if not isinstance(body, dict):
                            raise RunError("body must be a JSON object")
                    return self._send(200, service.route(method, self.path, body))
                except LookupError as e:
                    code = 404 if isinstance(e, NoRoute) else 400
                    return self._send(code, {"error": str(e) if code == 404 else f"missing field {e}"})
                except (RunError, SpecError, ValueError, TypeError, AttributeError) as e:
                    return self._send(400, {"error": str(e)[:500]})
                except Exception as e:
                    print(f"error on {self.path}: {type(e).__name__}: {e}", file=sys.stderr)
                    return self._send(500, {"error": "internal error"})

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.daemon_threads = True
        self.address = f"http://{host}:{self.http.server_address[1]}"
        self._worker = threading.Thread(target=self._audit_loop, daemon=True)
        self._worker.start()
        for r in engine._rows("SELECT DISTINCT run FROM segments WHERE checkpoint IS NOT NULL AND audited=0"):
            self._jobs.put(r["run"])  # audits interrupted by a restart

    def _audit_loop(self) -> None:
        while (run := self._jobs.get()) is not None:
            try:
                if self.engine.panel:
                    for cert in self.engine.audit(run):
                        if cert["status"] == "ALARM":
                            print(f"ALARM {run} at {cert['checkpoint']}: {', '.join(cert['alarms'])}", file=sys.stderr)
            except Exception as e:  # stays pending; retried at the next checkpoint
                print(f"audit of {run} failed: {type(e).__name__}: {e}", file=sys.stderr)
            finally:
                self._jobs.task_done()

    def route(self, method: str, path: str, b: dict) -> dict:
        e = self.engine
        if method == "GET" and path.startswith("/v1/runs/"):
            return e.status(path.removeprefix("/v1/runs/"))
        if method != "POST":
            raise NoRoute(path)
        if path == "/v1/runs":
            return e.start_run(b["run"], b["spec"], b.get("config"))
        if path == "/v1/gate":
            return gate(load_spec(b["spec"]), e.judges)
        if path == "/v1/grade":
            if "items" in b:
                return {"results": list(self._pool.map(
                    lambda i: e.grade(b["run"], i["rollout"], i["snapshot"], i.get("group")), b["items"]))}
            return e.grade(b["run"], b["rollout"], b["snapshot"], b.get("group"))
        if path == "/v1/checkpoint":
            res = e.checkpoint(b["run"], b["checkpoint"], b["step"])
            self._jobs.put(b["run"])
            return res
        if path == "/v1/patch/validate":
            return e.validate_patch(b["run"], b["spec"])
        if path == "/v1/patch/stage":
            return e.stage(b["run"], b["spec"])
        if path == "/v1/patch/approve":
            return e.approve(b["run"], b["version"])
        if path == "/v1/patch/rule":
            e.rule(b["run"], b["rollout"], b["criterion"], b["hack"], b["by"])
            return {"ok": True}
        if path == "/v1/labels/queue":
            return {"items": e.label_queue(b["run"], b["rater"], int(b.get("limit", 20)))}
        if path == "/v1/labels":
            e.label(b["run"], b["rollout"], b["criterion"], b["rater"], b["met"])
            return {"ok": True}
        if path == "/v1/recalibrate":
            return e.recalibrate(b["run"])
        raise NoRoute(path)

    def start(self) -> "Service":
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.http.shutdown()
        self.http.server_close()
        self._jobs.put(None)
        self._worker.join(timeout=30)
        self._pool.shutdown()


class NoRoute(LookupError):
    pass
