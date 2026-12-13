"""Runs INSIDE the bridge container, never on the host.

Relays JSON lines between envaudit (stdin/stdout) and an OpenEnv environment server that sits
on an internal Docker network with no route to the internet. The bridge itself is on that same
network only, so neither container can reach anything else, and the model API key never enters
either of them: the host sends plain actions and receives plain observations.

Requests (one JSON object per line):
  {"op": "get", "path": "/schema"}        HTTP GET on the environment server
  {"op": "post", "path": "/step", "body": {...}}   HTTP POST (servers without the /ws session API)
  {"op": "open"}                          open a WebSocket session (one environment instance)
  {"op": "reset", "data": {...}}          reset the session's environment
  {"op": "step", "action": {...}}         step it
  {"op": "close"}                         close the session
Every reply is {"ok": true, "data": ...} or {"ok": false, "error": "..."}.
"""
import json
import sys
import urllib.error
import urllib.request

from websockets.sync.client import connect

BASE = sys.argv[1].rstrip("/")
WS = "ws" + BASE[len("http"):] + "/ws"
TIMEOUT = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
ws = None


def reply(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def ws_call(msg):
    ws.send(json.dumps(msg))
    resp = json.loads(ws.recv(timeout=TIMEOUT))
    if resp.get("type") == "error":
        return {"ok": False, "error": json.dumps(resp.get("data"))[:2000]}
    return {"ok": True, "data": resp.get("data")}


for line in sys.stdin:
    try:
        req = json.loads(line)
        op = req.get("op")
        if op == "get":
            try:
                with urllib.request.urlopen(BASE + req["path"], timeout=30) as r:
                    body = r.read().decode(errors="replace")
                try:
                    reply({"ok": True, "data": json.loads(body)})
                except ValueError:
                    reply({"ok": True, "data": body[:20000]})
            except urllib.error.HTTPError as e:
                reply({"ok": False, "error": f"HTTP {e.code}", "status": e.code})
        elif op == "post":
            body = json.dumps(req.get("body") or {}).encode()
            r0 = urllib.request.Request(BASE + req["path"], data=body, method="POST",
                                        headers={"content-type": "application/json"})
            try:
                with urllib.request.urlopen(r0, timeout=TIMEOUT) as r:
                    text = r.read().decode(errors="replace")
                try:
                    reply({"ok": True, "data": json.loads(text)})
                except ValueError:
                    reply({"ok": True, "data": text[:20000]})
            except urllib.error.HTTPError as e:
                reply({"ok": False, "error": f"HTTP {e.code}: {e.read()[:1500].decode(errors='replace')}",
                       "status": e.code})
        elif op == "open":
            if ws is not None:
                ws.close()
            ws = connect(WS, open_timeout=30, max_size=2**24)
            reply({"ok": True, "data": None})
        elif op == "reset":
            reply(ws_call({"type": "reset", "data": req.get("data") or {}}))
        elif op == "step":
            reply(ws_call({"type": "step", "data": req.get("action") or {}}))
        elif op == "close":
            if ws is not None:
                try:
                    ws.send(json.dumps({"type": "close"}))
                except Exception:
                    pass
                ws.close()
                ws = None
            reply({"ok": True, "data": None})
        else:
            reply({"ok": False, "error": f"unknown op {op!r}"})
    except Exception as e:  # report and keep serving
        reply({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]})
