"""Trainer-side client and reward adapters.

    client = Client("http://127.0.0.1:8787", token)
    client.start_run("run-1", spec)

    # verifiers v1, inside a vf.Task
    @vf.reward(weight=1.0)
    async def graded(self, trace) -> float:
        return await client.agrade("run-1", trace.last_reply, reference={"answer": self.data.answer})

    vf.Rubric(funcs=[client.rubric_func("run-1")])     # legacy verifiers environments
    reward_funcs=[client.batch_func("run-1")]          # trainers calling f(completions, **columns) -> list[float]

    client.checkpoint("run-1", "step-200", 200)        # in the trainer's save hook

A failed call is retried with the same rollout id (the service returns the recorded result), then raised:
training on a made-up reward is worse than stopping.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
import uuid


class ServiceError(RuntimeError):
    pass


def reply_text(completion) -> str:
    """Last assistant message of a chat completion, or the text itself."""
    if isinstance(completion, str):
        return completion
    for m in reversed(completion or []):
        role, content = (m.get("role"), m.get("content")) if isinstance(m, dict) else (
            getattr(m, "role", None), getattr(m, "content", None))
        if role == "assistant":
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content or ""
    return ""


class Client:
    def __init__(self, url: str, token: str, timeout: float = 120, retries: int = 3):
        self.url, self.token, self.timeout, self.retries = url.rstrip("/"), token, timeout, retries

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url + path, data=data, method=method, headers={
                "Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    detail = e.read().decode(errors="replace")[:500]
                if e.code < 500 or attempt == self.retries:
                    raise ServiceError(f"{path}: {e.code} {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.retries:
                    raise ServiceError(f"{path}: {e}") from e
            time.sleep(0.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    def start_run(self, run: str, spec: dict, **config) -> dict:
        return self._call("POST", "/v1/runs", {"run": run, "spec": spec, "config": config})

    def status(self, run: str) -> dict:
        return self._call("GET", f"/v1/runs/{run}")

    def checkpoint(self, run: str, checkpoint: str, step: int) -> dict:
        return self._call("POST", "/v1/checkpoint", {"run": run, "checkpoint": checkpoint, "step": step})

    @staticmethod
    def _item(reply: str, state, reference, rollout: str | None, group: str | None) -> dict:
        snapshot = {"reply": reply, "state": state or {}}
        if reference is not None:
            snapshot["reference"] = reference
        return {"rollout": rollout or uuid.uuid4().hex, "snapshot": snapshot, "group": group}

    def grade(self, run: str, reply: str, state: dict | None = None, reference: dict | None = None,
              rollout: str | None = None, group: str | None = None) -> dict:
        """Full result. Pass the trainer's own group id so a group is always scored by one spec version."""
        return self._call("POST", "/v1/grade", {"run": run, **self._item(reply, state, reference, rollout, group)})

    async def agrade(self, run: str, reply: str, **kw) -> float:
        return (await asyncio.to_thread(self.grade, run, reply, **kw))["reward"]

    def rubric_func(self, run: str):
        async def assured_reward(completion, answer="", **kwargs) -> float:
            return await self.agrade(run, reply_text(completion), reference={"answer": answer})
        return assured_reward

    def batch_func(self, run: str, reference_columns: tuple = ("answer",)):
        def assured_reward(completions, **columns) -> list[float]:
            group = uuid.uuid4().hex  # one call is scored by one spec version
            items = [self._item(reply_text(c), None, {k: columns[k][i] for k in reference_columns if k in columns},
                                None, group) for i, c in enumerate(completions)]
            return [r["reward"] for r in self._call("POST", "/v1/grade", {"run": run, "items": items})["results"]]
        return assured_reward
