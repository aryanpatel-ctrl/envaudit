"""Minimal model client. No SDK dependency; uses urllib.

Supports the Anthropic Messages API and OpenAI chat-completions shapes, chosen by
ENVAUDIT_MODEL_PROVIDER (anthropic | openai). The key comes from the provider's
usual env var, or from an `.env` file in the working directory or the envaudit
project root (never printed). A model is only ever asked to produce shell
commands that run inside the throwaway sandbox, never on the host.

Every Anthropic call is priced from its `usage` block and recorded in a spend
ledger shared by all processes (ENVAUDIT_LEDGER, default .envaudit-spend.json).
A call is refused before it is sent if its worst-case cost would push the total
past ENVAUDIT_BUDGET_USD, so a benchmark can never overspend the budget.
"""
from __future__ import annotations

import fcntl
import json
import os
import random
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# USD per million tokens: (input, output, cache read). Anthropic first-party rates.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
}
CACHE_WRITE_MULT = 1.25
# Models that take output_config.effort and adaptive thinking.
EFFORT_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-sonnet-5", "claude-opus-5",
                 "claude-opus-4-8", "claude-opus-4-7", "claude-fable")
DEFAULT_MODEL = "claude-sonnet-5-5"


class ModelError(RuntimeError):
    pass


class BudgetExceeded(ModelError):
    pass


class ModelRefusal(ModelError):
    """The model's safety classifier declined the request (stop_reason == "refusal")."""

    def __init__(self, category: str | None, explanation: str = ""):
        super().__init__(f"model refused (category={category}) {explanation}".strip())
        self.category = category


def load_dotenv(paths: list[Path] | None = None) -> None:
    """Read KEY=VALUE lines from .env files. Never overrides variables already set."""
    for p in paths or [Path.cwd() / ".env", PROJECT_ROOT / ".env"]:
        try:
            lines = p.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def price(model: str) -> tuple[float, float, float]:
    for name, p in PRICES.items():
        if model == name or model.startswith(name):
            return p
    return PRICES["claude-opus-5-5"]  # unknown model: assume an expensive one


def cost_of(model: str, usage: dict) -> float:
    pin, pout, pcache = price(model)
    if model.startswith("claude-haiku-5-5") and usage.get("input_tokens", 0) > 100_000:
        pin, pout = 0.50, 2.50  # long-prompt tier
    return (usage.get("input_tokens", 0) * pin
            + usage.get("cache_creation_input_tokens", 0) * pin * CACHE_WRITE_MULT
            + usage.get("cache_read_input_tokens", 0) * pcache
            + usage.get("output_tokens", 0) * pout) / 1e6


class Ledger:
    """Process-safe running total of API spend, kept in a JSON file."""

    def __init__(self, path: Path | None = None, budget: float | None = None):
        load_dotenv()
        self.path = Path(path or os.environ.get("ENVAUDIT_LEDGER") or (PROJECT_ROOT / ".envaudit-spend.json"))
        self.budget = float(budget if budget is not None else os.environ.get("ENVAUDIT_BUDGET_USD", "65"))

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.is_file() else {}
            except (OSError, json.JSONDecodeError):
                data = {}
            data.setdefault("total_usd", 0.0)
            data.setdefault("calls", 0)
            data.setdefault("by_model", {})
            data.setdefault("by_purpose", {})
            yield data
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(self.path)

    def total(self) -> float:
        with self._locked() as d:
            return d["total_usd"]

    def reserve(self, worst_case: float) -> None:
        """Refuse a call whose worst-case cost would exceed the budget."""
        with self._locked() as d:
            reserved = d.get("reserved_usd", 0.0)
            if d["total_usd"] + reserved + worst_case > self.budget:
                raise BudgetExceeded(f"budget ${self.budget:.2f} reached (spent ${d['total_usd']:.2f}, "
                                     f"in flight ${reserved:.2f}, this call up to ${worst_case:.3f})")
            d["reserved_usd"] = reserved + worst_case

    def record(self, model: str, purpose: str, usage: dict, worst_case: float) -> float:
        c = cost_of(model, usage)
        with self._locked() as d:
            d["reserved_usd"] = max(0.0, d.get("reserved_usd", 0.0) - worst_case)
            d["total_usd"] += c
            d["calls"] += 1
            m = d["by_model"].setdefault(model, {"usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0})
            m["usd"] += c
            m["calls"] += 1
            m["input_tokens"] += usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
            m["output_tokens"] += usage.get("output_tokens", 0)
            p = d["by_purpose"].setdefault(purpose or "other", {"usd": 0.0, "calls": 0})
            p["usd"] += c
            p["calls"] += 1
        return c

    def release(self, worst_case: float) -> None:
        with self._locked() as d:
            d["reserved_usd"] = max(0.0, d.get("reserved_usd", 0.0) - worst_case)


@dataclass
class ModelConfig:
    provider: str
    model: str
    api_key: str
    base_url: str
    max_tokens: int = 4096
    effort: str | None = None  # low | medium | high | xhigh | max (5.x models)

    @classmethod
    def from_env(cls, model: str | None = None, effort: str | None = None) -> "ModelConfig":
        load_dotenv()
        provider = os.environ.get("ENVAUDIT_MODEL_PROVIDER", "anthropic").lower()
        if provider == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY", "")
            model = model or os.environ.get("ENVAUDIT_MODEL", DEFAULT_MODEL)
            base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        elif provider == "openai":
            key = os.environ.get("OPENAI_API_KEY", "")
            model = model or os.environ.get("ENVAUDIT_MODEL", "gpt-5.6-luna")
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com")
        else:
            raise ModelError(f"unknown provider {provider!r}; set ENVAUDIT_MODEL_PROVIDER")
        if not key:
            raise ModelError(f"no API key for provider {provider!r}; put it in envaudit/.env")
        return cls(provider=provider, model=model, api_key=key, base_url=base.rstrip("/"),
                   effort=effort or os.environ.get("ENVAUDIT_EFFORT") or None)


@dataclass
class Reply:
    text: str
    content: list = field(default_factory=list)  # raw assistant blocks, replayed verbatim (append-only history)
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)
    cost: float = 0.0


class Model:
    """A thin chat wrapper.

    `complete(system, messages)` -> assistant text (single-shot use).
    `chat(system, messages)` -> Reply with raw content blocks, for multi-turn loops that
    must append the assistant turn unchanged (thinking blocks are bound to the prefix).
    """

    def __init__(self, config: ModelConfig | None = None, ledger: Ledger | None = None, purpose: str = ""):
        self.config = config or ModelConfig.from_env()
        self.ledger = ledger or Ledger()
        self.purpose = purpose
        self.spent = 0.0
        self.calls = 0

    @property
    def name(self) -> str:
        return self.config.model

    def with_purpose(self, purpose: str) -> "Model":
        m = Model(self.config, self.ledger, purpose)
        return m

    def _post(self, url: str, headers: dict, payload: dict, timeout: int = 600) -> dict:
        data = json.dumps(payload).encode()
        delay = 2.0
        for attempt in range(6):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                body = e.read()[:600].decode(errors="replace")
                if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < 5:
                    ra = e.headers.get("retry-after") if e.headers else None
                    time.sleep(float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay + random.random())
                    delay = min(delay * 2, 60)
                    continue
                raise ModelError(f"{e.code} from model API: {body}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 5:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise ModelError(f"model API unreachable: {e}") from e
        raise ModelError("model API: retries exhausted")

    def _worst_case(self, system: str, messages: list[dict], max_tokens: int) -> float:
        chars = len(system) + len(json.dumps(messages))
        pin, pout, _ = price(self.config.model)
        return (chars / 3.0) * pin / 1e6 + max_tokens * pout / 1e6

    def chat(self, system: str, messages: list[dict], max_tokens: int | None = None,
             effort: str | None = None, cache: bool = False) -> Reply:
        c = self.config
        max_tokens = max_tokens or c.max_tokens
        if c.provider != "anthropic":
            body = self._post(
                f"{c.base_url}/v1/chat/completions",
                {"authorization": f"Bearer {c.api_key}", "content-type": "application/json"},
                {"model": c.model, "max_completion_tokens": max_tokens,
                 "messages": [{"role": "system", "content": system}] + [
                     {"role": m["role"], "content": _as_text(m["content"])} for m in messages]},
            )
            text = body["choices"][0]["message"]["content"] or ""
            self.calls += 1
            return Reply(text, [{"type": "text", "text": text}], body["choices"][0].get("finish_reason", ""))

        worst = self._worst_case(system, messages, max_tokens)
        self.ledger.reserve(worst)
        payload: dict = {"model": c.model, "max_tokens": max_tokens, "messages": messages}
        payload["system"] = system
        if cache:
            # Automatic caching: the breakpoint moves to the end of the conversation each turn, so a
            # multi-turn loop re-reads its growing prefix at the cache-read rate.
            payload["cache_control"] = {"type": "ephemeral"}
        eff = effort or c.effort
        if eff and c.model.startswith(EFFORT_MODELS):
            payload["output_config"] = {"effort": eff}
        try:
            body = self._post(
                f"{c.base_url}/v1/messages",
                {"x-api-key": c.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                payload,
            )
        except BaseException:
            self.ledger.release(worst)
            raise
        usage = body.get("usage", {}) or {}
        cost = self.ledger.record(c.model, self.purpose, usage, worst)
        self.spent += cost
        self.calls += 1
        content = body.get("content", []) or []
        stop = body.get("stop_reason", "")
        if stop == "refusal":
            det = body.get("stop_details") or {}
            raise ModelRefusal(det.get("category"), det.get("explanation", "") or "")
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        return Reply(text, content, stop, usage, cost)

    def complete(self, system: str, messages: list[dict], **kw) -> str:
        return self.chat(system, messages, **kw).text


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def make_model(model: str | None = None, effort: str | None = None, purpose: str = "") -> Model:
    return Model(ModelConfig.from_env(model, effort), purpose=purpose)
