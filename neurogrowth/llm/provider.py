from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from ..storage.db import Database
from .pricing import estimate_cost

log = logging.getLogger(__name__)
RETRY_STATUS = [408, 500, 502, 503, 504]
PACIFIC = ZoneInfo("America/Los_Angeles")


class LLMUnavailable(RuntimeError):
    pass


class LLMQuotaExhausted(LLMUnavailable):

    def __init__(self, message: str, retry_at: float):
        super().__init__(message)
        self.retry_at = retry_at


def next_pacific_midnight(now: float | None = None) -> float:
    t = datetime.fromtimestamp(now if now is not None else time.time(), PACIFIC)
    return (t.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).timestamp()


class TemplateLLM:

    provider = "none"
    model = None
    fast_model = None

    def __init__(self, reason: str = "disabled"):
        self.reason = reason

    def json(self, system: str, prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        raise LLMUnavailable(f"LLM not available ({self.reason})")


class GeminiLLM:
    provider = "gemini"

    def __init__(self, api_key: str, model: str, fast_model: str | None, db: Database | None = None,
                 timeout_s: float = 180.0, retries: int = 3, daily_budget_usd: float = 0.0,
                 thinking_level: str | None = None, client: Any = None, allow_paid: bool = False,
                 min_interval_s: float = 0.0):
        from google.genai import types

        self._types = types
        self.model = model
        self.fast_model = fast_model or model
        self.db = db
        self.daily_budget_usd = daily_budget_usd
        self.allow_paid = allow_paid
        self.thinking_level = thinking_level
        self.min_interval_s = min_interval_s
        self._last_call = 0.0
        self._pace_lock = threading.Lock()
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=int(timeout_s * 1000),
                retry_options=types.HttpRetryOptions(attempts=retries, initial_delay=1.0, max_delay=30.0,
                                                     http_status_codes=RETRY_STATUS)))
        self.client = client

    def spent_today(self) -> float:
        if self.db is None:
            return 0.0
        day0 = time.time() - (time.time() % 86400)
        return float(self.db.scalar("SELECT COALESCE(SUM(actual_cost_usd),0) FROM llm_calls WHERE ts>=?", (day0,)) or 0)

    def _record(self, **row: Any) -> None:
        if self.db is not None:
            row.setdefault("actual_cost_usd", row.get("cost_usd") if self.allow_paid else 0.0)
            self.db.insert("llm_calls", ts=time.time(), provider=self.provider, **row)

    def quota_state(self) -> dict[str, float]:
        return (self.db.kv_get("llm_quota_locks", {}) if self.db is not None else {}) or {}

    def _lock_model(self, model: str, until: float) -> None:
        if self.db is not None:
            locks = self.quota_state()
            locks[model] = until
            self.db.kv_set("llm_quota_locks", locks)

    def _pace(self) -> None:
        with self._pace_lock:
            wait = self.min_interval_s - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()

    def json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 8192, agent: str = "unknown",
             purpose: str = "", fast: bool = False, post_id: int | None = None) -> dict[str, Any]:
        from google.genai import errors

        model = self.fast_model if fast else self.model
        until = self.quota_state().get(model, 0)
        if until > time.time():
            raise LLMQuotaExhausted(f"free quota for {model} used up until "
                                    f"{datetime.fromtimestamp(until).strftime('%d.%m %H:%M')}", until)
        if self.allow_paid and self.daily_budget_usd > 0 and self.spent_today() >= self.daily_budget_usd:
            raise LLMUnavailable(f"daily LLM budget ${self.daily_budget_usd:.2f} reached")
        t = self._types
        config = t.GenerateContentConfig(
            system_instruction=system, response_mime_type="application/json", response_json_schema=schema,
            max_output_tokens=max_tokens,
            thinking_config=t.ThinkingConfig(thinking_level=self.thinking_level) if self.thinking_level else None)
        base = {"agent": agent, "purpose": purpose, "model": model, "post_id": post_id}
        self._pace()
        t0 = time.perf_counter()
        try:
            resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
        except errors.APIError as exc:
            msg = f"Gemini API {exc.code} {exc.status or ''}: {(exc.message or '')[:300]}".strip()
            self._record(**base, ok=0, error=msg, latency_s=time.perf_counter() - t0)
            if exc.code == 429:
                per_day = "perday" in str(exc.message or "").lower().replace(" ", "") or "PerDay" in json.dumps(exc.details or "")
                retry_at = next_pacific_midnight() if per_day else time.time() + 90
                self._lock_model(model, retry_at)
                raise LLMQuotaExhausted(msg, retry_at) from exc
            raise LLMUnavailable(msg) from exc
        except Exception as exc:
            msg = f"{type(exc).__name__}: {str(exc)[:300]}"
            self._record(**base, ok=0, error=msg, latency_s=time.perf_counter() - t0)
            raise LLMUnavailable(msg) from exc
        latency = time.perf_counter() - t0
        u = getattr(resp, "usage_metadata", None)
        p_tok = int(getattr(u, "prompt_token_count", 0) or 0)
        o_tok = int(getattr(u, "candidates_token_count", 0) or 0)
        th_tok = int(getattr(u, "thoughts_token_count", 0) or 0)
        usage = {"prompt_tokens": p_tok, "output_tokens": o_tok, "thoughts_tokens": th_tok,
                 "cost_usd": estimate_cost(model, p_tok, o_tok + th_tok)}
        text = getattr(resp, "text", None)
        if not text:
            reason = self._why_empty(resp)
            self._record(**base, **usage, ok=0, error=f"empty response: {reason}", latency_s=latency)
            raise LLMUnavailable(f"Gemini returned no text ({reason})")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            self._record(**base, **usage, ok=0, error="invalid JSON", latency_s=latency)
            raise LLMUnavailable("Gemini returned invalid JSON") from exc
        missing = [k for k in schema.get("required", []) if k not in data]
        if missing:
            self._record(**base, **usage, ok=0, error=f"missing fields {missing}", latency_s=latency)
            raise LLMUnavailable(f"Gemini output missing fields {missing}")
        self._record(**base, **usage, ok=1, error=None, latency_s=latency)
        return data

    @staticmethod
    def _why_empty(resp: Any) -> str:
        fb = getattr(resp, "prompt_feedback", None)
        if fb is not None and getattr(fb, "block_reason", None):
            return f"prompt blocked: {fb.block_reason}"
        cands = getattr(resp, "candidates", None) or []
        if cands and getattr(cands[0], "finish_reason", None):
            return f"finish_reason={cands[0].finish_reason}"
        return "unknown"


def make_llm(settings: Any, api_key: str | None, db: Database | None = None) -> GeminiLLM | TemplateLLM:
    if not settings.llm_enabled:
        return TemplateLLM("disabled in settings")
    if not api_key:
        return TemplateLLM("no gemini_api_key in vault")
    allow_paid = bool(getattr(settings, "llm_allow_paid", False))
    free = set(getattr(settings, "llm_free_models", []))
    if not allow_paid:
        for m in (settings.llm_model, settings.llm_fast_model):
            if m and m not in free:
                return TemplateLLM(f"model {m} has no free tier; paid use needs owner approval (NG_LLM_ALLOW_PAID)")
    try:
        return GeminiLLM(api_key, settings.llm_model, settings.llm_fast_model, db=db,
                         timeout_s=settings.llm_timeout_s, retries=settings.llm_max_retries,
                         daily_budget_usd=settings.llm_daily_budget_usd, thinking_level=settings.llm_thinking_level,
                         allow_paid=allow_paid, min_interval_s=getattr(settings, "llm_min_interval_s", 0.0))
    except Exception as exc:
        log.warning("Gemini unavailable, using templates: %s", exc)
        return TemplateLLM(f"init failed: {type(exc).__name__}")
