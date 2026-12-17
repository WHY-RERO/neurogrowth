import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from neurogrowth.agents.orchestrator import Orchestrator
from neurogrowth.api.server import Engine, create_app
from neurogrowth.core.clock import SimClock
from neurogrowth.core.runtime import Runtime
from neurogrowth.instagram.simulator import AudienceSimulator
from neurogrowth.llm.pricing import estimate_cost, price_for
from neurogrowth.llm.provider import GeminiLLM, LLMUnavailable, TemplateLLM, make_llm
from neurogrowth.llm.selftest import run_agent_selftest

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "message": {"type": "string"}},
          "required": ["ok", "message"], "additionalProperties": False}


def synth(schema, rng, key=""):
    t = schema.get("type")
    if "enum" in schema:
        return str(rng.choice(schema["enum"]))
    if t == "object":
        return {k: synth(v, rng, k) for k, v in schema["properties"].items()}
    if t == "array":
        n = max(schema.get("minItems", 1), min(schema.get("maxItems", 3), 3))
        return [synth(schema["items"], rng, key) for _ in range(n)]
    if t == "boolean":
        return True
    if t in ("number", "integer"):
        return 1
    if key == "caption":
        return "Siber güvenlikte bugün öğrenilecek pratik bir konu. " * 5 + "⚠️ Yalnızca izinli sistemlerde uygulayın."
    if key == "hashtags":
        return "#siberguvenlik"
    if key == "bio":
        return "Siber güvenlik, etik hacking ve Linux üzerine anlaşılır Türkçe içerikler."
    return f"örnek {key or 'metin'}"


class FakeModels:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = []
        self.rng = np.random.default_rng(0)

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.mode == "api_error":
            raise errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}})
        usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=300)
        if self.mode == "empty":
            return SimpleNamespace(text=None, usage_metadata=usage, prompt_feedback=None,
                                   candidates=[SimpleNamespace(finish_reason="SAFETY")])
        if self.mode == "missing":
            return SimpleNamespace(text=json.dumps({"ok": True}), usage_metadata=usage)
        return SimpleNamespace(text=json.dumps(synth(config.response_json_schema, self.rng)), usage_metadata=usage)


def fake_gemini(db=None, mode="ok", budget=0.0, allow_paid=False, model="gemini-3.8-flash"):
    client = SimpleNamespace(models=FakeModels(mode))
    return GeminiLLM("unused", model, "gemini-3.8-flash", db=db, daily_budget_usd=budget, client=client,
                     allow_paid=allow_paid)


def test_success_parses_and_accounts(rt):
    llm = fake_gemini(rt.db, model="gemini-4-argon", allow_paid=True)
    out = llm.json("sys", "prompt", SCHEMA, agent="research", purpose="t", post_id=7)
    assert out["ok"] is True
    call = llm.client.models.calls[0]
    assert call["model"] == "gemini-4-argon"
    assert call["config"].system_instruction == "sys" and call["config"].response_json_schema == SCHEMA
    assert call["config"].response_mime_type == "application/json"
    row = rt.db.one("SELECT * FROM llm_calls")
    assert row["ok"] == 1 and row["agent"] == "research" and row["post_id"] == 7
    assert row["prompt_tokens"] == 1000 and row["output_tokens"] == 200 and row["thoughts_tokens"] == 300
    assert row["cost_usd"] == pytest.approx(estimate_cost("gemini-4-argon", 1000, 500))
    llm.json("s", "p", SCHEMA, agent="engagement", fast=True)
    assert llm.client.models.calls[1]["model"] == "gemini-3.8-flash"


@pytest.mark.parametrize("mode,needle", [("api_error", "429"), ("empty", "SAFETY"), ("missing", "missing fields")])
def test_failures_raise_and_are_logged(rt, mode, needle):
    llm = fake_gemini(rt.db, mode=mode)
    with pytest.raises(LLMUnavailable) as e:
        llm.json("s", "p", SCHEMA, agent="content")
    assert needle in str(e.value)
    row = rt.db.one("SELECT ok, error FROM llm_calls")
    assert row["ok"] == 0 and needle in row["error"]


def test_daily_budget_stops_calls(rt):
    llm = fake_gemini(rt.db, budget=0.001, allow_paid=True)
    llm.json("s", "p", SCHEMA)
    with pytest.raises(LLMUnavailable, match="budget"):
        llm.json("s", "p", SCHEMA)
    assert len(llm.client.models.calls) == 1


def test_make_llm_without_key_or_disabled(settings):
    settings.llm_enabled = True
    assert make_llm(settings, None).reason == "no gemini_api_key in vault"
    settings.llm_enabled = False
    assert isinstance(make_llm(settings, "AIzaFAKEKEY0123456789"), TemplateLLM)
    settings.llm_enabled = True
    real = make_llm(settings, "AIzaFAKEKEY0123456789")
    assert isinstance(real, GeminiLLM) and real.model == settings.llm_model


def test_pricing_periods():
    nov = 1_794_700_000
    dec = 1_796_500_000
    assert price_for("gemini-4-argon", nov) == (2.0, 10.0)
    assert price_for("gemini-4-argon", dec) == (4.0, 20.0)
    assert price_for("unknown-model") is None and estimate_cost("unknown-model", 1, 1) is None


def test_every_agent_answers_through_gemini(settings):
    result = run_agent_selftest(settings, llm=fake_gemini())
    assert result["provider"] == "gemini"
    assert {r["agent"] for r in result["agents"]} == {"manager", "research", "growth", "content", "engagement",
                                                      "analytics", "account"}
    assert result["ok"], [r for r in result["agents"] if not r["ok"]]


def test_selftest_without_key_is_controlled(settings):
    settings.llm_enabled = True
    r = run_agent_selftest(settings)
    assert r == {"ok": False, "provider": "none", "reason": "no gemini_api_key in vault", "agents": []}


def test_simulation_with_gemini_keeps_brain_learning(settings):
    clock = SimClock(1_767_225_600.0)
    rt = Runtime.build(settings, clock=clock, platform=AudienceSimulator(clock, seed=5), prefer_connectome=False,
                       autopublish=True)
    rt.llm = fake_gemini(rt.db)
    rt.db.kv_set("posts_per_day", 1)
    orch = Orchestrator(rt)
    for _ in range(24 * 21):
        orch.tick()
        clock.advance(3600)
    agents = {r["agent"] for r in rt.db.all("SELECT DISTINCT agent FROM llm_calls WHERE ok=1")}
    assert {"manager", "research", "growth", "content", "analytics", "account"} <= agents
    assert rt.db.scalar("SELECT COUNT(*) FROM tasks WHERE status='dead'") == 0
    assert rt.brain.mb.updates > 10
    assert rt.db.scalar("SELECT COUNT(*) FROM strategies") > 0
    assert "gemini" in rt.db.kv_get("strategist_stats", {}) or \
        rt.db.scalar("SELECT COUNT(*) FROM posts WHERE plan_json LIKE '%\"proposer\": \"gemini\"%'") == 0
    assert rt.db.kv_get("daily_briefing")["headline"]
    gens = {r["plan"].get("content", {}).get("generator") for r in rt.db.all("SELECT plan_json FROM posts")}
    assert "gemini" in gens
    assert rt.db.scalar("SELECT COUNT(*) FROM approvals WHERE action='profile_update'") >= 1
    rt.db.close()


def test_panel_llm_endpoints(rt, monkeypatch):
    engine = Engine(rt)
    client = TestClient(create_app(engine))
    st = client.get("/api/llm/status").json()
    assert st["provider"] == "gemini" and not st["active"] and st["connection"] == "kapalı" and not st["key_present"]
    assert client.post("/api/llm/test").json()["ok"] is False
    assert client.post("/api/llm", json={"enabled": True, "api_key": "bad key"}).status_code == 400
    r = client.post("/api/llm", json={"enabled": True, "api_key": "AIzaFAKEKEY0123456789abc"}).json()
    assert r["enabled"] is True
    assert b"AIzaFAKEKEY" not in rt.settings.vault_path.read_bytes()
    engine.rt.llm = fake_gemini(engine.rt.db)
    ok = client.post("/api/llm/test").json()
    assert ok["ok"] is True
    st = client.get("/api/llm/status").json()
    assert st["active"] and st["key_present"] and st["connection"] == "bağlı"
    assert st["today"]["calls"] == 1 and st["today"]["cost_usd"] > 0
    assert "AIzaFAKEKEY" not in json.dumps(st) and "AIzaFAKEKEY" not in json.dumps(client.get("/api/account").json())
