from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..config import Settings


def run_agent_selftest(settings: Settings, llm: Any = None) -> dict[str, Any]:
    from ..agents.orchestrator import Orchestrator
    from ..core.runtime import Runtime

    with tempfile.TemporaryDirectory(prefix="ng_llmtest_") as tmp:
        s = replace(settings.for_mode("simulation"), data_dir=Path(tmp))
        rt = Runtime.build(s, prefer_connectome=False)
        if llm is not None:
            rt.llm = llm
        try:
            if getattr(rt.llm, "provider", "none") == "none":
                return {"ok": False, "provider": "none", "reason": getattr(rt.llm, "reason", "unavailable"), "agents": []}
            if hasattr(rt.llm, "db"):
                rt.llm.db = rt.db
            orch = Orchestrator(rt)
            a = orch.agents
            plan = {"topic": "security_tools", "media_type": "REELS", "duration": "short", "hook": "step_by_step",
                    "hour_bucket": "16-20", "caption_length": "medium", "language": "tr"}
            post = {"id": 0, "plan": plan, "topic": plan["topic"]}
            item = {"title": "CVE-2026-0001 örnek güvenlik açığı yamalandı", "url": "https://nvd.nist.gov/",
                    "source": "test", "ts": rt.clock.now(), "summary": "", "topics": ["vulnerabilities"]}
            checks = [
                ("manager", "daily_briefing", lambda: orch.briefing()),
                ("research", "analyze_trends", lambda: a["research"]._analyze([item])),
                ("growth", "propose_plans", lambda: a["growth"]._propose_llm(3)),
                ("content", "create_content", lambda: a["content"]._llm(plan, [item], [])),
                ("engagement", "reply_comment", lambda: a["engagement"]._reply_text("question", "Nmap nasıl kurulur?", post)),
                ("analytics", "interpret_performance",
                 lambda: a["analytics"]._interpret(post, {"reach": 1200, "likes": 80, "saved": 25, "shares": 9},
                                                    0.4, {"predicted": 0.1, "rpe": 0.3})),
                ("account", "suggest_profile", lambda: a["account"].suggest_profile({})),
            ]
            results = []
            for agent, purpose, fn in checks:
                error = None
                try:
                    fn()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                row = rt.db.one("SELECT ok, error, prompt_tokens, output_tokens, thoughts_tokens, cost_usd, latency_s, model "
                                "FROM llm_calls WHERE agent=? AND purpose=? ORDER BY id DESC LIMIT 1", (agent, purpose))
                ok = bool(row and row["ok"]) and error is None
                results.append({"agent": agent, "purpose": purpose, "ok": ok,
                                "error": error or (row["error"] if row else "no LLM call was made"),
                                "model": row["model"] if row else None,
                                "tokens": (row["prompt_tokens"] + row["output_tokens"] + row["thoughts_tokens"]) if row else 0,
                                "cost_usd": row["cost_usd"] if row else None,
                                "latency_s": row["latency_s"] if row else None})
            return {"ok": all(r["ok"] for r in results), "provider": rt.llm.provider, "agents": results}
        finally:
            rt.db.close()
