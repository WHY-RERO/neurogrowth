from __future__ import annotations

import time
from typing import Any

from ..brain.consolidation import run_consolidation
from ..core.runtime import Runtime
from ..llm.provider import LLMQuotaExhausted, LLMUnavailable
from .account import AccountAgent
from .analytics import AnalyticsAgent
from .base import Agent
from .content import ContentAgent
from .engagement import EngagementAgent
from .growth import GrowthAgent
from .media import MediaAgent, QualityAgent, ReviewAgent
from .research import ResearchAgent

STALE_AFTER_S = 15 * 60
PERIODIC = {
    "snapshot": ("analytics", "snapshot_account", 6 * 3600),
    "trends": ("research", "scan_trends", 12 * 3600),
    "security": ("account", "security_check", 24 * 3600),
}
SLEEP_INTERVAL_S = 24 * 3600
PROFILE_SUGGEST_INTERVAL_S = 7 * 86400
BRIEFING_SCHEMA = {
    "type": "object",
    "properties": {"headline": {"type": "string"}, "summary": {"type": "string"},
                   "risks": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
                   "next_actions": {"type": "array", "maxItems": 4, "items": {"type": "string"}}},
    "required": ["headline", "summary", "risks", "next_actions"],
    "additionalProperties": False,
}


class Orchestrator:
    name = "manager"

    def __init__(self, rt: Runtime, agents: list[Agent] | None = None):
        self.rt = rt
        agents = agents or [ResearchAgent(rt), GrowthAgent(rt), ContentAgent(rt), AccountAgent(rt),
                            AnalyticsAgent(rt), EngagementAgent(rt), ReviewAgent(rt), MediaAgent(rt), QualityAgent(rt)]
        self.agents: dict[str, Agent] = {a.name: a for a in agents}
        self.rt.queue.recover_stuck(older_than_s=0)

    def health_check(self) -> list[str]:
        problems = []
        now = self.rt.clock.now()
        for row in self.rt.db.all("SELECT * FROM agent_status"):
            if row["agent"] not in self.agents:
                continue
            if row["status"] == "running" and now - row["last_heartbeat"] > STALE_AFTER_S:
                self.rt.db.update("agent_status", "agent=?", (row["agent"],), status="stale")
                problems.append(f"{row['agent']} stale (no heartbeat for {(now - row['last_heartbeat'])/60:.0f} min)")
            total = row["successes"] + row["failures"]
            if total >= 10 and row["failures"] / total > 0.3:
                problems.append(f"{row['agent']} failure rate {row['failures']/total:.0%}: {row['last_error']}")
        for p in problems:
            self.rt.db.log("error", self.name, p)
        return problems

    def _due(self, key: str, interval: float) -> bool:
        last = self.rt.db.kv_get(f"last_run:{key}", 0)
        if self.rt.clock.now() - last >= interval:
            self.rt.db.kv_set(f"last_run:{key}", self.rt.clock.now())
            return True
        return False

    def _plan_today(self) -> None:
        now = self.rt.clock.now()
        lt = time.localtime(now)
        day0 = now - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)
        planned = self.rt.db.scalar("SELECT COUNT(*) FROM posts WHERE created_at>=? AND status!='rejected'", (day0,)) or 0
        pending = self.rt.db.scalar("SELECT COUNT(*) FROM tasks WHERE kind='plan_post' AND status IN ('pending','running')") or 0
        target = min(int(self.rt.db.kv_get("posts_per_day", 1)), self.rt.settings.max_posts_per_day)
        if planned + pending < target:
            self.rt.queue.enqueue("growth", "plan_post", {})

    def schedule(self) -> None:
        for key, (agent, kind, interval) in PERIODIC.items():
            if self._due(key, interval):
                self.rt.queue.enqueue(agent, kind, {}, dedupe=True)
        if self.rt.settings.mode == "live" and self._due("history", 24 * 3600):
            self.rt.queue.enqueue("analytics", "import_history", {}, dedupe=True)
        if self.rt.db.scalar("SELECT COUNT(*) FROM competitors") and self._due("competitors", 24 * 3600):
            self.rt.queue.enqueue("research", "scan_competitors", {}, dedupe=True)
        if self._due("calendar", 7 * 86400) and self.rt.db.scalar("SELECT COUNT(*) FROM posts"):
            self.rt.queue.enqueue("growth", "weekly_calendar", {}, dedupe=True)
        if self._due("profile_suggest", PROFILE_SUGGEST_INTERVAL_S) and self.rt.db.scalar(
                "SELECT COUNT(*) FROM posts WHERE status='published'"):
            self.rt.queue.enqueue("account", "suggest_profile", {}, dedupe=True)
        self._plan_today()
        if self._due("sleep", SLEEP_INTERVAL_S) and (self.rt.db.scalar("SELECT COUNT(*) FROM rewards") or 0) > 0:
            self.sleep()
            self.briefing()

    def briefing(self) -> dict[str, Any] | None:
        since = self.rt.clock.now() - 86400
        decisions = self.rt.db.all("SELECT agent, decision, rationale FROM decisions WHERE ts>? ORDER BY id DESC LIMIT 20",
                                   (time.time() - 86400,))
        rewards = self.rt.db.all("SELECT post_id, horizon_h, reward, rpe, flags_json FROM rewards WHERE ts>? ORDER BY id",
                                 (time.time() - 86400,))
        errors = self.rt.db.all("SELECT source, message FROM event_log WHERE level='error' AND ts>? LIMIT 10",
                                (time.time() - 86400,))
        snaps = self.rt.db.all("SELECT followers FROM account_snapshots WHERE ts>? ORDER BY ts", (since,))
        facts = {
            "takipçi": [snaps[0]["followers"], snaps[-1]["followers"]] if snaps else None,
            "kararlar": [f"{d['agent']}: {d['decision']}" for d in decisions],
            "ödüller": [f"gönderi {r['post_id']} {r['horizon_h']}sa ödül {r['reward']:+.2f} hata {r['rpe']:+.2f} {r['flags'] or ''}"
                        for r in rewards],
            "hatalar": [f"{e['source']}: {e['message'][:160]}" for e in errors],
            "bekleyen_onay": self.rt.db.scalar("SELECT COUNT(*) FROM approvals WHERE status='pending'"),
        }
        try:
            out = self.rt.llm.json(
                "Bir Instagram büyüme sisteminin yönetici ajanısın. Sahibine son 24 saati kısa, dürüst ve Türkçe özetle. "
                "Yalnızca verilen olgulara dayan; sorun yoksa uydurma.", str(facts), BRIEFING_SCHEMA,
                max_tokens=2000, agent=self.name, purpose="daily_briefing")
        except LLMUnavailable as exc:
            self.rt.db.log("info", self.name, f"daily briefing skipped: {exc}")
            return None
        out["ts"] = self.rt.clock.now()
        self.rt.db.kv_set("daily_briefing", out)
        self.rt.db.decision(self.name, "daily_briefing", out["headline"], out)
        return out

    def sleep(self) -> dict[str, Any]:
        report = run_consolidation(self.rt.brain, self.rt.memory)
        self.rt.db.log("info", self.name, f"sleep cycle: replayed {report['replayed']}, "
                                          f"{report['strategies_updated']} strategies, dedup {report['deduplicated']}")
        return report

    def dispatch(self, limit: int = 50) -> dict[str, int]:
        stats = {"done": 0, "retry": 0, "dead": 0}
        for task in self.rt.queue.due(limit):
            agent = self.agents.get(task["agent"])
            if agent is None:
                self.rt.queue.fail(task, ValueError(f"unknown agent {task['agent']}"), retryable=False)
                stats["dead"] += 1
                continue
            try:
                agent.run(task)
            except LLMQuotaExhausted as exc:
                self.rt.queue.defer(task, exc.retry_at, str(exc))
                stats.setdefault("deferred", 0)
                stats["deferred"] += 1
                notice = self.rt.db.kv_get("llm_quota_notice")
                if not notice or notice.get("until") != exc.retry_at:
                    self.rt.db.kv_set("llm_quota_notice", {"until": exc.retry_at, "message": str(exc)[:300]})
                    self.rt.db.log("warning", "manager", f"Ücretsiz Gemini kotası doldu; {task['kind']} görevi "
                                   f"kota yenilenene kadar bekletiliyor (ücretli modele geçilmedi). {str(exc)[:160]}")
            except Exception as exc:
                outcome = self.rt.queue.fail(task, exc, retryable=agent.is_retryable(exc))
                stats[outcome] += 1
                self.rt.db.log("error" if outcome == "dead" else "warning", agent.name,
                               f"task {task['id']} {task['kind']} {outcome}: {type(exc).__name__}: {exc}")
            else:
                self.rt.queue.complete(task["id"])
                stats["done"] += 1
        return stats

    def tick(self) -> dict[str, Any]:
        self.rt.queue.recover_stuck()
        problems = self.health_check()
        self.schedule()
        stats = self.dispatch()
        for _ in range(3):
            more = self.dispatch()
            if not any(more.values()):
                break
            for k in stats:
                stats[k] += more[k]
        self.rt.db.upsert("agent_status", "agent", agent=self.name, status="idle", last_heartbeat=self.rt.clock.now())
        return {"tasks": stats, "problems": problems}

    def approve(self, approval_id: int, approved: bool, note: str = "") -> dict[str, Any]:
        row = self.rt.approvals.decide(approval_id, approved, note)
        if approved and row["action"] in ("publish_post", "profile_update"):
            self.rt.queue.enqueue("account", "execute_approved", {"approval_id": approval_id})
        if not approved and row["action"] == "publish_post":
            self.rt.db.update("posts", "id=?", (row["payload"]["post_id"],), status="rejected")
            post = self.rt.db.one("SELECT plan_json FROM posts WHERE id=?", (row["payload"]["post_id"],))
            if post:
                self.rt.brain.mb.learn(post["plan"]["brain"]["kc"], 24, -0.5, lr_scale=0.5)
                self.rt.brain.save()
        return row

    def agent_report(self) -> list[dict[str, Any]]:
        rows = self.rt.db.all("SELECT * FROM agent_status ORDER BY agent")
        strat = self.rt.db.kv_get("strategist_stats", {})
        for r in rows:
            total = r["successes"] + r["failures"]
            r["error_rate"] = (r["failures"] / total) if total else 0.0
            r["avg_runtime_s"] = (r["total_runtime_s"] / total) if total else 0.0
            if r["agent"] == "growth":
                r["strategists"] = strat
        return rows
