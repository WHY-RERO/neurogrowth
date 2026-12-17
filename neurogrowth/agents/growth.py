from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..brain.encoder import CATEGORICAL, HOUR_BUCKETS
from ..llm.provider import LLMUnavailable
from .base import Agent

BASE_STRATEGISTS = ["explorer", "exploiter", "trend_chaser", "mutator"]
LLM_STRATEGIST = "gemini"
PLAN_FIELDS = ["topic", "media_type", "duration", "hook", "hour_bucket", "caption_length"]
LLM_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "strategy_note": {"type": "string"},
        "plans": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
            "type": "object",
            "properties": {**{k: {"type": "string", "enum": CATEGORICAL[k]} for k in PLAN_FIELDS},
                           "rationale": {"type": "string"}},
            "required": PLAN_FIELDS + ["rationale"], "additionalProperties": False}},
    },
    "required": ["strategy_note", "plans"],
    "additionalProperties": False,
}
CALENDAR_SCHEMA = {
    "type": "object",
    "properties": {"days": {"type": "array", "minItems": 7, "maxItems": 7, "items": {
        "type": "object", "properties": {"title": {"type": "string"}, "hook": {"type": "string"},
                                         "outline": {"type": "string"}},
        "required": ["title", "hook", "outline"], "additionalProperties": False}}},
    "required": ["days"],
    "additionalProperties": False,
}
EXPERIMENT_SCHEMA = {"type": "object", "properties": {"interpretation": {"type": "string"},
                                                      "recommendation": {"type": "string"}},
                     "required": ["interpretation", "recommendation"], "additionalProperties": False}
N_CANDIDATES = 48
EXPERIMENT_FACTORS = ["hook", "duration", "caption_length", "hour_bucket"]
EXPERIMENT_POSTS_PER_ARM = 6
VIDEO_TYPES = {"REELS", "STORIES"}


class GrowthAgent(Agent):
    name = "growth"

    def __init__(self, rt):
        super().__init__(rt)
        self.rng = np.random.default_rng(rt.settings.brain_seed + 101)
        self.handlers = {"plan_post": self.plan_post, "credit": self.credit, "weekly_calendar": self.weekly_calendar}

    def _trend(self) -> dict[str, float]:
        tr = self.rt.db.kv_get("trends")
        return tr["scores"] if tr else {}

    def _freshness(self, topic: str) -> float:
        recent = self.rt.db.all("SELECT topic FROM posts WHERE status IN ('scheduled','published') ORDER BY id DESC LIMIT 5")
        return 1.0 - sum(r["topic"] == topic for r in recent) / 5.0

    def _finish(self, plan: dict[str, Any], proposer: str) -> dict[str, Any]:
        if plan["media_type"] not in VIDEO_TYPES:
            plan["duration"] = "none"
        elif plan["duration"] == "none":
            plan["duration"] = "medium"
        trend = self._trend()
        plan["trend_score"] = float(trend.get(plan["topic"], 0.3))
        plan["topic_freshness"] = self._freshness(plan["topic"])
        plan["weekend"] = 1.0 if time.localtime(self.rt.clock.now()).tm_wday >= 5 else 0.0
        plan["proposer"] = proposer
        return plan

    def _random_plan(self) -> dict[str, Any]:
        p = {k: str(self.rng.choice(v)) for k, v in CATEGORICAL.items()}
        p["language"] = "tr"
        return p

    @property
    def strategists(self) -> list[str]:
        llm_on = getattr(self.rt.llm, "provider", "none") != "none"
        return BASE_STRATEGISTS + ([LLM_STRATEGIST] if llm_on else [])

    def _llm_context(self) -> str:
        best = self.rt.db.all("SELECT key, value, n FROM strategies WHERE n>=2 ORDER BY value DESC LIMIT 8")
        worst = self.rt.db.all("SELECT key, value, n FROM strategies WHERE n>=2 ORDER BY value ASC LIMIT 5")
        recent = self.rt.db.all("SELECT p.topic, p.media_type, p.plan_json, MAX(r.horizon_h) h, r.reward FROM posts p "
                                "JOIN rewards r ON r.post_id=p.id GROUP BY p.id ORDER BY p.id DESC LIMIT 10")
        ta = self.rt.db.kv_get("trend_analysis") or {}
        exps = self.rt.db.all("SELECT factor, result_json FROM experiments WHERE status='concluded' ORDER BY id DESC LIMIT 3")
        fmt = lambda rows: "\n".join(f"- {r['key']}: ortalama ödül {r['value']:+.2f} ({r['n']} gönderi)" for r in rows) or "- (henüz yok)"
        rec = "\n".join(f"- {r['topic']}/{r['media_type']}/{r['plan'].get('hook')}/{r['plan'].get('hour_bucket')}: ödül {r['reward']:+.2f}"
                         for r in recent) or "- (henüz ölçülmüş gönderi yok)"
        opp = "\n".join(f"- {o['topic']}: {o['angle']} ({o['why_now']})" for o in ta.get("opportunities", [])) or "- (yok)"
        ex = "\n".join(f"- {e['factor']}: {e['result'].get('means')} kazanan={e['result'].get('winner')}" for e in exps) or "- (yok)"
        ci = self.rt.db.kv_get("competitor_insights") or {}
        comp = "\n".join(f"- {o['topic']}/{o['format']}: {o['idea']}" for o in ci.get("opportunities", [])) or "- (rakip verisi yok)"
        return (f"İşe yarayan stratejiler:\n{fmt(best)}\nİşe yaramayanlar:\n{fmt(worst)}\n"
                f"Son gönderiler (0 = hesabın ortalaması):\n{rec}\nTrend fırsatları:\n{opp}\nA/B sonuçları:\n{ex}\n"
                f"Rakiplerin az işlediği alanlar (kopyalama, özgün açı bul):\n{comp}")

    def _propose_llm(self, n: int) -> list[dict[str, Any]]:
        try:
            out = self.rt.llm.json(
                "Türkçe siber güvenlik Instagram hesabı için büyüme stratejistisin. Amaç gerçek, aktif ve ilgili "
                "takipçi kazanmak. Verilere dayan; hem kanıtlanmışı geliştiren hem de yeni bir şey deneyen planlar öner.",
                self._llm_context() + f"\n\n{min(n, 6)} farklı gönderi planı öner.", LLM_PLAN_SCHEMA,
                max_tokens=4000, agent=self.name, purpose="propose_plans")
        except LLMUnavailable:
            return self._propose("explorer", n)
        self.rt.db.kv_set("last_strategy_note", {"ts": self.rt.clock.now(), "note": out["strategy_note"]})
        plans = []
        for item in out["plans"][:n]:
            p = {k: item[k] for k in PLAN_FIELDS}
            p["language"] = "tr"
            p["llm_rationale"] = item["rationale"]
            plans.append(self._finish(p, LLM_STRATEGIST))
        return plans

    def _propose(self, strategist: str, n: int) -> list[dict[str, Any]]:
        if strategist == LLM_STRATEGIST:
            return self._propose_llm(n)
        out = []
        proven = self.rt.db.all("SELECT key FROM strategies WHERE status IN ('proven','promising') ORDER BY value DESC LIMIT 10")
        trend = self._trend()
        for _ in range(n):
            p = self._random_plan()
            if strategist == "exploiter" and proven:
                key = proven[int(self.rng.integers(0, len(proven)))]["key"]
                for part in key.split("|"):
                    k, v = part.split("=", 1)
                    if k in CATEGORICAL and v in CATEGORICAL[k]:
                        p[k] = v
            elif strategist == "trend_chaser" and trend:
                topics, w = zip(*trend.items())
                w = np.array(w) + 1e-3
                p["topic"] = str(self.rng.choice(topics, p=w / w.sum()))
                p["hook"] = str(self.rng.choice(["news_flash", "shocking_stat", "question"]))
            elif strategist == "mutator":
                best = self.rt.db.one("SELECT p.plan_json FROM posts p JOIN rewards r ON r.post_id=p.id "
                                      "ORDER BY r.reward DESC LIMIT 1")
                if best:
                    p = {k: best["plan"][k] for k in CATEGORICAL}
                    k = str(self.rng.choice(list(CATEGORICAL)))
                    p[k] = str(self.rng.choice(CATEGORICAL[k]))
            out.append(self._finish(p, strategist))
        return out

    def _allocation(self) -> dict[str, int]:
        stats = self.rt.db.kv_get("strategist_stats", {})
        names = self.strategists
        prefs = np.array([stats.get(s, {}).get("mean", 0.0) for s in names])
        w = np.exp(prefs / 0.5)
        w = w / w.sum()
        base = 6
        extra = N_CANDIDATES - base * len(names)
        alloc = {s: base + int(round(extra * wi)) for s, wi in zip(names, w)}
        if LLM_STRATEGIST in alloc:
            alloc[LLM_STRATEGIST] = min(alloc[LLM_STRATEGIST], 6)
        return alloc

    def _active_experiment(self) -> dict[str, Any] | None:
        exp = self.rt.db.one("SELECT * FROM experiments WHERE status='running' ORDER BY id DESC LIMIT 1")
        if exp is None:
            n_posts = self.rt.db.scalar("SELECT COUNT(*) FROM posts WHERE status='published'") or 0
            done = self.rt.db.scalar("SELECT COUNT(*) FROM experiments") or 0
            if n_posts >= 10 and n_posts // 25 >= done:
                factor = EXPERIMENT_FACTORS[done % len(EXPERIMENT_FACTORS)]
                arms = list(self.rng.choice([v for v in CATEGORICAL[factor] if v != "none"], size=2, replace=False))
                eid = self.rt.db.insert("experiments", created_at=self.rt.clock.now(), factor=factor,
                                        variants_json=[str(a) for a in arms], status="running")
                self.rt.db.decision(self.name, f"start_experiment:{factor}", f"A/B {arms}", {"id": eid})
                exp = self.rt.db.one("SELECT * FROM experiments WHERE id=?", (eid,))
        return exp

    def conclude_experiments(self) -> None:
        for exp in self.rt.db.all("SELECT * FROM experiments WHERE status='running'"):
            res = {}
            for arm in exp["variants"]:
                rows = self.rt.db.all("SELECT MAX(r.horizon_h) h, r.reward FROM rewards r JOIN posts p ON p.id=r.post_id "
                                      "WHERE p.experiment_id=? AND p.variant=? GROUP BY r.post_id", (exp["id"], arm))
                res[arm] = [r["reward"] for r in rows]
            if all(len(v) >= EXPERIMENT_POSTS_PER_ARM for v in res.values()):
                a, b = (np.array(res[k]) for k in exp["variants"])
                se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) or 1e-9
                t = float((a.mean() - b.mean()) / se)
                winner = exp["variants"][0] if t > 0 else exp["variants"][1]
                result = {"means": {k: float(np.mean(v)) for k, v in res.items()}, "t": t,
                          "winner": winner if abs(t) > 2.0 else None, "n": {k: len(v) for k, v in res.items()}}
                try:
                    llm = self.rt.llm.json(
                        "Bir A/B testini istatistik bilen bir büyüme analisti gibi yorumla. |t|<2 ise farkın "
                        "rastlantı olabileceğini açıkça söyle. Kısa ve Türkçe yaz.",
                        f"Değişken: {exp['factor']}\nKollar ve ortalama ödüller (0 = hesabın ortalaması): {result['means']}\n"
                        f"Gönderi sayıları: {result['n']}\nt istatistiği: {t:.2f}", EXPERIMENT_SCHEMA,
                        max_tokens=1500, agent=self.name, purpose="evaluate_experiment")
                    result.update(llm)
                except LLMUnavailable:
                    pass
                self.rt.db.update("experiments", "id=?", (exp["id"],), status="concluded", result_json=result)
                self.rt.memory.add("insight", f"A/B {exp['factor']}: {result['means']} t={t:.2f} winner={result['winner']}",
                                   salience=1.0 if result["winner"] else 0.5, long_term=bool(result["winner"]))
                self.rt.db.decision(self.name, f"conclude_experiment:{exp['factor']}", str(result), result)

    def plan_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.conclude_experiments()
        alloc = self._allocation()
        candidates = [p for s, n in alloc.items() for p in self._propose(s, n)]
        exp = self._active_experiment()
        arm = None
        if exp:
            used = self.rt.db.scalar("SELECT COUNT(*) FROM posts WHERE experiment_id=?", (exp["id"],)) or 0
            arm = exp["variants"][used % 2]
            for c in candidates:
                c[exp["factor"]] = arm
                if exp["factor"] == "duration":
                    c["media_type"] = "REELS"
                self._finish(c, c["proposer"])
        ranked = self.rt.brain.rank(candidates)
        plan, val = ranked[0]
        self.rt.brain.commit(val)
        plan["brain"] = val.to_dict()
        runner_up = ranked[1][1].score if len(ranked) > 1 else None
        when = self._next_slot(plan["hour_bucket"])
        post_id = self.rt.db.insert(
            "posts", created_at=self.rt.clock.now(), status="draft", media_type=plan["media_type"],
            topic=plan["topic"], plan_json=plan, scheduled_at=when, brain_value=val.value,
            experiment_id=exp["id"] if exp else None, variant=arm)
        self.rt.db.decision(self.name, f"plan_post:{post_id}",
                            f"{plan['topic']}/{plan['media_type']}/{plan['hook']} by {plan['proposer']} "
                            f"value={val.value:+.3f} novelty={val.novelty:.2f} score={val.score:+.3f} (runner-up {runner_up})",
                            {"allocation": alloc, "experiment": exp["factor"] if exp else None})
        if plan["proposer"] == LLM_STRATEGIST:
            self.rt.db.execute("UPDATE llm_calls SET post_id=? WHERE id=(SELECT MAX(id) FROM llm_calls "
                               "WHERE agent='growth' AND purpose='propose_plans' AND ok=1)", (post_id,))
        self.rt.queue.enqueue("content", "create_content", {"post_id": post_id})
        return {"post_id": post_id, "plan": {k: plan[k] for k in CATEGORICAL}, "value": val.value}

    def weekly_calendar(self, payload: dict[str, Any]) -> dict[str, Any]:
        days, prev_topic = [], None
        day0 = self.rt.clock.now()
        live_rng, self.rng = self.rng, np.random.default_rng(int(day0))
        try:
            for d in range(7):
                cands = [p for s, n in self._allocation().items() if s != LLM_STRATEGIST for p in self._propose(s, n)]
                ranked = self.rt.brain.rank(cands, explore=False)
                plan, val = next(((p, v) for p, v in ranked if p["topic"] != prev_topic), ranked[0])
                prev_topic = plan["topic"]
                days.append({"date": time.strftime("%Y-%m-%d", time.localtime(day0 + d * 86400)),
                             "plan": {k: plan[k] for k in PLAN_FIELDS}, "value": val.value, "proposer": plan["proposer"]})
        finally:
            self.rng = live_rng
        try:
            ideas = self.rt.llm.json(
                "Türkçe siber güvenlik Instagram hesabı için haftalık içerik editörüsün. Her gün için verilen plana uygun, "
                "özgün ve etik bir içerik fikri yaz. Rakip içeriği kopyalama.",
                self._llm_context() + "\n\nHaftanın planları:\n" + "\n".join(
                    f"{i + 1}. {d['date']}: {d['plan']}" for i, d in enumerate(days)),
                CALENDAR_SCHEMA, max_tokens=3000, agent=self.name, purpose="weekly_calendar")
            for d, idea in zip(days, ideas["days"]):
                d["idea"] = idea
        except LLMUnavailable:
            pass
        cal = {"created_at": self.rt.clock.now(), "days": days}
        self.rt.db.kv_set("content_calendar", cal)
        self.rt.db.decision(self.name, "weekly_calendar", f"{len(days)} günlük takvim hazırlandı")
        return {"days": len(days)}

    def _next_slot(self, bucket: str) -> float:
        now = self.rt.clock.now()
        start_h = HOUR_BUCKETS.index(bucket) * 4 + 1
        lt = time.localtime(now)
        day0 = now - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)
        t = day0 + start_h * 3600
        return t if t > now + 600 else t + 86400

    def credit(self, payload: dict[str, Any]) -> dict[str, Any]:
        stats = self.rt.db.kv_get("strategist_stats", {})
        s = stats.setdefault(payload["proposer"], {"n": 0, "mean": 0.0})
        s["n"] += 1
        s["mean"] += (payload["reward"] - s["mean"]) / min(s["n"], 30)
        self.rt.db.kv_set("strategist_stats", stats)
        return s
