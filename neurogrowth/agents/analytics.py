from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np

from ..brain.reward import IMPORTED_HORIZON
from ..llm.provider import LLMUnavailable
from .base import Agent
from .research import classify_topics

INTERPRET_HORIZON_H = 168
INTERPRET_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["başarılı", "ortalama", "zayıf"]},
                   "what_worked": {"type": "string"}, "what_to_change": {"type": "string"},
                   "next_experiment": {"type": "string"}},
    "required": ["verdict", "what_worked", "what_to_change", "next_experiment"],
    "additionalProperties": False,
}


def _parse_ig_time(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except ValueError:
        return None


def _media_type(m: dict[str, Any]) -> str:
    if m.get("media_product_type") == "STORY":
        return "STORIES"
    if m.get("media_product_type") == "REELS" or m.get("media_type") == "VIDEO":
        return "REELS"
    if m.get("media_type") == "CAROUSEL_ALBUM":
        return "CAROUSEL"
    return "IMAGE"


class AnalyticsAgent(Agent):
    name = "analytics"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {"collect": self.collect, "snapshot_account": self.snapshot_account,
                         "import_history": self.import_history}

    def import_history(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(self.rt.platform, "list_media"):
            return {"skipped": "platform has no media history"}
        imported, updated = 0, 0
        for m in self.rt.platform.list_media(limit=int(payload.get("limit", 30))):
            media_type = _media_type(m)
            caption = m.get("caption") or ""
            row = self.rt.db.one("SELECT id FROM posts WHERE ig_media_id=?", (m["id"],))
            if row is None and caption:
                manual = self.rt.db.one("SELECT id FROM posts WHERE status='ready_manual' AND substr(caption,1,60)=?",
                                        (caption[:60],))
                if manual:
                    ts = _parse_ig_time(m.get("timestamp")) or self.rt.clock.now()
                    self.rt.db.update("posts", "id=?", (manual["id"],), status="published", ig_media_id=m["id"],
                                      published_at=ts)
                    for h in (24, 168, 720):
                        due = max(0.0, ts + h * 3600 - self.rt.clock.now())
                        self.rt.queue.enqueue("analytics", "collect", {"post_id": manual["id"], "horizon_h": h}, delay_s=due)
                    row = manual
            if row is None:
                ts = _parse_ig_time(m.get("timestamp")) or self.rt.clock.now()
                post_id = self.rt.db.insert(
                    "posts", created_at=ts, status="published", media_type=media_type,
                    topic=classify_topics(caption)[0], caption=caption, ig_media_id=m["id"], published_at=ts,
                    plan_json={"imported": True, "permalink": m.get("permalink")})
                imported += 1
            else:
                post_id = row["id"]
                updated += 1
            try:
                metrics = self.rt.platform.media_metrics(m["id"], media_type)
            except Exception as exc:
                self.rt.db.log("warning", self.name, f"insights unavailable for {m['id']}: {exc}")
                continue
            self.rt.db.execute("INSERT OR REPLACE INTO metrics (post_id, horizon_h, collected_at, data_json) VALUES (?,?,?,?)",
                               (post_id, IMPORTED_HORIZON, self.rt.clock.now(), json.dumps(metrics)))
        recent = self.rt.db.all("SELECT id FROM posts WHERE plan_json LIKE '%\"imported\": true%' "
                                "ORDER BY published_at DESC LIMIT 5")
        for r in recent:
            self.rt.queue.enqueue("engagement", "process_comments", {"post_id": r["id"]}, dedupe=True)
        return {"imported": imported, "updated": updated}

    def snapshot_account(self, payload: dict[str, Any]) -> dict[str, Any]:
        prof = self.rt.platform.profile()
        self.rt.db.insert("account_snapshots", ts=self.rt.clock.now(), followers=int(prof.get("followers_count", 0)),
                          follows=prof.get("follows_count"), media_count=prof.get("media_count"), data_json=prof)
        return {"followers": prof.get("followers_count")}

    def _followers_at(self, ts: float) -> int | None:
        row = self.rt.db.one("SELECT followers FROM account_snapshots WHERE ts<=? ORDER BY ts DESC LIMIT 1", (ts,))
        return row["followers"] if row else None

    def _attribute_follows(self, post: dict[str, Any], metrics: dict[str, Any]) -> None:
        before = self._followers_at(post["published_at"])
        if before is None:
            return
        now_f = int(self.rt.platform.profile().get("followers_count", 0))
        window_posts = self.rt.db.all("SELECT id FROM posts WHERE status='published' AND published_at>=? AND published_at<=?",
                                      (post["published_at"] - 86400, self.rt.clock.now()))
        share = 1.0 / max(len(window_posts), 1)
        metrics["follows"] = max(now_f - before, 0) * share
        metrics["follows_estimated"] = True

    def collect(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None or not post["ig_media_id"]:
            raise KeyError(f"post {payload['post_id']} not published")
        h = int(payload["horizon_h"])
        metrics = self.rt.platform.media_metrics(post["ig_media_id"], post["media_type"])
        if "follows" not in metrics:
            self._attribute_follows(post, metrics)
        hist = self.rt.brain.reward_history(h, exclude_post=post["id"])
        frs = [x["follows"] for x in hist if "follows" in x]
        if frs:
            metrics["baseline_follow_rate"] = float(np.median(frs))
        self.rt.db.execute("INSERT OR REPLACE INTO metrics (post_id, horizon_h, collected_at, data_json) VALUES (?,?,?,?)",
                           (post["id"], h, self.rt.clock.now(), json.dumps(metrics)))
        result, rec = self.rt.brain.learn_from_metrics(post["id"], h, metrics)
        plan = post["plan"]
        self.rt.queue.enqueue("growth", "credit", {"proposer": plan.get("proposer", "unknown"), "reward": result.reward})
        text = (f"Post {post['id']} {plan['topic']}/{plan['media_type']}/{plan['hook']}/{plan['duration']}/"
                f"{plan['hour_bucket']} @{h}h: reward {result.reward:+.2f}, predicted {rec['predicted']:+.2f}, "
                f"RPE {rec['rpe']:+.2f}; reach {int(metrics.get('reach', 0))}" +
                (f"; flags {result.flags}" if result.flags else ""))
        self.rt.memory.add("post_outcome", text, salience=min(abs(rec["rpe"]), 2.0) / 2.0 + (0.5 if result.flags else 0),
                           meta={"post_id": post["id"], "horizon_h": h, "reward": result.reward})
        if result.flags:
            self.rt.db.log("warning", self.name, f"integrity flags on post {post['id']}: {result.flags}")
        if h == INTERPRET_HORIZON_H and not result.flags:
            self._interpret(post, metrics, result.reward, rec)
        return {"post_id": post["id"], "horizon_h": h, "reward": result.reward, "rpe": rec["rpe"], "flags": result.flags}

    def _interpret(self, post: dict[str, Any], metrics: dict[str, Any], reward: float, rec: dict[str, Any]) -> None:
        plan = post["plan"]
        facts = {k: metrics.get(k) for k in ("reach", "likes", "comments", "saved", "shares", "follows",
                                             "avg_watch_time_ms", "duration_s") if metrics.get(k) is not None}
        try:
            out = self.rt.llm.json(
                "Instagram performans analistisin. Yalnızca verilen sayılara dayan, tahmini olgu gibi sunma. Kısa ve Türkçe yaz.",
                f"Gönderi: konu={plan.get('topic')}, format={plan.get('media_type')}, süre={plan.get('duration')}, "
                f"açılış={plan.get('hook')}, saat={plan.get('hour_bucket')}\n7 günlük metrikler: {facts}\n"
                f"Ödül {reward:+.2f} (0 = hesabın ortalaması), beyin tahmini {rec['predicted']:+.2f}.",
                INTERPRET_SCHEMA, max_tokens=1500, agent=self.name, purpose="interpret_performance", post_id=post["id"])
        except LLMUnavailable:
            return
        text = (f"Gönderi {post['id']} değerlendirmesi ({out['verdict']}): işe yarayan: {out['what_worked']}; "
                f"değişmeli: {out['what_to_change']}; sonraki deney: {out['next_experiment']}")
        self.rt.memory.add("insight", text, salience=0.6 + min(abs(rec["rpe"]), 1.0) * 0.4,
                           meta={"post_id": post["id"], "source": "gemini"}, long_term=abs(rec["rpe"]) > 1.0)
