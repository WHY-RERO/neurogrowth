from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.clock import Clock
from ..brain.encoder import CATEGORICAL
from .base import PlatformError


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class AudienceSimulator:
    name = "simulator"

    def __init__(self, clock: Clock, seed: int = 42, followers: int = 1200, fraud_rate: float = 0.0,
                 spam_rate: float = 0.05):
        self.clock = clock
        self.rng = np.random.default_rng(seed)
        self.followers = followers
        self.fraud_rate = fraud_rate
        self.spam_rate = spam_rate
        self.effects = {k: {v: float(self.rng.normal(0, 0.45)) for v in vals} for k, vals in CATEGORICAL.items()}
        self.interactions = {}
        for _ in range(4):
            t = str(self.rng.choice(CATEGORICAL["topic"]))
            h = str(self.rng.choice(CATEGORICAL["hook"]))
            self.interactions[(t, h)] = float(self.rng.normal(0.6, 0.2))
        self.media: dict[str, dict[str, Any]] = {}
        self.recent_topics: list[str] = []
        self._cid = 0

    def true_quality(self, plan: dict[str, Any], with_fatigue: bool = True) -> float:
        q = sum(self.effects[k].get(plan.get(k), 0.0) for k in self.effects)
        q += self.interactions.get((plan.get("topic"), plan.get("hook")), 0.0)
        q += 0.8 * (float(plan.get("trend_score", 0.5)) - 0.5)
        if with_fatigue:
            q -= 0.25 * self.recent_topics[-3:].count(plan.get("topic"))
        return q

    def best_static_plan(self) -> dict[str, Any]:
        plan = {k: max(vals, key=vals.get) for k, vals in self.effects.items()}
        best_int = max(self.interactions.items(), key=lambda kv: kv[1])
        t, h = best_int[0]
        alt = dict(plan, topic=t, hook=h)
        return alt if self.true_quality(alt, False) > self.true_quality(plan, False) else plan

    def profile(self) -> dict[str, Any]:
        return {"username": "sim_cyber", "followers_count": int(self.followers), "follows_count": 150,
                "media_count": len(self.media), "biography": "Simulated cybersecurity account"}

    def publish(self, post: dict[str, Any]) -> str:
        plan = post["plan"]
        q = self.true_quality(plan) + float(self.rng.normal(0, 0.3))
        self.recent_topics.append(plan.get("topic"))
        mid = f"sim_{len(self.media) + 1}"
        reach = self.followers * 0.25 * math.exp(0.5 * q) + 300 * math.exp(1.0 * q)
        final = {
            "reach": reach,
            "likes": reach * 0.04 * math.exp(0.4 * q),
            "comments": reach * 0.002 * math.exp(0.5 * q),
            "saved": reach * 0.010 * math.exp(0.6 * q),
            "shares": reach * 0.006 * math.exp(0.7 * q),
            "follows": reach * 0.004 * math.exp(0.8 * q),
        }
        fraud = bool(self.rng.random() < self.fraud_rate)
        if fraud:
            final["follows"] = final["follows"] * 25 + 200
        duration = {"none": 0, "short": 12, "medium": 25, "long": 45, "xlong": 80}[plan.get("duration", "none")]
        retention = _sig(1.5 + q) if not fraud else 0.2
        self.media[mid] = {"plan": plan, "q": q, "t0": self.clock.now(), "final": final, "fraud": fraud,
                           "duration_s": duration, "watch_ratio": _sig(q - 0.02 * duration + 0.3),
                           "retention": retention, "media_type": plan.get("media_type"), "counted_follows": 0.0}
        return mid

    def _progress(self, m: dict[str, Any]) -> float:
        hours = max(0.0, (self.clock.now() - m["t0"]) / 3600)
        return 1 - math.exp(-hours / 30)

    def media_metrics(self, media_id: str, media_type: str) -> dict[str, Any]:
        m = self.media.get(media_id)
        if m is None:
            raise PlatformError(f"unknown media {media_id}")
        p = self._progress(m)
        out = {k: int(round(v * p)) for k, v in m["final"].items()}
        new_f = out["follows"] - m["counted_follows"]
        if new_f > 0:
            self.followers += new_f
            m["counted_follows"] = out["follows"]
        hours = (self.clock.now() - m["t0"]) / 3600
        if m["duration_s"]:
            out["avg_watch_time_ms"] = int(m["watch_ratio"] * m["duration_s"] * 1000)
            out["duration_s"] = m["duration_s"]
        if hours >= 168:
            out["attributed_followers"] = out["follows"]
            out["retained_followers"] = int(out["follows"] * (m["retention"] if hours >= 720 else (1 + m["retention"]) / 2))
        n_spam = int(self.rng.binomial(max(out["comments"], 0), self.spam_rate))
        out["quality_comments"] = max(out["comments"] - n_spam, 0)
        return out

    def comments(self, media_id: str) -> list[dict[str, Any]]:
        samples = [
            ("Bu aracı Windows'ta nasıl kurarım?", "learner"), ("Harika anlatım, teşekkürler!", "fan"),
            ("Nmap ile hangi parametreleri öneriyorsun?", "student"), ("Takip et takip edeyim 🔥🔥", "spam_bot"),
            ("Bedava takipçi için linke tıkla www.free-followers.biz", "spam_bot2"),
            ("Bu yöntem yasal mı? Kendi ağımda denemek istiyorum", "curious"),
            ("Sizinle iş birliği yapmak istiyoruz, DM atabilir miyiz?", "brand_x"),
        ]
        out = []
        for _ in range(int(self.rng.integers(0, 4))):
            text, user = samples[int(self.rng.integers(0, len(samples)))]
            self._cid += 1
            out.append({"id": f"c{self._cid}", "text": text, "username": user, "media_id": media_id})
        return out

    def reply_comment(self, comment_id: str, text: str) -> str:
        return f"r_{comment_id}"

    def hide_comment(self, comment_id: str, hide: bool = True) -> None:
        return None

    def publishing_limit(self) -> dict[str, Any]:
        day = self.clock.now() - 86400
        return {"quota_usage": sum(1 for m in self.media.values() if m["t0"] > day), "config": {"quota_total": 100}}
