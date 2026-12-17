from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_WEIGHTS: dict[str, float] = {
    "follows": 0.30, "shares": 0.18, "saves": 0.15, "watch": 0.15, "comments": 0.08,
    "reach": 0.08, "likes": 0.03, "retention": 0.15,
}
SCALE = {"follows": 1000, "shares": 1000, "saves": 1000, "comments": 1000, "likes": 100,
         "watch": 10, "reach": 1, "retention": 10}
PRIOR = {
    "follows": (math.log1p(1000 * 0.004), 0.6), "shares": (math.log1p(1000 * 0.006), 0.7),
    "saves": (math.log1p(1000 * 0.01), 0.7), "comments": (math.log1p(1000 * 0.002), 0.7),
    "likes": (math.log1p(100 * 0.04), 0.5), "watch": (math.log1p(10 * 0.35), 0.3),
    "reach": (math.log1p(500), 0.8), "retention": (math.log1p(10 * 0.85), 0.15),
}
MIN_HISTORY = 5
IMPORTED_HORIZON = -1


@dataclass
class RewardResult:
    reward: float
    components: dict[str, float]
    rates: dict[str, float]
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"reward": self.reward, "components": self.components, "rates": self.rates, "flags": self.flags}


def compute_rates(m: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    flags: list[str] = []
    reach = float(m.get("reach") or 0)
    if reach <= 0:
        return {}, ["no_reach"]
    rates: dict[str, float] = {"reach": reach}
    likes = float(m.get("likes") or 0)
    if likes > reach * 1.05:
        flags.append("likes_exceed_reach")
    else:
        rates["likes"] = likes / reach
    rates["shares"] = float(m.get("shares") or 0) / reach
    rates["saves"] = float(m.get("saved") or m.get("saves") or 0) / reach
    total_comments = float(m.get("comments") or 0)
    quality = float(m.get("quality_comments", total_comments))
    if total_comments >= 10 and quality / total_comments < 0.5:
        flags.append("comment_spam_wave")
    rates["comments"] = quality / reach
    follows = m.get("follows")
    if follows is not None:
        fr = float(follows) / reach
        baseline = m.get("baseline_follow_rate")
        if fr > 0.15 or (baseline and fr > 8 * baseline and follows > 20):
            flags.append("follow_spike")
        else:
            rates["follows"] = fr
    dur = float(m.get("duration_s") or 0)
    awt = m.get("avg_watch_time_ms")
    if dur > 0 and awt is not None:
        rates["watch"] = min(float(awt) / 1000.0 / dur, 1.5)
    if m.get("retained_followers") is not None and m.get("attributed_followers"):
        rates["retention"] = float(m["retained_followers"]) / max(float(m["attributed_followers"]), 1.0)
    return rates, flags


def _transform(name: str, rate: float) -> float:
    return math.log1p(SCALE[name] * rate)


class RewardModel:
    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = dict(weights or DEFAULT_WEIGHTS)

    def baseline(self, name: str, history: list[dict[str, float]]) -> tuple[float, float]:
        vals = [_transform(name, h[name]) for h in history if name in h]
        if len(vals) < MIN_HISTORY:
            prior_med, prior_mad = PRIOR[name]
            if not vals:
                return prior_med, prior_mad
            a = len(vals) / MIN_HISTORY
            return (1 - a) * prior_med + a * float(np.median(vals)), prior_mad
        arr = np.array(vals[-60:])
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        return med, max(mad, 0.05)

    def compute(self, metrics: dict[str, Any], history: list[dict[str, float]]) -> RewardResult:
        rates, flags = compute_rates(metrics)
        if not rates:
            return RewardResult(reward=0.0, components={}, rates={}, flags=flags)
        comps: dict[str, float] = {}
        for name, rate in rates.items():
            med, mad = self.baseline(name, history)
            comps[name] = float(np.clip((_transform(name, rate) - med) / mad, -3.0, 3.0))
        wsum = sum(self.weights.get(k, 0) for k in comps)
        r = sum(self.weights.get(k, 0) * z for k, z in comps.items()) / wsum if wsum else 0.0
        if {"follow_spike", "likes_exceed_reach", "comment_spam_wave"} & set(flags):
            r = min(r, 0.0)
        return RewardResult(reward=float(r * 2.0 / 3.0), components=comps, rates=rates, flags=flags)


def optimize_weights(current: dict[str, float], short_components: list[dict[str, float]],
                     long_outcomes: list[float], blend: float = 0.3, floor: float = 0.02,
                     min_samples: int = 20) -> tuple[dict[str, float], dict[str, Any]]:
    if len(long_outcomes) < min_samples:
        return dict(current), {"updated": False, "reason": f"need {min_samples} samples, have {len(long_outcomes)}"}
    names = [k for k in current if k != "retention"]
    X = np.array([[c.get(k, 0.0) for k in names] for c in short_components])
    y = np.array(long_outcomes, dtype=float)
    w = np.full(len(names), 1.0 / len(names))
    lr = 1.0 / (np.linalg.norm(X, 2) ** 2 + 1e-9)
    for _ in range(3000):
        w = np.maximum(w - lr * X.T @ (X @ w - y), 0.0)
    pred = X @ w
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1e-9
    fit = {k: float(v) for k, v in zip(names, w)}
    total = sum(fit.values())
    new = dict(current)
    if total > 0:
        nonret = sum(current[k] for k in names)
        for k in names:
            new[k] = (1 - blend) * current[k] + blend * nonret * fit[k] / total
    new = {k: max(v, floor) for k, v in new.items()}
    s = sum(new.values())
    new = {k: v / s for k, v in new.items()}
    return new, {"updated": True, "r2": 1 - ss_res / ss_tot, "n": len(y), "fit": fit}
