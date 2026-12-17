from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

TOPICS = [
    "ethical_hacking", "kali_linux", "penetration_testing", "python", "linux", "ai_security",
    "vulnerabilities", "attack_analysis", "malware_analysis", "security_tools", "security_news",
]
MEDIA_TYPES = ["REELS", "CAROUSEL", "IMAGE", "STORIES"]
DURATIONS = ["none", "short", "medium", "long", "xlong"]
HOOKS = ["question", "shocking_stat", "myth_bust", "step_by_step", "story", "news_flash"]
HOUR_BUCKETS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]
CAPTION_LENGTHS = ["short", "medium", "long"]
LANGUAGES = ["tr", "en"]

CATEGORICAL: dict[str, list[str]] = {
    "topic": TOPICS,
    "media_type": MEDIA_TYPES,
    "duration": DURATIONS,
    "hook": HOOKS,
    "hour_bucket": HOUR_BUCKETS,
    "caption_length": CAPTION_LENGTHS,
    "language": LANGUAGES,
}
CONTINUOUS = ["trend_score", "topic_freshness", "weekend"]
N_TUNING = 4
TUNING_CENTERS = np.linspace(0.0, 1.0, N_TUNING)
TUNING_WIDTH = 0.22


def hour_to_bucket(hour: int) -> str:
    return HOUR_BUCKETS[max(0, min(23, int(hour))) // 4]


@dataclass
class FeatureSpace:
    categorical: dict[str, list[str]] = field(default_factory=lambda: dict(CATEGORICAL))
    continuous: list[str] = field(default_factory=lambda: list(CONTINUOUS))

    @property
    def size(self) -> int:
        return sum(len(v) for v in self.categorical.values()) + len(self.continuous) * N_TUNING

    def labels(self) -> list[str]:
        out = [f"{k}={v}" for k, vals in self.categorical.items() for v in vals]
        out += [f"{c}~{c0:.2f}" for c in self.continuous for c0 in TUNING_CENTERS]
        return out

    def group_slices(self) -> dict[str, slice]:
        out, i = {}, 0
        for k, vals in self.categorical.items():
            out[k] = slice(i, i + len(vals))
            i += len(vals)
        for c in self.continuous:
            out[c] = slice(i, i + N_TUNING)
            i += N_TUNING
        return out

    def encode(self, plan: dict[str, Any]) -> np.ndarray:
        x = np.zeros(self.size, dtype=np.float32)
        i = 0
        for key, vals in self.categorical.items():
            v = plan.get(key)
            if v in vals:
                x[i + vals.index(v)] = 1.0
            i += len(vals)
        for key in self.continuous:
            v = float(np.clip(plan.get(key, 0.5), 0.0, 1.0))
            x[i:i + N_TUNING] = np.exp(-((v - TUNING_CENTERS) ** 2) / (2 * TUNING_WIDTH ** 2))
            i += N_TUNING
        return x

    def validate(self, plan: dict[str, Any]) -> list[str]:
        return [f"{k}={plan.get(k)!r} not in {vals}" for k, vals in self.categorical.items()
                if plan.get(k) not in vals]
