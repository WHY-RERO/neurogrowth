from __future__ import annotations

from typing import Any

import numpy as np

from ..agents.orchestrator import Orchestrator
from ..brain.encoder import CATEGORICAL
from ..config import Settings
from ..instagram.simulator import AudienceSimulator
from .clock import SimClock
from .runtime import Runtime


def run_simulation(settings: Settings, days: int = 60, posts_per_day: int = 1, seed: int = 42,
                   fraud_rate: float = 0.0, start_ts: float = 1_767_225_600.0,
                   prefer_connectome: bool = True, progress: bool = False) -> dict[str, Any]:
    clock = SimClock(start_ts)
    sim = AudienceSimulator(clock, seed=seed, fraud_rate=fraud_rate)
    rt = Runtime.build(settings, clock=clock, platform=sim, prefer_connectome=prefer_connectome, autopublish=True)
    rt.db.kv_set("posts_per_day", posts_per_day)
    orch = Orchestrator(rt)
    rng = np.random.default_rng(seed + 1)
    start_followers = sim.followers
    for hour in range(days * 24):
        orch.tick()
        clock.advance(3600)
        if progress and hour % (24 * 10) == 0:
            print(f"day {hour // 24}: followers={int(sim.followers)}")
    posts = rt.db.all("SELECT id, plan_json FROM posts WHERE status='published' ORDER BY id")
    q_chosen = [sim.true_quality(p["plan"], with_fatigue=False) for p in posts]
    q_random = [np.mean([sim.true_quality({k: str(rng.choice(v)) for k, v in CATEGORICAL.items()} | {"trend_score": 0.5},
                                          with_fatigue=False) for _ in range(200)])]
    third = max(len(q_chosen) // 3, 1)
    return {
        "days": days, "posts": len(posts), "brain_source": rt.brain.mb.circuit.source,
        "followers_start": start_followers, "followers_end": int(sim.followers),
        "quality_random_baseline": float(q_random[0]),
        "quality_first_third": float(np.mean(q_chosen[:third])) if q_chosen else None,
        "quality_last_third": float(np.mean(q_chosen[-third:])) if q_chosen else None,
        "fraud_posts": sum(1 for m in sim.media.values() if m["fraud"]),
        "flagged_rewards": rt.db.scalar("SELECT COUNT(*) FROM rewards WHERE flags_json!='[]'"),
        "dead_tasks": rt.db.scalar("SELECT COUNT(*) FROM tasks WHERE status='dead'"),
        "strategies": rt.db.all("SELECT key, value, n, status FROM strategies WHERE n>=3 ORDER BY value DESC LIMIT 5"),
        "experiments": rt.db.all("SELECT factor, variants_json, status, result_json FROM experiments"),
        "strategist_stats": rt.db.kv_get("strategist_stats", {}),
        "agents": orch.agent_report(),
    }
