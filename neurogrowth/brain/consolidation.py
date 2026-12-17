from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np

from ..memory.vector import EpisodicMemory
from .brain import Brain
from .reward import optimize_weights

STRATEGY_KEYS = [("topic", "media_type"), ("hook",), ("hour_bucket",), ("duration",), ("topic", "hook")]


def _strategy_status(mean: float, n: int) -> str:
    if n < 3:
        return "promising" if mean >= 0 else "untested"
    if mean > 0.3:
        return "proven"
    if mean < -0.3:
        return "failing"
    return "neutral"


def run_consolidation(brain: Brain, memory: EpisodicMemory, window_s: float = 86400 * 2,
                      replay_n: int = 30, replay_lr: float = 0.3) -> dict[str, Any]:
    db = brain.db
    t0 = time.time()
    report: dict[str, Any] = {"started": t0}

    recent = db.all("SELECT r.post_id, r.horizon_h, r.reward, r.rpe, p.plan_json FROM rewards r "
                    "JOIN posts p ON p.id=r.post_id WHERE r.ts>? ORDER BY ABS(r.rpe) DESC LIMIT ?",
                    (t0 - window_s, replay_n))
    rpes_before = [abs(r["rpe"]) for r in recent]
    for r in recent:
        brain.mb.learn(r["plan"]["brain"]["kc"], r["horizon_h"], r["reward"], lr_scale=replay_lr)
    report["replayed"] = len(recent)
    report["replay_mean_abs_rpe"] = float(np.mean(rpes_before)) if rpes_before else None

    report["homeostasis_shift"] = brain.mb.homeostasis()

    rows = db.all("SELECT r.post_id, r.horizon_h, r.reward, p.plan_json FROM rewards r JOIN posts p ON p.id=r.post_id "
                  "ORDER BY r.post_id, r.horizon_h")
    best: dict[int, tuple[dict, float]] = {}
    for r in rows:
        best[r["post_id"]] = (r["plan"], r["reward"])
    agg: dict[str, list[float]] = defaultdict(list)
    for plan, reward in best.values():
        for keys in STRATEGY_KEYS:
            agg["|".join(f"{k}={plan.get(k)}" for k in keys)].append(reward)
    for key, vals in agg.items():
        mean, n = float(np.mean(vals)), len(vals)
        db.upsert("strategies", "key", key=key, description=f"{n} posts, mean reward {mean:+.2f}",
                  value=mean, n=n, status=_strategy_status(mean, n), updated_at=time.time())
    report["strategies_updated"] = len(agg)

    report["deduplicated"] = memory.deduplicate()
    report["promoted"] = memory.promote(min_salience=0.8)
    report["forgotten"] = memory.forget(older_than_s=30 * 86400, max_salience=0.2)

    pairs = db.all("SELECT s.components_json AS short_json, l.reward AS long_reward FROM rewards s "
                   "JOIN rewards l ON l.post_id=s.post_id AND l.horizon_h=720 WHERE s.horizon_h=24")
    new_w, info = optimize_weights(brain.reward_model.weights, [p["short"]["z"] for p in pairs],
                                   [p["long_reward"] for p in pairs])
    if info.get("updated"):
        brain.set_reward_weights(new_w, reason=f"consolidation meta-learning r2={info['r2']:.2f} n={info['n']}")
    report["reward_weights"] = info

    top = db.all("SELECT key, value, n FROM strategies WHERE n>=3 ORDER BY value DESC LIMIT 3")
    worst = db.all("SELECT key, value, n FROM strategies WHERE n>=3 ORDER BY value ASC LIMIT 3")
    if top or worst:
        text = ("Consolidation insight. Best: " + "; ".join(f"{t['key']} ({t['value']:+.2f}, n={t['n']})" for t in top)
                + ". Worst: " + "; ".join(f"{t['key']} ({t['value']:+.2f}, n={t['n']})" for t in worst))
        memory.add("insight", text, salience=1.0, long_term=True)
        report["insight"] = text
    report["snapshot"] = brain.snapshot("sleep").name
    report["db_backup"] = str(db.backup(brain.settings.backup_dir / f"db_{time.strftime('%Y%m%d_%H%M%S')}.sqlite"))
    _prune_backups(brain)
    report["duration_s"] = time.time() - t0
    db.decision("consolidation", "sleep_cycle_completed", data=report)
    return report


def _prune_backups(brain: Brain, keep: int = 14) -> None:
    files = sorted(brain.settings.backup_dir.glob("db_*.sqlite"))
    for f in files[:-keep]:
        f.unlink()
