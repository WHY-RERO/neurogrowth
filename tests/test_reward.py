import numpy as np

from neurogrowth.brain.reward import RewardModel, compute_rates, optimize_weights

GOOD = {"reach": 5000, "likes": 400, "comments": 30, "saved": 150, "shares": 90, "follows": 60,
        "avg_watch_time_ms": 14000, "duration_s": 20}
POOR = {"reach": 300, "likes": 5, "comments": 0, "saved": 0, "shares": 0, "follows": 0,
        "avg_watch_time_ms": 2000, "duration_s": 20}


def test_good_positive_poor_negative():
    rm = RewardModel()
    assert rm.compute(GOOD, []).reward > 0.5
    assert rm.compute(POOR, []).reward < -0.5


def test_reward_is_relative_to_history():
    rm = RewardModel()
    hist = [compute_rates(GOOD)[0] for _ in range(10)]
    assert abs(rm.compute(GOOD, hist).reward) < 0.3


def test_follow_spike_gets_no_positive_reward():
    rm = RewardModel()
    bots = dict(GOOD, follows=2000)
    res = rm.compute(bots, [])
    assert "follow_spike" in res.flags and "follows" not in res.components
    assert res.reward <= 0.0


def test_likes_exceeding_reach_flagged():
    res = RewardModel().compute(dict(GOOD, likes=9000), [])
    assert "likes_exceed_reach" in res.flags and res.reward <= 0


def test_spam_comment_wave_flagged():
    res = RewardModel().compute(dict(GOOD, comments=100, quality_comments=10), [])
    assert "comment_spam_wave" in res.flags


def test_components_clipped():
    huge = dict(GOOD, shares=4000)
    res = RewardModel().compute(huge, [])
    assert max(res.components.values()) <= 3.0


def test_optimize_weights_finds_predictive_signal():
    rng = np.random.default_rng(0)
    current = {"follows": 0.3, "shares": 0.18, "saves": 0.15, "watch": 0.15, "comments": 0.08,
               "reach": 0.08, "likes": 0.03, "retention": 0.15}
    comps = [{k: float(rng.normal()) for k in current if k != "retention"} for _ in range(60)]
    long = [2.0 * c["saves"] + 0.1 * rng.normal() for c in comps]
    new, info = optimize_weights(current, comps, long)
    assert info["updated"] and info["r2"] > 0.8
    assert new["saves"] > current["saves"]
    assert min(new.values()) > 0 and abs(sum(new.values()) - 1) < 1e-9


def test_optimize_weights_needs_samples():
    w, info = optimize_weights({"follows": 1.0, "retention": 0.0}, [], [])
    assert not info["updated"]
