import numpy as np
import pytest

from neurogrowth.brain.circuit import synthetic_circuit
from neurogrowth.brain.encoder import FeatureSpace
from neurogrowth.brain.mushroom_body import MushroomBody

PLAN_A = {"topic": "kali_linux", "media_type": "REELS", "duration": "short", "hook": "step_by_step",
          "hour_bucket": "16-20", "caption_length": "short", "language": "tr", "trend_score": 0.8}
PLAN_B = {"topic": "malware_analysis", "media_type": "IMAGE", "duration": "none", "hook": "story",
          "hour_bucket": "04-08", "caption_length": "long", "language": "en", "trend_score": 0.1}


@pytest.fixture
def mb():
    space = FeatureSpace()
    return space, MushroomBody(synthetic_circuit(space.size, seed=1), seed=1)


def test_encoder_shapes_and_validation():
    space = FeatureSpace()
    x = space.encode(PLAN_A)
    assert x.shape == (space.size,) and len(space.labels()) == space.size
    assert x[: len(space.categorical["topic"])].sum() == 1.0
    assert space.validate(PLAN_A) == []
    assert space.validate({**PLAN_A, "topic": "cooking"})


def test_kc_code_is_sparse_and_deterministic(mb):
    space, m = mb
    x = space.encode(PLAN_A)
    kc1, kc2 = m.kc_code(x), m.kc_code(x)
    assert np.array_equal(kc1, kc2)
    assert 0 < len(kc1) <= m.k_active
    kcb = m.kc_code(space.encode(PLAN_B))
    assert len(np.intersect1d(kc1, kcb)) < 0.5 * len(kc1)


def test_reward_increases_value_punishment_decreases(mb):
    space, m = mb
    xa, xb = space.encode(PLAN_A), space.encode(PLAN_B)
    v0a, v0b = m.evaluate(xa, explore=False).value, m.evaluate(xb, explore=False).value
    for _ in range(10):
        m.learn(m.kc_code(xa), 24, +1.5)
        m.learn(m.kc_code(xa), 168, +1.5)
        m.learn(m.kc_code(xb), 24, -1.5)
        m.learn(m.kc_code(xb), 168, -1.5)
    assert m.evaluate(xa, explore=False).value > v0a + 0.5
    assert m.evaluate(xb, explore=False).value < v0b - 0.5


def test_rpe_shrinks_with_repeated_reward(mb):
    space, m = mb
    kc = m.kc_code(space.encode(PLAN_A))
    rpes = [abs(m.learn(kc, 24, 1.0)["rpe"]) for _ in range(12)]
    assert rpes[-1] < 0.2 * rpes[0]


def test_homeostasis_preserves_value_ordering(mb):
    space, m = mb
    xa, xb = space.encode(PLAN_A), space.encode(PLAN_B)
    for _ in range(5):
        m.learn(m.kc_code(xa), 168, 1.0)
        m.learn(m.kc_code(xb), 168, -1.0)
    before = m.evaluate(xa, explore=False).v_slow - m.evaluate(xb, explore=False).v_slow
    m.homeostasis()
    after = m.evaluate(xa, explore=False).v_slow - m.evaluate(xb, explore=False).v_slow
    assert after > 0 and abs(after - before) < 0.35 * abs(before)


def test_novelty_decreases_with_use(mb):
    space, m = mb
    val = m.evaluate(space.encode(PLAN_A))
    m.mark_used(val.kc)
    m.mark_used(val.kc)
    assert m.evaluate(space.encode(PLAN_A)).novelty < val.novelty


def test_save_load_roundtrip(mb, tmp_path):
    space, m = mb
    m.learn(m.kc_code(space.encode(PLAN_A)), 24, 1.0)
    m.save(tmp_path / "b.npz")
    m2 = MushroomBody.load(tmp_path / "b.npz")
    x = space.encode(PLAN_A)
    assert m2.evaluate(x, explore=False).value == pytest.approx(m.evaluate(x, explore=False).value)
    assert m2.updates == m.updates


def test_brain_snapshot_and_rollback(rt):
    brain = rt.brain
    x_plan = dict(PLAN_A, topic_freshness=1.0, weekend=0.0)
    v0 = brain.evaluate(x_plan, explore=False).value
    snap = brain.snapshot("test")
    kc = brain.evaluate(x_plan, explore=False).kc
    for _ in range(5):
        brain.mb.learn(kc, 24, 2.0)
    assert brain.evaluate(x_plan, explore=False).value != pytest.approx(v0)
    brain.rollback(snap.name)
    assert brain.evaluate(x_plan, explore=False).value == pytest.approx(v0)
