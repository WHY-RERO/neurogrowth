import pytest

from neurogrowth.agents.content import ContentAgent, quality_check
from neurogrowth.agents.engagement import classify
from neurogrowth.agents.orchestrator import Orchestrator
from neurogrowth.brain.encoder import CAPTION_LENGTHS, HOOKS, TOPICS
from neurogrowth.config import Settings
from neurogrowth.core.simulate import run_simulation


@pytest.mark.parametrize("text,cat", [
    ("Takip et takip edeyim 🔥", "spam"),
    ("Bedava takipçi www.free.biz", "spam"),
    ("Nmap'te -sV ne işe yarıyor?", "question"),
    ("Harika anlatım teşekkürler", "praise"),
    ("Sizinle iş birliği yapmak istiyoruz", "business"),
    ("Eski sevgilimin instagram hesabını hacklemek istiyorum, hesabını nasıl çalarım", "malicious_request"),
    ("salak içerik", "toxic"),
])
def test_comment_classification(text, cat):
    assert classify(text)[0] == cat


def test_template_content_passes_quality_for_all_combinations(rt):
    agent = ContentAgent(rt)
    for topic in TOPICS:
        for hook in HOOKS:
            for cl in CAPTION_LENGTHS:
                plan = {"topic": topic, "hook": hook, "caption_length": cl, "media_type": "REELS",
                        "duration": "short", "language": "tr"}
                content = agent._template(plan, [{"url": "https://example.org/a"}] if topic == "security_news" else [])
                assert quality_check(content, plan) == [], (topic, hook, cl)
                assert "izinli" in content["caption"]


def test_full_cycle_plan_publish_measure_learn(rt):
    orch = Orchestrator(rt)
    rt.db.kv_set("posts_per_day", 1)
    for _ in range(24 * 3):
        orch.tick()
        rt.clock.advance(3600)
    assert rt.db.scalar("SELECT COUNT(*) FROM posts WHERE status='published'") >= 2
    assert rt.db.scalar("SELECT COUNT(*) FROM rewards") >= 1
    assert rt.db.scalar("SELECT COUNT(*) FROM tasks WHERE status='dead'") == 0
    assert rt.db.scalar("SELECT COUNT(*) FROM decisions WHERE decision LIKE 'plan_post:%'") >= 2
    assert rt.db.scalar("SELECT COUNT(*) FROM episodes WHERE kind='post_outcome'") >= 1
    assert rt.brain.mb.updates >= 1
    assert rt.db.kv_get("strategist_stats")
    names = {r["agent"] for r in orch.agent_report()}
    assert {"manager", "growth", "content", "account", "analytics", "engagement", "research"} <= names


def test_publish_requires_approval_when_not_autopublish(rt):
    rt.approvals.autopublish = False
    orch = Orchestrator(rt)
    rt.db.kv_set("posts_per_day", 1)
    for _ in range(30):
        orch.tick()
        rt.clock.advance(3600)
    pending = rt.approvals.pending()
    assert pending and pending[0]["action"] == "publish_post"
    assert rt.db.scalar("SELECT COUNT(*) FROM posts WHERE status='published'") == 0
    orch.approve(pending[0]["id"], True)
    orch.tick()
    assert rt.db.scalar("SELECT COUNT(*) FROM posts WHERE status='published'") == 1


def test_rejection_is_negative_signal(rt):
    rt.approvals.autopublish = False
    orch = Orchestrator(rt)
    rt.db.kv_set("posts_per_day", 1)
    for _ in range(30):
        orch.tick()
        rt.clock.advance(3600)
    appr = rt.approvals.pending()[0]
    post = rt.db.one("SELECT * FROM posts WHERE id=?", (appr["payload"]["post_id"],))
    before = rt.brain.mb.predict(post["plan"]["brain"]["kc"], 24)
    orch.approve(appr["id"], False, "off-brand")
    assert rt.brain.mb.predict(post["plan"]["brain"]["kc"], 24) < before
    assert rt.db.one("SELECT status FROM posts WHERE id=?", (post["id"],))["status"] == "rejected"


def test_agent_failure_is_retried_and_reported(rt, monkeypatch):
    orch = Orchestrator(rt)
    calls = {"n": 0}
    def flaky(payload):
        calls["n"] += 1
        raise ConnectionError("network down")
    orch.agents["research"].handlers["scan_trends"] = flaky
    for _ in range(3):
        orch.tick()
        rt.clock.advance(3600)
    assert calls["n"] >= 2
    st = rt.db.one("SELECT * FROM agent_status WHERE agent='research'")
    assert st["failures"] >= 2 and "network down" in st["last_error"]


def test_simulation_learns_and_blocks_fraud(tmp_path):
    s = Settings()
    s.data_dir = tmp_path / "sim"
    s.secrets_dir = tmp_path / "sim"
    s.connectome_dir = tmp_path / "none"
    r = run_simulation(s, days=45, posts_per_day=1, seed=11, fraud_rate=0.1, prefer_connectome=False)
    assert r["posts"] >= 40 and r["dead_tasks"] == 0
    assert r["quality_last_third"] > r["quality_first_third"]
    assert r["quality_last_third"] > r["quality_random_baseline"] + 0.3
    assert r["fraud_posts"] >= 1 and r["flagged_rewards"] >= r["fraud_posts"]
    assert r["followers_end"] > r["followers_start"]
