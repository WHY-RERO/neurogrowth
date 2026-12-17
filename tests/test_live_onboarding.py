import json

import pytest
from fastapi.testclient import TestClient

from neurogrowth.api.server import Engine, create_app
from neurogrowth.core.runtime import Runtime
from neurogrowth.instagram.base import PlatformError
from neurogrowth.instagram.graph_client import GraphClient

GOOD_TOKEN = "IGAAfaketoken0123456789abcdef"
MEDIA = [
    {"id": "m1", "caption": "Kali Linux ile nmap taraması #kalilinux", "media_type": "VIDEO", "media_product_type": "REELS",
     "timestamp": "2026-10-20T18:00:00+0000", "permalink": "https://instagram.com/p/m1"},
    {"id": "m2", "caption": "Ransomware nasıl yayılır?", "media_type": "CAROUSEL_ALBUM", "media_product_type": "FEED",
     "timestamp": "2026-10-25T18:00:00+0000", "permalink": "https://instagram.com/p/m2"},
    {"id": "m3", "caption": "Python ile port tarayıcı", "media_type": "IMAGE", "media_product_type": "FEED",
     "timestamp": "2026-10-28T18:00:00+0000", "permalink": "https://instagram.com/p/m3"},
]


@pytest.fixture
def fake_graph(monkeypatch):
    def profile(self):
        if self._token != GOOD_TOKEN:
            raise PlatformError("Invalid OAuth access token", retryable=False, code=190)
        return {"user_id": "17841400000", "username": "rero_sec", "followers_count": 5120, "follows_count": 80,
                "media_count": 3, "profile_picture_url": "https://cdn.example/p.jpg"}
    monkeypatch.setattr(GraphClient, "profile", profile)
    monkeypatch.setattr(GraphClient, "list_media", lambda self, limit=25: MEDIA)
    monkeypatch.setattr(GraphClient, "media_metrics",
                        lambda self, mid, mt: {"reach": 1000, "likes": 60, "comments": 4, "saved": 12, "shares": 7})
    monkeypatch.setattr(GraphClient, "comments",
                        lambda self, mid: [{"id": f"{mid}-c1", "text": "Nmap'i nasıl kurarım?", "username": "learner"}])
    monkeypatch.setattr(GraphClient, "publishing_limit", lambda self: {"quota_usage": 0, "config": {"quota_total": 100}})


def test_connect_go_live_import_and_disconnect(settings, fake_graph):
    sim_settings = settings.for_mode("simulation")
    engine = Engine(Runtime.build(sim_settings, prefer_connectome=False))
    client = TestClient(create_app(engine))

    acc = client.get("/api/account").json()
    assert acc["mode"] == "simulation" and not acc["connected"]
    assert client.post("/api/mode", json={"mode": "live"}).status_code == 409

    assert client.post("/api/connect", json={"access_token": "short"}).status_code == 400
    bad = client.post("/api/connect", json={"access_token": "IGAAwrongtoken0123456789"})
    assert bad.status_code == 400 and "geçersiz" in bad.json()["detail"]
    ok = client.post("/api/connect", json={"access_token": GOOD_TOKEN})
    assert ok.status_code == 200 and ok.json()["username"] == "rero_sec"
    raw = settings.vault_path.read_bytes()
    assert GOOD_TOKEN.encode() not in raw

    assert client.post("/api/mode", json={"mode": "live", "dry_run": False}).status_code == 409
    r = client.post("/api/mode", json={"mode": "live", "dry_run": True})
    assert r.status_code == 200 and r.json() == {"mode": "live", "dry_run": True}
    client.post("/api/engine/stop")
    for _ in range(3):
        client.post("/api/engine/tick")

    rt = engine.rt
    assert rt.settings.data_dir.name == "live"
    acc = client.get("/api/account").json()
    assert acc["mode"] == "live" and acc["profile"]["username"] == "rero_sec"
    posts = client.get("/api/posts").json()
    imported = [p for p in posts if p["imported"]]
    assert len(imported) == 3 and {p["media_type"] for p in imported} == {"REELS", "CAROUSEL", "IMAGE"}
    detail = client.get(f"/api/posts/{imported[0]['id']}").json()
    assert detail["plan"]["imported"] and detail["metrics"][0]["data"]["reach"] == 1000
    assert len(rt.brain.reward_history(24)) == 3
    assert rt.db.scalar("SELECT COUNT(*) FROM comments WHERE category='question'") >= 1
    assert all(e["path"].endswith("/replies") for e in rt.platform.dry_run_log)
    assert json.loads(settings.mode_file.read_text())["mode"] == "live"

    d = client.post("/api/disconnect").json()
    assert d == {"connected": False, "mode": "simulation"}
    assert engine.rt.vault.get("instagram_access_token") is None
    engine.stop()
