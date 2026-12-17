import time

import pytest
from fastapi.testclient import TestClient

from neurogrowth.agents.account import AccountAgent
from neurogrowth.media import share
from neurogrowth.media.share import HostingError, PublicHost, create_share_app


@pytest.fixture
def media(settings):
    d = settings.media_dir / "post_1"
    d.mkdir(parents=True)
    (d / "reel.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 100)
    (d / "cover.png").write_bytes(b"\x89PNG fake")
    return d


def _share(rt, path, **kw):
    row = {"token": "t" * 43, "path": str(path.resolve()), "post_id": 1, "created_at": time.time(),
           "expires_at": time.time() + 60, **kw}
    rt.db.insert("media_shares", **row)
    return row["token"]


def test_share_server_serves_only_valid_tokens(rt, settings, media):
    client = TestClient(create_share_app(rt.db, settings.media_dir))
    tok = _share(rt, media / "reel.mp4")
    assert client.get(f"/m/{tok}/reel.mp4").content.startswith(b"\x00\x00\x00\x18ftyp")
    assert client.get(f"/m/{tok}/cover.png").status_code == 404
    assert client.get("/m/wrong/reel.mp4").status_code == 404
    for path in ("/", "/docs", "/openapi.json", "/api/overview"):
        assert client.get(path).status_code == 404
    assert rt.db.scalar("SELECT fetches FROM media_shares") == 1
    rt.db.execute("UPDATE media_shares SET revoked=1")
    assert client.get(f"/m/{tok}/reel.mp4").status_code == 404


def test_share_server_rejects_expired_and_outside_files(rt, settings, media, tmp_path):
    client = TestClient(create_share_app(rt.db, settings.media_dir))
    tok = _share(rt, media / "reel.mp4", expires_at=time.time() - 1)
    assert client.get(f"/m/{tok}/reel.mp4").status_code == 404
    secret = tmp_path / "data" / "vault.bin"
    secret.write_bytes(b"secret")
    rt.db.insert("media_shares", token="s" * 43, path=str(secret), post_id=2, created_at=0, expires_at=time.time() + 60)
    assert client.get(f"/m/{'s' * 43}/vault.bin").status_code == 404


def test_host_refuses_to_share_outside_media(rt, settings, monkeypatch, tmp_path):
    host = PublicHost(settings, rt.db)
    monkeypatch.setattr(host, "ensure", lambda verify=True: "https://x.trycloudflare.com")
    outside = tmp_path / "data" / "neurogrowth.db"
    with pytest.raises(HostingError):
        host.share([outside])


class FakeHost:
    enabled = True

    def __init__(self):
        self.revoked = []

    def share(self, files, post_id=None):
        return [f"https://x.trycloudflare.com/m/tok{i}/{f.rsplit(chr(92), 1)[-1]}" for i, f in enumerate(files)]

    def revoke(self, post_id):
        self.revoked.append(post_id)


class FakePlatform:
    def __init__(self):
        self.published = []

    def publishing_limit(self):
        return {"quota_usage": 0, "config": {"quota_total": 100}}

    def publish(self, post):
        self.published.append(post)
        return "ig123"


def _live_post(rt, media, media_type="REELS"):
    files = [str(media / "reel.mp4"), str(media / "cover.png")]
    plan = {"topic": "linux", "media_type": media_type, "media": {"files": files}}
    return rt.db.insert("posts", created_at=0, status="scheduled", media_type=media_type, topic="linux",
                        plan_json=plan, caption="c", script="", media_url=files[0])


def test_live_publish_uses_one_off_public_links(rt, settings, media, monkeypatch):
    settings.mode = "live"
    host, plat = FakeHost(), FakePlatform()
    monkeypatch.setattr("neurogrowth.agents.account.get_host", lambda s, d: host)
    rt.platform = plat
    pid = _live_post(rt, media)
    out = AccountAgent(rt).publish({"post_id": pid, "approved": True})
    assert out["media_id"] == "ig123"
    sent = plat.published[0]
    assert sent["media_url"].startswith("https://") and sent["media_url"].endswith("reel.mp4")
    assert host.revoked == [pid]


def test_live_publish_falls_back_to_manual_without_hosting(rt, settings, media, monkeypatch):
    settings.mode = "live"
    host = FakeHost()
    host.enabled = False
    monkeypatch.setattr("neurogrowth.agents.account.get_host", lambda s, d: host)
    rt.platform = FakePlatform()
    pid = _live_post(rt, media)
    out = AccountAgent(rt).publish({"post_id": pid, "approved": True})
    assert out["manual"] is True
    assert rt.db.one("SELECT status FROM posts WHERE id=?", (pid,))["status"] == "ready_manual"
    assert rt.platform.published == []


def test_release_host_stops_previous_runtime(rt, settings):
    h = share.get_host(settings, rt.db)
    assert share.get_host(settings, rt.db) is h
    share.release_host(rt.db)
    assert share.get_host(settings, rt.db) is not h
    share.release_host(rt.db)
