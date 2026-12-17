from fastapi.testclient import TestClient

from neurogrowth.api.server import Engine, create_app


def test_dashboard_endpoints_and_approval_flow(rt, monkeypatch):
    rt.approvals.autopublish = False
    rt.db.kv_set("posts_per_day", 1)
    engine = Engine(rt, sim_step_s=3600)
    client = TestClient(create_app(engine))
    assert client.get("/").status_code == 200
    for _ in range(30):
        assert client.post("/api/engine/tick").status_code == 200
    for path in ["/api/overview", "/api/followers", "/api/posts", "/api/top_posts", "/api/agents", "/api/brain",
                 "/api/rewards", "/api/memory?q=kali", "/api/decisions", "/api/logs", "/api/approvals",
                 "/api/brain/circuit", "/api/comments", "/api/tasks", "/api/system", "/api/posts/1"]:
        r = client.get(path)
        assert r.status_code == 200, (path, r.text)
    circ = client.get("/api/brain/circuit").json()
    assert circ["compartments"] and circ["last_pn"] and len(circ["last_kc"]) > 0
    assert client.get("/api/posts/99999").status_code == 404
    sysinfo = client.get("/api/system").json()
    assert "gateway_up" in sysinfo["openclaw"] and sysinfo["mode"] == "simulation"
    ov = client.get("/api/overview").json()
    assert ov["pending_approvals"] >= 1 and ov["mode"] == "simulation"
    pending = [a for a in client.get("/api/approvals").json() if a["status"] == "pending"]
    assert client.post(f"/api/approvals/{pending[0]['id']}", json={"approved": True}).status_code == 200
    assert client.post(f"/api/approvals/{pending[0]['id']}", json={"approved": True}).status_code == 409
    client.post("/api/engine/tick")
    assert any(p["status"] == "published" for p in client.get("/api/posts").json())


def test_token_protection(rt, monkeypatch):
    monkeypatch.setenv("NG_DASHBOARD_TOKEN", "s3cret")
    client = TestClient(create_app(Engine(rt)))
    assert client.get("/api/overview").status_code == 401
    assert client.get("/api/overview", headers={"X-NG-Token": "s3cret"}).status_code == 200


def test_media_studio_endpoints(rt, monkeypatch):
    import time

    from neurogrowth.media.studio import MediaStudio
    monkeypatch.setattr(MediaStudio, "comfy_usable", lambda self: False)
    engine = Engine(rt)
    client = TestClient(create_app(engine))
    st = client.get("/api/media/status").json()
    assert "tools" in st and "ram" in st
    r = client.post("/api/media/generate", json={"kind": "carousel", "topic": "linux", "title": "Linux sıkılaştırma",
                                                 "beats": ["SSH ile root girişini kapat", "Güncellemeleri düzenli yap"]})
    assert r.status_code == 200
    job = r.json()["job_id"]
    for _ in range(100):
        row = next(j for j in client.get("/api/media/jobs").json() if j["id"] == job)
        if row["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert row["status"] == "done", row["error"]
    assert row["result"]["text_source"] == "user"
    assets = client.get("/api/media/assets").json()
    assert len(assets) == 4 and all(a["job_id"] == job for a in assets)
    img = client.get(assets[0]["url"])
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    assert client.post("/api/media/generate", json={"kind": "gif"}).status_code == 400
    bad = rt.db.insert("media_assets", created_at=0, kind="image", path=__file__, params_json={}, meta_json={})
    assert client.get(f"/media/file/{bad}").status_code == 404
    assert client.get("/api/competitors").status_code == 200
    assert client.post("/api/competitors", json={"username": "bad name!"}).status_code == 400
