import httpx
import pytest

from neurogrowth.instagram.base import PlatformError
from neurogrowth.instagram.graph_client import GraphClient


def make(handler, dry_run=False):
    return GraphClient("TOKEN", "17841400000", dry_run=dry_run,
                       http=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=2)


def test_dry_run_never_writes():
    calls = []
    def handler(req):
        calls.append(req)
        return httpx.Response(200, json={"quota_usage": 0})
    c = make(handler, dry_run=True)
    mid = c.publish({"media_type": "IMAGE", "media_url": "https://x/y.jpg", "caption": "hi"})
    assert mid.startswith("dryrun_") and calls == []
    assert [e["path"] for e in c.dry_run_log] == ["17841400000/media", "17841400000/media_publish"]


def test_live_publish_flow_reels(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    seen = []
    def handler(req):
        seen.append((req.method, req.url.path, dict(req.url.params)))
        if req.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "C1"})
        if req.url.path.endswith("/C1"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if req.url.path.endswith("/media_publish"):
            return httpx.Response(200, json={"id": "M1"})
        return httpx.Response(404, json={"error": {"message": "nope", "code": 100}})
    c = make(handler)
    assert c.publish({"media_type": "REELS", "media_url": "https://x/v.mp4", "caption": "c"}) == "M1"
    create = seen[0][2]
    assert create["media_type"] == "REELS" and create["video_url"] == "https://x/v.mp4"
    assert seen[-1][2]["creation_id"] == "C1"
    assert all(p[1].startswith("/v26.0/") for p in seen)


def test_retry_on_server_error_then_success(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    n = {"i": 0}
    def handler(req):
        n["i"] += 1
        if n["i"] < 3:
            return httpx.Response(500, json={"error": {"message": "temp", "code": 2}})
        return httpx.Response(200, json={"followers_count": 10})
    assert make(handler).profile()["followers_count"] == 10


def test_invalid_token_not_retried():
    n = {"i": 0}
    def handler(req):
        n["i"] += 1
        return httpx.Response(400, json={"error": {"message": "Invalid OAuth access token", "code": 190}})
    with pytest.raises(PlatformError) as e:
        make(handler).profile()
    assert not e.value.retryable and n["i"] == 1


def test_insights_parsing():
    def handler(req):
        assert "ig_reels_avg_watch_time" in req.url.params["metric"]
        return httpx.Response(200, json={"data": [
            {"name": "reach", "values": [{"value": 1234}]},
            {"name": "shares", "total_value": {"value": 12}},
            {"name": "ig_reels_avg_watch_time", "values": [{"value": 8000}]}]})
    m = make(handler).media_metrics("M1", "REELS")
    assert m == {"reach": 1234, "shares": 12, "avg_watch_time_ms": 8000}
