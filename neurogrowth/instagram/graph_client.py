from __future__ import annotations

import time
from typing import Any

import httpx

from .base import PlatformError

METRICS = {
    "REELS": "reach,likes,comments,saved,shares,views,total_interactions,ig_reels_avg_watch_time,ig_reels_video_view_total_time",
    "IMAGE": "reach,likes,comments,saved,shares,views,total_interactions,follows,profile_visits",
    "CAROUSEL": "reach,likes,comments,saved,shares,views,total_interactions,follows,profile_visits",
    "STORIES": "reach,replies,shares,views,follows,profile_visits",
}
RATE_LIMIT_CODES = {4, 17, 32, 613}
TOKEN_INVALID_CODES = {190}


class GraphClient:
    name = "instagram_graph"

    def __init__(self, access_token: str, user_id: str, api_version: str = "v26.0",
                 host: str = "https://graph.instagram.com", dry_run: bool = True,
                 http: httpx.Client | None = None, max_retries: int = 3):
        self._token = access_token
        self.user_id = user_id
        self.base = f"{host.rstrip('/')}/{api_version}"
        self.host = host.rstrip("/")
        self.dry_run = dry_run
        self.http = http or httpx.Client(timeout=30)
        self.max_retries = max_retries
        self.dry_run_log: list[dict[str, Any]] = []

    def _request(self, method: str, path: str, params: dict[str, Any] | None = None, base: str | None = None) -> dict:
        url = f"{base or self.base}/{path.lstrip('/')}"
        params = dict(params or {})
        params["access_token"] = self._token
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.request(method, url, params=params)
            except httpx.TransportError as exc:
                last = PlatformError(f"network error on {path}: {type(exc).__name__}", retryable=True)
            else:
                data = resp.json() if resp.content else {}
                if resp.status_code < 400 and "error" not in data:
                    return data
                err = data.get("error", {}) if isinstance(data, dict) else {}
                code = err.get("code")
                msg = f"Graph API {resp.status_code} on {path}: {err.get('message', resp.text[:200])}"
                if code in TOKEN_INVALID_CODES:
                    raise PlatformError(msg + " (token invalid/expired)", retryable=False, code=code)
                retryable = resp.status_code >= 500 or code in RATE_LIMIT_CODES or resp.status_code == 429
                last = PlatformError(msg, retryable=retryable, code=code)
                if not retryable:
                    raise last
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 30))
        assert last is not None
        raise last

    def _write(self, path: str, params: dict[str, Any]) -> dict:
        if self.dry_run:
            self.dry_run_log.append({"path": path, "params": params, "ts": time.time()})
            return {"id": f"dryrun_{len(self.dry_run_log)}"}
        return self._request("POST", path, params)

    def profile(self) -> dict[str, Any]:
        return self._request("GET", "me", {"fields": "user_id,username,name,biography,followers_count,"
                                                     "follows_count,media_count,profile_picture_url"})

    def list_media(self, limit: int = 25) -> list[dict[str, Any]]:
        data = self._request("GET", f"{self.user_id}/media",
                             {"fields": "id,caption,media_type,media_product_type,timestamp,permalink", "limit": limit})
        return data.get("data", [])

    def media_metrics(self, media_id: str, media_type: str) -> dict[str, Any]:
        data = self._request("GET", f"{media_id}/insights", {"metric": METRICS.get(media_type, METRICS["IMAGE"])})
        out: dict[str, Any] = {}
        for item in data.get("data", []):
            vals = item.get("values") or [{}]
            out[item["name"]] = item.get("total_value", {}).get("value", vals[0].get("value"))
        if "ig_reels_avg_watch_time" in out:
            out["avg_watch_time_ms"] = out.pop("ig_reels_avg_watch_time")
        return out

    def account_insights(self, metrics: str = "reach,follower_count,profile_views,accounts_engaged",
                         period: str = "day") -> dict[str, Any]:
        return self._request("GET", f"{self.user_id}/insights", {"metric": metrics, "period": period})

    def comments(self, media_id: str) -> list[dict[str, Any]]:
        data = self._request("GET", f"{media_id}/comments", {"fields": "id,text,username,timestamp,like_count"})
        return data.get("data", [])

    def publishing_limit(self) -> dict[str, Any]:
        data = self._request("GET", f"{self.user_id}/content_publishing_limit", {"fields": "quota_usage,config"})
        return (data.get("data") or [{}])[0]

    def publish(self, post: dict[str, Any]) -> str:
        mt = post["media_type"]
        params: dict[str, Any] = {"caption": post.get("caption", "")}
        if mt == "IMAGE":
            params["image_url"] = post["media_url"]
        elif mt in ("REELS", "STORIES"):
            params["media_type"] = mt
            key = "video_url" if post.get("media_url", "").lower().endswith((".mp4", ".mov")) else "image_url"
            params[key] = post["media_url"]
            if mt == "STORIES":
                params.pop("caption")
        elif mt == "CAROUSEL":
            children = [self._write(f"{self.user_id}/media", {"image_url": u, "is_carousel_item": "true"})["id"]
                        for u in post["children_urls"]]
            params.update({"media_type": "CAROUSEL", "children": ",".join(children)})
        else:
            raise PlatformError(f"unsupported media_type {mt}")
        container = self._write(f"{self.user_id}/media", params)["id"]
        if not self.dry_run:
            self._wait_ready(container)
        return self._write(f"{self.user_id}/media_publish", {"creation_id": container})["id"]

    def _wait_ready(self, container_id: str, timeout_s: float = 300) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            status = self._request("GET", container_id, {"fields": "status_code"}).get("status_code")
            if status in ("FINISHED", "PUBLISHED"):
                return
            if status in ("ERROR", "EXPIRED"):
                raise PlatformError(f"container {container_id} status {status}")
            time.sleep(5)
        raise PlatformError(f"container {container_id} not ready after {timeout_s}s", retryable=True)

    def reply_comment(self, comment_id: str, text: str) -> str:
        return self._write(f"{comment_id}/replies", {"message": text})["id"]

    def hide_comment(self, comment_id: str, hide: bool = True) -> None:
        self._write(comment_id, {"hide": str(hide).lower()})

    def refresh_token(self) -> dict[str, Any]:
        data = self._request("GET", "refresh_access_token", {"grant_type": "ig_refresh_token"}, base=self.host)
        if "access_token" in data:
            self._token = data["access_token"]
        return data
