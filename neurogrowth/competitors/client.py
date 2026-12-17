from __future__ import annotations

import re
import time
from typing import Any

import httpx

FIELDS = ("username,name,biography,website,followers_count,follows_count,media_count,profile_picture_url,"
          "media.limit({n}){{id,caption,media_type,media_product_type,timestamp,like_count,comments_count,permalink}}")
USERNAME_RE = re.compile(r"^[A-Za-z0-9._]{1,30}$")


class CompetitorError(RuntimeError):
    def __init__(self, message: str, status: str):
        super().__init__(message)
        self.status = status


class BusinessDiscoveryClient:
    def __init__(self, access_token: str, ig_user_id: str, host: str = "https://graph.facebook.com",
                 api_version: str = "v26.0", http: httpx.Client | None = None):
        self._token = access_token
        self.ig_user_id = ig_user_id
        self.base = f"{host.rstrip('/')}/{api_version}"
        self.http = http or httpx.Client(timeout=30)

    def fetch(self, username: str, media_limit: int = 30) -> dict[str, Any]:
        if not USERNAME_RE.match(username):
            raise CompetitorError(f"geçersiz kullanıcı adı: {username!r}", "error")
        fields = f"business_discovery.username({username}){{{FIELDS.format(n=media_limit)}}}"
        r = self.http.get(f"{self.base}/{self.ig_user_id}", params={"fields": fields, "access_token": self._token})
        data = r.json() if r.content else {}
        if r.status_code >= 400 or "error" in data:
            err = data.get("error", {})
            code, msg = err.get("code"), err.get("message", r.text[:200])
            if code == 190:
                raise CompetitorError("Facebook token geçersiz ya da süresi dolmuş", "no_access")
            if code in (4, 17, 32, 613):
                raise CompetitorError("Graph API hız sınırı", "rate_limited")
            if code in (10, 200) or "permission" in msg.lower():
                raise CompetitorError(f"izin eksik: {msg}", "no_access")
            if code == 110 or "cannot be found" in msg.lower() or "invalid user" in msg.lower():
                raise CompetitorError("hesap bulunamadı ya da profesyonel/herkese açık değil", "not_found")
            raise CompetitorError(f"Graph API {r.status_code}: {msg}", "error")
        bd = data.get("business_discovery")
        if not bd:
            raise CompetitorError("hesap bulunamadı ya da profesyonel/herkese açık değil", "not_found")
        bd["media"] = (bd.get("media") or {}).get("data", [])
        bd["fetched_at"] = time.time()
        return bd
