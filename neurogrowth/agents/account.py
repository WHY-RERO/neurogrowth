from __future__ import annotations

from typing import Any

from ..llm.provider import LLMUnavailable
from ..media.share import HostingError, get_host
from .base import Agent

METRIC_HORIZONS_H = [24, 168, 720]
ENGAGEMENT_CHECKS_H = [2, 8, 24, 72]
TOKEN_WARN_DAYS = 10
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {"bio": {"type": "string"}, "highlights": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
                   "rationale": {"type": "string"}},
    "required": ["bio", "highlights", "rationale"],
    "additionalProperties": False,
}


class AccountAgent(Agent):
    name = "account"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {
            "publish": self.publish,
            "execute_approved": self.execute_approved,
            "propose_profile_update": self.propose_profile_update,
            "suggest_profile": self.suggest_profile,
            "security_check": self.security_check,
        }

    def _posts_last_24h(self) -> int:
        return self.rt.db.scalar("SELECT COUNT(*) FROM posts WHERE status='published' AND published_at>?",
                                 (self.rt.clock.now() - 86400,)) or 0

    def publish(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None:
            raise KeyError(payload["post_id"])
        if post["status"] == "published":
            return {"post_id": post["id"], "skipped": "already published"}
        if self._posts_last_24h() >= self.rt.settings.max_posts_per_day:
            self.rt.queue.enqueue(self.name, "publish", {"post_id": post["id"]}, delay_s=6 * 3600)
            return {"post_id": post["id"], "deferred": "daily cap reached"}
        if not payload.get("approved") and self.rt.approvals.needs_approval("publish_post"):
            if post["status"] != "awaiting_approval":
                aid = self.rt.approvals.request(self.name, "publish_post",
                                                f"Yayınla: {post['topic']} / {post['media_type']}",
                                                {"post_id": post["id"], "caption": post["caption"]})
                self.rt.db.update("posts", "id=?", (post["id"],), status="awaiting_approval")
                return {"post_id": post["id"], "approval_id": aid}
            return {"post_id": post["id"], "waiting": "approval"}
        shared = False
        if self.rt.settings.mode == "live" and not str(post.get("media_url") or "").startswith("https://"):
            urls, why = self._public_urls(post)
            if urls is None:
                self.rt.db.update("posts", "id=?", (post["id"],), status="ready_manual")
                self.rt.approvals.request(self.name, "manual_publish",
                                          f"Gönderi #{post['id']} hazır: medya panelde. Instagram uygulamasından elle paylaş "
                                          f"(herkese açık adres kurulamadı: {why}).", {"post_id": post["id"]})
                return {"post_id": post["id"], "manual": True, "reason": why}
            post = {**post, "media_url": urls[0], "children_urls": urls}
            shared = True
        limit = self.rt.platform.publishing_limit()
        if limit.get("quota_usage", 0) >= limit.get("config", {}).get("quota_total", 100) - 5:
            raise RuntimeError("Instagram API publishing quota nearly exhausted")
        try:
            media_id = self.rt.platform.publish({**post, "plan": post["plan"]})
        finally:
            if shared:
                get_host(self.rt.settings, self.rt.db).revoke(post["id"])
        now = self.rt.clock.now()
        self.rt.db.update("posts", "id=?", (post["id"],), status="published", ig_media_id=media_id, published_at=now)
        for h in METRIC_HORIZONS_H:
            self.rt.queue.enqueue("analytics", "collect", {"post_id": post["id"], "horizon_h": h}, delay_s=h * 3600)
        for h in ENGAGEMENT_CHECKS_H:
            self.rt.queue.enqueue("engagement", "process_comments", {"post_id": post["id"]}, delay_s=h * 3600)
        self.rt.db.decision(self.name, f"published:{post['id']}", f"media_id={media_id}")
        return {"post_id": post["id"], "media_id": media_id}

    def _public_urls(self, post: dict[str, Any]) -> tuple[list[str] | None, str]:
        files = [f for f in ((post["plan"].get("media") or {}).get("files") or [])]
        if post["media_type"] == "CAROUSEL":
            files = [f for f in files if f.endswith(".png")]
        elif post["media_type"] == "REELS":
            files = [f for f in files if f.endswith(".mp4")][:1]
        else:
            files = files[:1]
        if not files:
            return None, "gönderinin medya dosyası yok"
        host = get_host(self.rt.settings, self.rt.db)
        if not host.enabled:
            return None, "herkese açık yayın kapalı ya da cloudflared kurulu değil"
        try:
            return host.share(files, post_id=post["id"]), ""
        except HostingError as exc:
            self.rt.db.log("warning", self.name, f"public hosting failed for post {post['id']}: {exc}")
            return None, str(exc)[:200]

    def execute_approved(self, payload: dict[str, Any]) -> dict[str, Any]:
        appr = self.rt.db.one("SELECT * FROM approvals WHERE id=?", (payload["approval_id"],))
        if appr is None or appr["status"] != "approved":
            raise ValueError("approval missing or not approved")
        if appr["action"] == "publish_post":
            res = self.publish({"post_id": appr["payload"]["post_id"], "approved": True})
        else:
            res = {"manual_action_required": appr["summary"]}
        self.rt.approvals.mark_executed(appr["id"])
        return res

    def suggest_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        prof = self.rt.platform.profile()
        best = self.rt.db.all("SELECT key, value FROM strategies WHERE n>=3 ORDER BY value DESC LIMIT 5")
        try:
            out = self.rt.llm.json(
                "Türkçe siber güvenlik eğitim hesabı için Instagram profil metni yazarısın. Biyografi en fazla 150 "
                "karakter, net değer önerisi, abartısız. Yasa dışı hacking çağrışımı yapma.",
                f"Mevcut biyografi: {prof.get('biography', '')!r}\nKullanıcı adı: {prof.get('username')}\n"
                f"İyi performans gösteren içerikler: {[b['key'] for b in best] or 'henüz yok'}",
                PROFILE_SCHEMA, max_tokens=1500, agent=self.name, purpose="suggest_profile")
        except LLMUnavailable as exc:
            return {"skipped": str(exc)}
        out["bio"] = out["bio"][:150]
        return self.propose_profile_update({"source": "gemini", "current_bio": prof.get("biography"), **out})

    def propose_profile_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        aid = self.rt.approvals.request(
            self.name, "profile_update",
            "Profil güncellemesi önerisi (Instagram API desteklemiyor, uygulamada elle yapılmalı)", payload)
        return {"approval_id": aid}

    def security_check(self, payload: dict[str, Any]) -> dict[str, Any]:
        findings = []
        try:
            prof = self.rt.platform.profile()
        except Exception as exc:
            findings.append(f"profile read failed: {exc}")
            prof = {}
        vault = self.rt.vault
        exp = vault.get("instagram_token_expires_at") if vault else None
        if exp:
            days = (float(exp) - self.rt.clock.now()) / 86400
            if days < TOKEN_WARN_DAYS:
                findings.append(f"access token expires in {days:.1f} days")
                if self.rt.settings.mode == "live" and days > 0 and hasattr(self.rt.platform, "refresh_token"):
                    data = self.rt.platform.refresh_token()
                    if "access_token" in data:
                        vault.set("instagram_access_token", data["access_token"])
                        vault.set("instagram_token_expires_at", str(self.rt.clock.now() + float(data.get("expires_in", 0))))
                        findings.append("token refreshed")
        last = self.rt.db.kv_get("last_profile")
        if last and prof and last.get("username") != prof.get("username"):
            findings.append(f"username changed {last.get('username')} -> {prof.get('username')} (not by this system)")
        if prof:
            self.rt.db.kv_set("last_profile", {k: prof.get(k) for k in ("username", "biography")})
        for f in findings:
            self.rt.db.log("warning", self.name, f"security: {f}")
        return {"findings": findings}
