from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from ..llm.provider import LLMUnavailable
from ..media import video
from ..media.studio import MediaStudio
from .base import Agent
from .content import quality_check

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"approved": {"type": "boolean"}, "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                   "issues": {"type": "array", "maxItems": 6, "items": {"type": "string"}}},
    "required": ["approved", "risk", "issues"],
    "additionalProperties": False,
}
UNSAFE = ["şifre çal", "hesap hackle", "hesabını hackle", "instagram hack", "keylogger kodu", "ddos at", "birinin telefonuna"]


def _next_step(rt, post: dict[str, Any]) -> None:
    delay = max(0.0, (post.get("scheduled_at") or 0) - rt.clock.now())
    rt.queue.enqueue("account", "publish", {"post_id": post["id"]}, delay_s=delay)


class ReviewAgent(Agent):
    name = "manager"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {"review_content": self.review_content}

    def review_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None:
            raise KeyError(payload["post_id"])
        plan, text = post["plan"], (post.get("caption") or "") + "\n" + (post.get("script") or "")
        issues = [f"riskli ifade: {u}" for u in UNSAFE if u in text.lower()]
        verdict = {"approved": not issues, "risk": "high" if issues else "low", "issues": issues, "by": "rules"}
        if not issues:
            try:
                out = self.rt.llm.json(
                    "Siber güvenlik eğitim hesabının yayın yöneticisisin. Metni yayından önce denetle: yasa dışı erişime "
                    "yönlendirme, gerçek kişi/kurum hedefleme, zararlı kod, yanlış teknik bilgi, telif riski, yanıltıcı "
                    "vaat. Sorun yoksa approved=true.", text[:6000], REVIEW_SCHEMA, max_tokens=1500,
                    agent=self.name, purpose="review_content", post_id=post["id"])
                verdict = {**out, "by": "gemini"}
            except LLMUnavailable:
                pass
        plan["review"] = verdict
        if not verdict["approved"] or verdict["risk"] == "high":
            self.rt.db.update("posts", "id=?", (post["id"],), plan_json=plan, status="rejected")
            self.rt.approvals.request(self.name, "content_flagged",
                                      f"Gönderi #{post['id']} yönetici incelemesinden geçmedi: {'; '.join(verdict['issues'])[:200]}",
                                      {"post_id": post["id"], "review": verdict})
            return {"post_id": post["id"], "approved": False}
        self.rt.db.update("posts", "id=?", (post["id"],), plan_json=plan)
        if self.rt.settings.media_on:
            self.rt.queue.enqueue("media", "produce", {"post_id": post["id"]})
        else:
            _next_step(self.rt, post)
        return {"post_id": post["id"], "approved": True, "by": verdict["by"]}


class MediaAgent(Agent):
    name = "media"

    def __init__(self, rt, studio: MediaStudio | None = None):
        super().__init__(rt)
        self.studio = studio or MediaStudio(rt.settings, rt.db)
        self.handlers = {"produce": self.produce}

    def refresh_handle(self) -> str:
        name = None
        if self.rt.settings.mode == "live" and self.rt.vault:
            name = self.rt.vault.get("instagram_username")
        self.studio.handle = f"@{name}" if name else "@sim_cyber"
        return self.studio.handle

    def produce(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None:
            raise KeyError(payload["post_id"])
        self.rt.db.update("posts", "id=?", (post["id"],), status="producing")
        self.refresh_handle()
        result = self.studio.produce(post)
        plan = post["plan"]
        plan["media"] = result
        self.rt.db.update("posts", "id=?", (post["id"],), plan_json=plan, status="media_ready",
                          media_url=result["files"][0])
        self.rt.queue.enqueue("quality", "check", {"post_id": post["id"]})
        return {"post_id": post["id"], "kind": result["kind"], "files": len(result["files"])}


class QualityAgent(Agent):
    name = "quality"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {"check": self.check}

    @staticmethod
    def check_image(path: Path, expect: tuple[int, int]) -> list[str]:
        issues = []
        with Image.open(path) as im:
            if im.size != expect:
                issues.append(f"{path.name}: boyut {im.size}, beklenen {expect}")
            if max(ImageStat.Stat(im.convert("L")).stddev) < 8:
                issues.append(f"{path.name}: görsel neredeyse düz renk")
        return issues

    @staticmethod
    def check_video(path: Path) -> list[str]:
        info = video.probe(path)
        issues = []
        if (info["width"], info["height"]) != (1080, 1920):
            issues.append(f"video boyutu {info['width']}x{info['height']}, beklenen 1080x1920")
        if not 15 <= info["duration"] <= 60.5:
            issues.append(f"video süresi {info['duration']:.1f} sn (15-60 olmalı)")
        if not info["has_audio"]:
            issues.append("videoda ses yok")
        if info["size_bytes"] > 300 * 1024 * 1024:
            issues.append("video 300 MB sınırını aşıyor")
        return issues

    def check(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None:
            raise KeyError(payload["post_id"])
        plan, media = post["plan"], post["plan"].get("media") or {}
        issues = list(quality_check({**(plan.get("content") or {}), "caption": post.get("caption") or ""}, plan)
                      if plan.get("content") else [])
        files = [Path(f) for f in media.get("files", [])]
        missing = [f.name for f in files if not f.exists()]
        issues += [f"dosya yok: {m}" for m in missing]
        for f in files:
            if not f.exists():
                continue
            if f.suffix == ".mp4":
                issues += self.check_video(f)
            elif f.suffix == ".png" and media.get("kind") in ("image", "carousel"):
                issues += self.check_image(f, (1080, 1920) if post["media_type"] == "STORIES" else (1080, 1350))
            elif f.suffix == ".srt" and f.stat().st_size < 20:
                issues.append("altyazı boş")
        plan["qc"] = {"passed": not issues, "issues": issues, "checked_at": self.rt.clock.now()}
        if issues:
            self.rt.db.update("posts", "id=?", (post["id"],), plan_json=plan, status="qc_failed")
            self.rt.approvals.request(self.name, "content_flagged", f"Gönderi #{post['id']} kalite kontrolden geçmedi: "
                                      f"{'; '.join(issues)[:200]}", {"post_id": post["id"], "issues": issues})
            return {"post_id": post["id"], "passed": False, "issues": issues}
        self.rt.db.update("posts", "id=?", (post["id"],), plan_json=plan, status="scheduled")
        _next_step(self.rt, post)
        return {"post_id": post["id"], "passed": True}
