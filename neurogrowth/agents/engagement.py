from __future__ import annotations

import re
from typing import Any

from ..llm.provider import LLMUnavailable
from .base import Agent

SPAM = re.compile(r"(https?://|www\.|\.biz\b|\.xyz\b|takip et takip|follow ?4 ?follow|f4f|bedava takip|free follow|"
                  r"dm for (promo|collab)|promo(te)? (your|page)|crypto ?(signal|invest)|kazan[cç] fırsat)", re.I)
TOXIC = re.compile(r"\b(aptal|salak|gerizekal|idiot|stupid|siktir|amk)\w*", re.I)
BUSINESS = re.compile(r"(iş ?birliği|sponsor|reklam|collab|partnership|business inquiry|fiyat teklifi)", re.I)
QUESTION = re.compile(r"(\?|\bnasıl\b|\bneden\b|\bhangi\b|\bne zaman\b|\bnerede\b|\bhow\b|\bwhat\b|\bwhy\b|\bwhich\b)", re.I)
PRAISE = re.compile(r"(teşekkür|sağ ?ol|harika|süper|mükemmel|eline sağlık|çok iyi|great|thanks|awesome|love)", re.I)
MALICIOUS_REQUEST = re.compile(r"(hesab\w* (hack|çal|kır)|şifre\w* (bul|çal|kır)|instagram hack|whatsapp hack|"
                               r"birinin (hesab|telefon)|hack (my|his|her) (ex|girlfriend|boyfriend))", re.I)

REPLY_TEMPLATES = {
    "question": "Güzel soru! Bir sonraki içerikte detaylı anlatacağım; şimdilik resmi dokümantasyona göz atmanı öneririm. 🙌",
    "praise": "Teşekkürler! 🙏 Desteğin için sağ ol.",
    "malicious_request": "Başkalarının hesaplarına/cihazlarına izinsiz erişim yasa dışıdır; bu konuda yardımcı olamam. "
                         "Kendi lab ortamında öğrenmek istersen TryHackMe / HackTheBox iyi başlangıçlar. 🔐",
}


def classify(text: str) -> tuple[str, int]:
    if SPAM.search(text):
        return "spam", 0
    if TOXIC.search(text):
        return "toxic", 1
    if MALICIOUS_REQUEST.search(text):
        return "malicious_request", 2
    if BUSINESS.search(text):
        return "business", 3
    if QUESTION.search(text):
        return "question", 2
    if PRAISE.search(text):
        return "praise", 1
    return "other", 0


REPLY_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}, "needs_owner": {"type": "boolean"}},
                "required": ["reply", "needs_owner"], "additionalProperties": False}


class EngagementAgent(Agent):
    name = "engagement"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {"process_comments": self.process_comments}

    def _replies_last_hour(self) -> int:
        return self.rt.db.scalar("SELECT COUNT(*) FROM comments WHERE replied_at>?", (self.rt.clock.now() - 3600,)) or 0

    def _reply_text(self, category: str, text: str, post: dict[str, Any]) -> tuple[str, bool]:
        if category == "question":
            try:
                out = self.rt.llm.json(
                    "Siber güvenlik eğitim hesabının yorum yanıtlayıcısısın. Kısa (en fazla 2 cümle), nazik, doğru ve "
                    "etik yanıt ver. Yasa dışı erişim isteklerine yardım etme. Emin değilsen needs_owner=true döndür.",
                    f"Gönderi konusu: {post['topic']}\nYorum: {text}", REPLY_SCHEMA, max_tokens=2000,
                    agent=self.name, purpose="reply_comment", fast=True, post_id=post["id"])
                return out["reply"][:300], bool(out["needs_owner"])
            except LLMUnavailable:
                pass
        return REPLY_TEMPLATES[category], False

    def process_comments(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None or not post["ig_media_id"]:
            raise KeyError(f"post {payload['post_id']} not published")
        counts: dict[str, int] = {}
        for c in self.rt.platform.comments(post["ig_media_id"]):
            if self.rt.db.scalar("SELECT 1 FROM comments WHERE ig_comment_id=?", (c["id"],)):
                continue
            cat, prio = classify(c["text"])
            counts[cat] = counts.get(cat, 0) + 1
            cid = self.rt.db.insert("comments", ig_comment_id=c["id"], post_id=post["id"], username=c.get("username"),
                                    text=c["text"], category=cat, priority=prio, ts=self.rt.clock.now())
            if cat in ("spam", "toxic"):
                self.rt.platform.hide_comment(c["id"], True)
                self.rt.db.log("info", self.name, f"hid {cat} comment {c['id']}")
            elif cat == "business":
                self.rt.approvals.request(self.name, "business_inquiry", f"İş birliği talebi @{c.get('username')}: {c['text'][:120]}",
                                          {"comment_id": c["id"], "post_id": post["id"]})
            elif cat in ("question", "praise", "malicious_request"):
                if self._replies_last_hour() >= self.rt.settings.max_replies_per_hour:
                    continue
                if cat == "praise" and prio < 2 and counts[cat] > 3:
                    continue
                reply, needs_owner = self._reply_text(cat, c["text"], post)
                if needs_owner:
                    self.rt.approvals.request(self.name, "dm_reply", f"Yanıt onayı @{c.get('username')}: {c['text'][:120]}",
                                              {"comment_id": c["id"], "draft": reply})
                    continue
                self.rt.platform.reply_comment(c["id"], reply)
                self.rt.db.update("comments", "id=?", (cid,), reply_text=reply, replied_at=self.rt.clock.now())
            if cat in ("question", "business"):
                self.rt.memory.add("comment", f"[{cat}] {c['text']}", salience=0.3, meta={"post_id": post["id"]})
        return {"post_id": post["id"], "counts": counts}
