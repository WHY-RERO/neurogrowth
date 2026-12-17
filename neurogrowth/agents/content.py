from __future__ import annotations

import re
from typing import Any

from ..llm.provider import LLMQuotaExhausted, LLMUnavailable
from .base import Agent

TOPIC_TR = {
    "ethical_hacking": "Etik Hacking", "kali_linux": "Kali Linux", "penetration_testing": "Sızma Testi",
    "python": "Python ile Güvenlik", "linux": "Linux", "ai_security": "Yapay Zekâ Güvenliği",
    "vulnerabilities": "Güvenlik Açıkları", "attack_analysis": "Siber Saldırı Analizi",
    "malware_analysis": "Zararlı Yazılım Analizi", "security_tools": "Güvenlik Araçları",
    "security_news": "Siber Güvenlik Haberleri",
}
HOOK_TR = {
    "question": "Biliyor muydun? {t} hakkında çoğu kişinin yanlış bildiği bir şey var.",
    "shocking_stat": "{t}: Bu rakam seni şaşırtacak.",
    "myth_bust": "{t} hakkında en yaygın efsaneyi çürütüyoruz.",
    "step_by_step": "{t} — 3 adımda öğren.",
    "story": "Bir gün bir güvenlik ekibi şunu fark etti… ({t})",
    "news_flash": "SON DAKİKA • {t}",
}
BASE_TAGS = ["#siberguvenlik", "#cybersecurity", "#infosec"]
TOPIC_TAGS = {
    "ethical_hacking": ["#ethicalhacking", "#bugbounty"], "kali_linux": ["#kalilinux", "#linux"],
    "penetration_testing": ["#pentest", "#redteam"], "python": ["#python", "#coding"],
    "linux": ["#linux", "#sysadmin"], "ai_security": ["#aisecurity", "#yapayzeka"],
    "vulnerabilities": ["#cve", "#vulnerability"], "attack_analysis": ["#threatintel", "#blueteam"],
    "malware_analysis": ["#malwareanalysis", "#reverseengineering"], "security_tools": ["#securitytools", "#opensource"],
    "security_news": ["#cybernews", "#guvenlik"],
}
CAPTION_TARGET = {"short": (60, 300), "medium": (300, 900), "long": (900, 2000)}

SYSTEM = """Sen Türkçe bir siber güvenlik eğitim hesabı için içerik yazarısın.
Kurallar:
- Eğitim ve savunma odaklı yaz. Yalnızca sahibi olunan veya yazılı izin alınmış sistemlerde/lab ortamlarında
  denenebilecek teknikleri anlat ve bunu belirt.
- Çalışan zararlı kod, gerçek kişi/kurumlara yönelik saldırı adımları, kimlik bilgisi çalma yöntemleri verme.
- Teknik iddiaların doğru olsun; emin olmadığın bilgiyi yazma. Haber içeriklerinde yalnızca verilen kaynaklardaki
  bilgiyi kullan ve kaynağı açıklamaya ekle.
- Rakip içerikleri kopyalama; özgün anlatım kullan.
- Abartılı clickbait veya yanıltıcı vaat kullanma."""

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "hook_line": {"type": "string"},
        "script_beats": {"type": "array", "items": {"type": "string"}},
        "caption": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}},
        "cover_text": {"type": "string"},
        "technical_claims": {"type": "array", "items": {"type": "string"}},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "hook_line", "script_beats", "caption", "hashtags", "cover_text", "technical_claims", "sources"],
    "additionalProperties": False,
}


def quality_check(content: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    issues = []
    lo, hi = CAPTION_TARGET[plan.get("caption_length", "medium")]
    n = len(content["caption"])
    if n > 2200:
        issues.append("caption exceeds Instagram 2200 char limit")
    elif not (lo * 0.6 <= n <= hi * 1.4):
        issues.append(f"caption length {n} outside target {lo}-{hi}")
    if len(content["hashtags"]) > 10:
        issues.append("too many hashtags (>10)")
    if any(not re.fullmatch(r"#[\wçğıöşüÇĞİÖŞÜ]+", h) for h in content["hashtags"]):
        issues.append("malformed hashtag")
    if plan.get("topic") == "security_news" and not content.get("sources"):
        issues.append("news content without source")
    banned = ["şifre çal", "hesap hackle", "instagram hack", "keylogger kodu"]
    if any(b in content["caption"].lower() for b in banned):
        issues.append("unsafe phrasing")
    return issues


class ContentAgent(Agent):
    name = "content"

    def __init__(self, rt):
        super().__init__(rt)
        self.handlers = {"create_content": self.create_content}

    def _sources(self, topic: str) -> list[dict[str, Any]]:
        tr = self.rt.db.kv_get("trends") or {}
        return (tr.get("items") or {}).get(topic, [])[:3]

    def _template(self, plan: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
        t = TOPIC_TR[plan["topic"]]
        hook = HOOK_TR[plan["hook"]].format(t=t)
        beats = [hook, f"{t} nedir ve neden önemli?", "Pratik örnek (yalnızca kendi lab ortamında)",
                 "Korunma / savunma önerisi", "Kaydet ve sonraki bölüm için takip et"]
        lo, _ = CAPTION_TARGET[plan["caption_length"]]
        body = hook
        if plan["caption_length"] != "short":
            body += "\n\n" + "\n".join(f"• {b}" for b in beats[1:4])
        if sources:
            body += "\n\nKaynak: " + ", ".join(s["url"] for s in sources[:2])
        body += "\n\n⚠️ Eğitim amaçlıdır; yalnızca izinli sistemlerde uygulayın.\n💾 Kaydet, paylaş, takip et."
        while len(body) < lo:
            body += f"\n\n{t} serimizin devamı için profili takip et."
        return {"title": t, "hook_line": hook, "script_beats": beats, "caption": body,
                "hashtags": BASE_TAGS + TOPIC_TAGS[plan["topic"]], "cover_text": hook[:40],
                "technical_claims": [], "sources": [s["url"] for s in sources], "generator": "template"}

    def _llm(self, plan: dict[str, Any], sources: list[dict[str, Any]], lessons: list[str],
             post_id: int | None = None) -> dict[str, Any]:
        lo, hi = CAPTION_TARGET[plan["caption_length"]]
        src = "\n".join(f"- {s['title']} ({s['url']}): {s.get('summary', '')}" for s in sources) or "- (kaynak yok)"
        prompt = (
            f"Konu: {TOPIC_TR[plan['topic']]}\nFormat: {plan['media_type']} (süre: {plan['duration']})\n"
            f"Açılış (hook) tarzı: {plan['hook']}\nAçıklama uzunluğu: {lo}-{hi} karakter\n"
            f"Dil: {'Türkçe' if plan['language'] == 'tr' else 'English'}\n"
            f"Kaynaklar:\n{src}\nGeçmiş performanstan dersler:\n" + "\n".join(f"- {x}" for x in lessons[:5]) +
            "\n\nBir gönderi üret: 'script_beats' sahne sahne, seslendirilecek ve slaytta gösterilecek düz anlatım cümleleri olsun: zaman damgası ('0-5 sn'), 'Sahne/Slayt N', 'Ekranda ... belirir' gibi çekim/görsel yönergeleri YAZMA. En fazla 6 hashtag. "
            "'technical_claims' içine doğrulanması gereken teknik iddiaları ayrı ayrı yaz.")
        out = self.rt.llm.json(SYSTEM, prompt, SCHEMA, agent=self.name, purpose="create_content", post_id=post_id)
        out["generator"] = "gemini"
        return out

    def create_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        post = self.rt.db.one("SELECT * FROM posts WHERE id=?", (payload["post_id"],))
        if post is None:
            raise KeyError(payload["post_id"])
        plan = post["plan"]
        sources = self._sources(plan["topic"])
        lessons = [m["text"] for m in self.rt.memory.search(f"{plan['topic']} {plan['media_type']} {plan['hook']}",
                                                            k=5, long_term_only=True)]
        try:
            content = self._llm(plan, sources, lessons, post_id=post["id"])
        except LLMQuotaExhausted:
            raise
        except (LLMUnavailable, ValueError) as exc:
            self.rt.db.log("info", self.name, f"LLM not used for post {post['id']}: {exc}")
            content = self._template(plan, sources)
        issues = quality_check(content, plan)
        if issues and content["generator"] == "gemini":
            self.rt.db.log("warning", self.name, f"post {post['id']} quality issues {issues}; using template")
            content = self._template(plan, sources)
            issues = quality_check(content, plan)
        caption = content["caption"].rstrip() + "\n\n" + " ".join(content["hashtags"])
        plan["content"] = {k: v for k, v in content.items() if k != "caption"}
        plan["content"]["quality_issues"] = issues
        self.rt.db.update("posts", "id=?", (post["id"],), caption=caption, script="\n".join(content["script_beats"]),
                          plan_json=plan, status="scripted")
        self.rt.queue.enqueue("manager", "review_content", {"post_id": post["id"]})
        return {"post_id": post["id"], "status": "scripted", "generator": content["generator"], "issues": issues}
