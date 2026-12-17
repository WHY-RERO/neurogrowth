from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
import numpy as np

from ..brain.encoder import TOPICS
from ..llm.provider import LLMUnavailable
from .base import Agent

FEEDS = {
    "thehackernews": "https://feeds.feedburner.com/TheHackersNews",
    "bleepingcomputer": "https://www.bleepingcomputer.com/feed/",
}
CISA_KEV = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

KEYWORDS: dict[str, list[str]] = {
    "ethical_hacking": ["ethical hack", "bug bounty", "ctf", "red team"],
    "kali_linux": ["kali"],
    "penetration_testing": ["pentest", "penetration test", "burp", "metasploit"],
    "python": ["python", "pypi"],
    "linux": ["linux", "kernel", "ubuntu", "debian", "systemd"],
    "ai_security": [" ai ", "llm", "chatgpt", "prompt injection", "deepfake", "machine learning", "claude", "gemini"],
    "vulnerabilities": ["cve-", "vulnerability", "zero-day", "0-day", "patch", "flaw", "rce"],
    "attack_analysis": ["attack", "breach", "hacked", "apt", "campaign", "ddos", "phishing"],
    "malware_analysis": ["malware", "ransomware", "trojan", "botnet", "stealer", "backdoor", "loader"],
    "security_tools": ["tool", "open-source", "nmap", "wireshark", "scanner", "framework"],
    "security_news": [],
}


def classify_topics(text: str) -> list[str]:
    t = f" {text.lower()} "
    hits = [topic for topic, kws in KEYWORDS.items() if any(k in t for k in kws)]
    return hits or ["security_news"]


class ResearchAgent(Agent):
    name = "research"

    def __init__(self, rt, http: httpx.Client | None = None):
        super().__init__(rt)
        self.http = http
        self.handlers = {"scan_trends": self.scan_trends, "scan_competitors": self.scan_competitors}

    def competitor_client(self):
        from ..competitors.client import BusinessDiscoveryClient
        v = self.rt.vault
        token, uid = (v.get("facebook_access_token"), v.get("facebook_ig_user_id")) if v else (None, None)
        if not token or not uid:
            return None
        return BusinessDiscoveryClient(token, uid, self.rt.settings.graph_fb_host, self.rt.settings.graph_api_version)

    def scan_competitors(self, payload: dict[str, Any]) -> dict[str, Any]:
        from ..competitors import analysis
        from ..competitors.client import CompetitorError
        client = payload.get("_client") or self.competitor_client()
        comps = self.rt.db.all("SELECT username FROM competitors")
        if client is None:
            for c in comps:
                self.rt.db.update("competitors", "username=?", (c["username"],), last_status="no_access",
                                  last_error="facebook_access_token / facebook_ig_user_id kasada yok")
            return {"skipped": "no Business Discovery credentials"}
        done = 0
        for c in comps:
            try:
                analysis.store(self.rt.db, c["username"], client.fetch(c["username"]))
                done += 1
            except CompetitorError as exc:
                self.rt.db.update("competitors", "username=?", (c["username"],), last_status=exc.status,
                                  last_error=str(exc)[:300], last_checked=self.rt.clock.now())
                if exc.status == "rate_limited":
                    break
        report = analysis.analyze(self.rt.db)
        self._competitor_insights(report)
        return {"fetched": done, "of": len(comps)}

    def _competitor_insights(self, report: dict[str, Any]) -> None:
        if not report["total_posts"]:
            return
        facts = {"konular": [(t["topic"], round(t["share"], 3), t["avg_engagement_rate"]) for t in report["topics"]],
                 "formatlar": [(f["fmt"], round(f["share"], 3), f["avg_engagement_rate"]) for f in report["formats"]],
                 "az_islenen": [g["topic"] for g in report["gaps"]],
                 "paylasim_sikligi": [(c["username"], c.get("posts_per_week")) for c in report["competitors"]]}
        try:
            out = self.rt.llm.json(
                "Siber güvenlik Instagram hesapları için rekabet analistisin. Yalnızca verilen özet sayılara dayan; "
                "rakip içeriklerini kopyalamayı önerme, özgün açılar öner. engagement değeri yoksa 'bilinmiyor' de.",
                str(facts), COMPETITOR_SCHEMA, max_tokens=3000, agent=self.name, purpose="competitor_insights")
        except LLMUnavailable:
            return
        out["ts"] = self.rt.clock.now()
        self.rt.db.kv_set("competitor_insights", out)
        self.rt.memory.add("insight", "Rakip analizi: " + out["summary"], salience=0.5)

    def _fetch_live(self) -> list[dict[str, Any]]:
        http = self.http or httpx.Client(timeout=20, follow_redirects=True,
                                         headers={"User-Agent": "NeuroGrowth-research/0.1"})
        items: list[dict[str, Any]] = []
        errors = []
        for name, url in FEEDS.items():
            try:
                root = ET.fromstring(http.get(url).content)
                for it in root.iter("item"):
                    title = (it.findtext("title") or "").strip()
                    link = (it.findtext("link") or "").strip()
                    pub = it.findtext("pubDate")
                    ts = parsedate_to_datetime(pub).timestamp() if pub else time.time()
                    items.append({"title": title, "url": link, "source": name, "ts": ts,
                                  "summary": re.sub("<[^>]+>", "", it.findtext("description") or "")[:400]})
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}")
        try:
            kev = http.get(CISA_KEV).json()
            for v in kev.get("vulnerabilities", [])[-40:]:
                ts = time.mktime(time.strptime(v["dateAdded"], "%Y-%m-%d"))
                items.append({"title": f"{v['cveID']} {v['vendorProject']} {v['product']}: {v['vulnerabilityName']}",
                              "url": f"https://nvd.nist.gov/vuln/detail/{v['cveID']}", "source": "cisa_kev",
                              "ts": ts, "summary": v.get("shortDescription", "")[:400]})
        except Exception as exc:
            errors.append(f"cisa_kev: {type(exc).__name__}")
        if errors:
            self.rt.db.log("warning", self.name, "source errors: " + ", ".join(errors))
        return items

    def _fetch_sim(self) -> list[dict[str, Any]]:
        rng = np.random.default_rng(int(self.rt.clock.now() // 43200))
        hot = rng.choice(TOPICS, size=3, replace=False)
        now = self.rt.clock.now()
        return [{"title": f"Simulated headline about {t.replace('_', ' ')} #{i}", "url": f"sim://news/{t}/{i}",
                 "source": "simulated", "ts": now - float(rng.random()) * 86400, "summary": ""}
                for t in hot for i in range(int(rng.integers(2, 6)))]

    def scan_trends(self, payload: dict[str, Any]) -> dict[str, Any]:
        items = self._fetch_live() if self.rt.settings.mode == "live" else self._fetch_sim()
        now = self.rt.clock.now()
        scores = {t: 0.0 for t in TOPICS}
        top_items: dict[str, list[dict]] = {t: [] for t in TOPICS}
        for it in items:
            age_h = max(0.0, (now - it["ts"]) / 3600)
            w = float(np.exp(-age_h / 48))
            it["topics"] = classify_topics(it["title"] + " " + it.get("summary", ""))
            for t in it["topics"]:
                scores[t] += w
                top_items[t].append(it)
        mx = max(scores.values()) or 1.0
        trend = {t: round(s / mx, 3) for t, s in scores.items()}
        for t in TOPICS:
            top_items[t] = sorted(top_items[t], key=lambda x: -x["ts"])[:5]
        self.rt.db.kv_set("trends", {"ts": now, "scores": trend, "items": top_items})
        for it in sorted(items, key=lambda x: -x["ts"])[:10]:
            self.rt.memory.add("trend", f"{it['title']} ({it['source']})", salience=0.2,
                               meta={"url": it["url"], "topics": it["topics"]})
        analysis = self._analyze(items)
        return {"n_items": len(items), "top": sorted(trend.items(), key=lambda kv: -kv[1])[:3],
                "llm_analysis": bool(analysis)}

    def _analyze(self, items: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not items:
            return None
        lines = "\n".join(f"- [{it['source']}] {it['title']} ({it['url']})" for it in sorted(items, key=lambda x: -x["ts"])[:25])
        try:
            out = self.rt.llm.json(
                "Türkçe bir siber güvenlik eğitim hesabının trend analistisin. Yalnızca verilen başlıklara dayan, "
                "uydurma bilgi ekleme. Eğitici ve etik içerik fırsatlarını seç.",
                f"Son başlıklar:\n{lines}\n\nEn fazla 3 içerik fırsatı öner. topic alanı verilen listeden olmalı; "
                "source_url ilgili başlığın adresi olmalı.", TREND_SCHEMA, max_tokens=3000,
                agent=self.name, purpose="analyze_trends")
        except LLMUnavailable as exc:
            self.rt.db.log("info", self.name, f"trend analysis without LLM: {exc}")
            return None
        out["ts"] = self.rt.clock.now()
        self.rt.db.kv_set("trend_analysis", out)
        self.rt.memory.add("insight", "Trend analizi: " + out["summary"], salience=0.4,
                           meta={"opportunities": out["opportunities"]})
        return out


COMPETITOR_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "opportunities": {"type": "array", "maxItems": 5, "items": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": TOPICS}, "format": {"type": "string",
                           "enum": ["REELS", "CAROUSEL", "IMAGE", "STORIES"]}, "idea": {"type": "string"},
                           "why": {"type": "string"}},
            "required": ["topic", "format", "idea", "why"], "additionalProperties": False}},
    },
    "required": ["summary", "opportunities"],
    "additionalProperties": False,
}

TREND_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "opportunities": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": TOPICS}, "angle": {"type": "string"},
                           "why_now": {"type": "string"}, "source_url": {"type": "string"}},
            "required": ["topic", "angle", "why_now", "source_url"], "additionalProperties": False}},
    },
    "required": ["summary", "opportunities"],
    "additionalProperties": False,
}
