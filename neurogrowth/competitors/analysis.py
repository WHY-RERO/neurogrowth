from __future__ import annotations

import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from ..agents.research import classify_topics
from ..brain.encoder import TOPICS
from ..storage.db import Database

FORMAT_LABELS = {"REELS": "Reels", "CAROUSEL": "Carousel", "IMAGE": "Görsel", "VIDEO": "Video", "STORY": "Hikâye"}


def media_format(m: dict[str, Any]) -> str:
    if m.get("media_product_type") == "REELS":
        return "REELS"
    if m.get("media_type") == "CAROUSEL_ALBUM":
        return "CAROUSEL"
    if m.get("media_type") == "VIDEO":
        return "VIDEO"
    return "IMAGE"


def parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except ValueError:
        return None


def store(db: Database, username: str, data: dict[str, Any]) -> int:
    now = time.time()
    db.insert("competitor_snapshots", username=username, ts=now, followers=data.get("followers_count"),
              follows=data.get("follows_count"), media_count=data.get("media_count"),
              profile_json={k: data.get(k) for k in ("username", "name", "biography", "website", "profile_picture_url")})
    n = 0
    for m in data.get("media", []):
        caption = m.get("caption") or ""
        db.execute("INSERT OR REPLACE INTO competitor_media (media_id, username, ts, media_type, product_type, caption, "
                   "like_count, comments_count, permalink, topic, fmt, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (m["id"], username, parse_ts(m.get("timestamp")), m.get("media_type"), m.get("media_product_type"),
                    caption, m.get("like_count"), m.get("comments_count"), m.get("permalink"),
                    classify_topics(caption)[0], media_format(m), now))
        n += 1
    db.update("competitors", "username=?", (username,), last_status="ok", last_error=None, last_checked=now)
    return n


def _eng(row: dict[str, Any], followers: int | None) -> float | None:
    if row["like_count"] is None or row["comments_count"] is None or not followers:
        return None
    return (row["like_count"] + row["comments_count"]) / followers


def analyze(db: Database, window_days: int = 90) -> dict[str, Any]:
    comps = db.all("SELECT * FROM competitors ORDER BY added_at")
    since = time.time() - window_days * 86400
    per: list[dict[str, Any]] = []
    topic_n: Counter = Counter()
    fmt_n: Counter = Counter()
    topic_eng: dict[str, list[float]] = defaultdict(list)
    fmt_eng: dict[str, list[float]] = defaultdict(list)
    top_posts: list[dict[str, Any]] = []
    for c in comps:
        snaps = db.all("SELECT ts, followers, media_count, profile_json FROM competitor_snapshots WHERE username=? "
                       "ORDER BY ts", (c["username"],))
        if not snaps:
            per.append({"username": c["username"], "status": c["last_status"] or "pending", "error": c["last_error"]})
            continue
        last = snaps[-1]
        month = [s for s in snaps if s["ts"] >= time.time() - 30 * 86400]
        media = db.all("SELECT * FROM competitor_media WHERE username=? AND (ts IS NULL OR ts>=?) ORDER BY ts DESC",
                       (c["username"], since))
        stamps = sorted(m["ts"] for m in media if m["ts"])
        span_w = max((stamps[-1] - stamps[0]) / (7 * 86400), 1.0) if len(stamps) >= 2 else None
        hidden = sum(1 for m in media if m["like_count"] is None)
        engs = []
        for m in media:
            e = _eng(m, last["followers"])
            topic_n[m["topic"]] += 1
            fmt_n[m["fmt"]] += 1
            if e is not None:
                engs.append(e)
                topic_eng[m["topic"]].append(e)
                fmt_eng[m["fmt"]].append(e)
                top_posts.append({"username": c["username"], "permalink": m["permalink"], "topic": m["topic"],
                                  "fmt": m["fmt"], "likes": m["like_count"], "comments": m["comments_count"],
                                  "engagement_rate": e, "caption": (m["caption"] or "")[:140], "ts": m["ts"]})
        per.append({
            "username": c["username"], "status": c["last_status"], "profile": last["profile"],
            "followers": last["followers"], "media_count": last["media_count"],
            "followers_change_30d": (last["followers"] - month[0]["followers"]) if len(month) >= 2 and
            month[0]["followers"] is not None and last["followers"] is not None else None,
            "posts_analyzed": len(media), "posts_per_week": (len(stamps) / span_w) if span_w else None,
            "avg_engagement_rate": sum(engs) / len(engs) if engs else None, "hidden_like_posts": hidden,
            "formats": dict(Counter(m["fmt"] for m in media)), "topics": dict(Counter(m["topic"] for m in media)),
            "last_checked": c["last_checked"],
        })
    total = sum(topic_n.values())
    topic_rows = [{"topic": t, "posts": topic_n.get(t, 0), "share": topic_n.get(t, 0) / total if total else 0,
                   "avg_engagement_rate": (sum(topic_eng[t]) / len(topic_eng[t])) if topic_eng.get(t) else None,
                   "measured_posts": len(topic_eng.get(t, []))} for t in TOPICS]
    fmt_total = sum(fmt_n.values())
    fmt_rows = [{"fmt": f, "posts": n, "share": n / fmt_total,
                 "avg_engagement_rate": (sum(fmt_eng[f]) / len(fmt_eng[f])) if fmt_eng.get(f) else None}
                for f, n in fmt_n.most_common()]
    gaps = sorted([r for r in topic_rows if r["share"] < 0.06],
                  key=lambda r: -(r["avg_engagement_rate"] or 0))
    return {"competitors": per, "topics": topic_rows, "formats": fmt_rows,
            "top_posts": sorted(top_posts, key=lambda p: -p["engagement_rate"])[:10],
            "gaps": [{"topic": g["topic"], "posts": g["posts"], "share": g["share"],
                      "avg_engagement_rate": g["avg_engagement_rate"], "evidence": "az veri" if g["measured_posts"] < 3 else "yeterli"}
                     for g in gaps], "total_posts": total, "window_days": window_days}
