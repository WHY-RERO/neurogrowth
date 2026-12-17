from __future__ import annotations

import os
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..agents.orchestrator import Orchestrator
from ..brain import connectome
from ..core.clock import SimClock
from ..core.runtime import Runtime
from ..media.share import get_host

STATIC = Path(__file__).parent / "static"
OPENCLAW_PORT = 18789
MEDIA_KINDS = {"reel": "REELS", "carousel": "CAROUSEL", "image": "IMAGE", "story": "STORIES"}


class Decision(BaseModel):
    approved: bool
    note: str = ""


class Connect(BaseModel):
    access_token: str


class ModeChange(BaseModel):
    mode: str
    dry_run: bool = True
    confirm_writes: bool = False


class MediaRequest(BaseModel):
    kind: str = "reel"
    topic: str = "security_tools"
    title: str = ""
    hook: str = ""
    beats: list[str] = []
    style: str | None = None
    language: str = "tr"
    use_ai_text: bool = True


class CompetitorAdd(BaseModel):
    username: str
    note: str = ""


class CompetitorCredentials(BaseModel):
    access_token: str
    ig_user_id: str


class LLMChange(BaseModel):
    enabled: bool
    api_key: str | None = None


class _Current:

    def __init__(self, get):
        object.__setattr__(self, "_get", get)

    def __getattr__(self, name):
        return getattr(self._get(), name)


TOKEN_LIFETIME_S = 60 * 86400


class Engine:

    def __init__(self, rt: Runtime, tick_interval_s: float = 60.0, sim_step_s: float = 3600.0):
        self.rt = rt
        self.sim_tick_interval_s = tick_interval_s
        self.orch = Orchestrator(rt)
        self.tick_interval_s = tick_interval_s
        self.sim_step_s = sim_step_s
        self.lock = threading.RLock()
        self.running = False
        self.ticks = 0
        self.last_error: str | None = None
        self._thread: threading.Thread | None = None
        from concurrent.futures import ThreadPoolExecutor
        self.media_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="media")

    def tick(self) -> dict[str, Any]:
        with self.lock:
            out = self.orch.tick()
            if isinstance(self.rt.clock, SimClock):
                self.rt.clock.advance(self.sim_step_s)
            self.ticks += 1
            return out

    def _loop(self) -> None:
        while self.running:
            try:
                self.tick()
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.rt.db.log("error", "engine", self.last_error)
            time.sleep(self.tick_interval_s)

    def warm_hosting(self) -> None:
        from ..media.share import HostingError, get_host
        s = self.rt.settings
        host = get_host(s, self.rt.db)
        if s.mode != "live" or s.dry_run or not host.enabled:
            return

        def run() -> None:
            try:
                host.ensure()
            except HostingError as exc:
                self.rt.db.log("warning", "engine", f"public hosting not ready: {exc}")
        threading.Thread(target=run, daemon=True, name="hosting-warmup").start()

    def start(self) -> None:
        self.warm_hosting()
        if not self.running:
            self.running = True
            self._thread = threading.Thread(target=self._loop, name="neurogrowth-engine", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.running = False

    def switch(self, settings) -> Runtime:
        settings.reset_simulation_data()
        new_rt = Runtime.build(settings)
        if settings.mode != "live":
            new_rt.db.kv_set("posts_per_day", self.rt.db.kv_get("posts_per_day", 1))
        from ..media.share import release_host
        release_host(self.rt.db)
        with self.lock:
            self.rt = new_rt
            self.orch = Orchestrator(new_rt)
            self.tick_interval_s = 60.0 if settings.mode == "live" else self.sim_tick_interval_s
            self.last_error = None
        settings.save_mode()
        self.warm_hosting()
        return new_rt


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="NEUROGROWTH AI", docs_url="/api/docs")
    rt = _Current(lambda: engine.rt)
    db = _Current(lambda: engine.rt.db)
    token = os.environ.get("NG_DASHBOARD_TOKEN")

    def auth(x_ng_token: str | None = Header(default=None)) -> None:
        if token and x_ng_token != token:
            raise HTTPException(401, "missing or invalid X-NG-Token")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/overview", dependencies=[Depends(auth)])
    def overview() -> dict[str, Any]:
        now = rt.clock.now()
        snaps = db.all("SELECT ts, followers FROM account_snapshots ORDER BY ts DESC LIMIT 400")
        latest = snaps[0]["followers"] if snaps else None
        day_ago = next((s["followers"] for s in snaps if s["ts"] <= now - 86400), None)
        rows = db.all("SELECT m.data_json FROM metrics m JOIN (SELECT post_id, MAX(horizon_h) h FROM metrics "
                      "GROUP BY post_id) x ON x.post_id=m.post_id AND x.h=m.horizon_h ORDER BY m.post_id DESC LIMIT 10")
        rates = []
        for r in rows:
            d = r["data"]
            if d.get("reach"):
                rates.append((d.get("likes", 0) + d.get("comments", 0) + d.get("saved", 0) + d.get("shares", 0)) / d["reach"])
        return {
            "mode": rt.settings.mode, "dry_run": rt.settings.dry_run, "clock": now,
            "followers": latest, "followers_24h_delta": (latest - day_ago) if latest is not None and day_ago is not None else None,
            "engagement_rate": sum(rates) / len(rates) if rates else None,
            "posts_24h": db.scalar("SELECT COUNT(*) FROM posts WHERE status='published' AND published_at>?", (now - 86400,)),
            "posts_total": db.scalar("SELECT COUNT(*) FROM posts WHERE status='published'"),
            "pending_approvals": db.scalar("SELECT COUNT(*) FROM approvals WHERE status='pending'"),
            "errors_24h": db.scalar("SELECT COUNT(*) FROM event_log WHERE level='error' AND ts>?", (time.time() - 86400,)),
            "engine": {"running": engine.running, "ticks": engine.ticks, "last_error": engine.last_error},
            "tasks": rt.queue.counts(),
            "llm": type(rt.llm).__name__,
            "llm_errors_24h": db.scalar("SELECT COUNT(*) FROM llm_calls WHERE ok=0 AND ts>?", (time.time() - 86400,)),
            "briefing": db.kv_get("daily_briefing"),
        }

    @app.get("/api/followers", dependencies=[Depends(auth)])
    def followers() -> list[dict[str, Any]]:
        return db.all("SELECT ts, followers FROM account_snapshots ORDER BY ts")

    @app.get("/api/posts", dependencies=[Depends(auth)])
    def posts(limit: int = 30) -> list[dict[str, Any]]:
        rows = db.all("SELECT p.id, p.status, p.media_type, p.topic, p.plan_json, p.caption, p.published_at, p.brain_value, "
                      "(SELECT reward FROM rewards r WHERE r.post_id=p.id ORDER BY horizon_h DESC LIMIT 1) reward, "
                      "(SELECT data_json FROM metrics m WHERE m.post_id=p.id ORDER BY horizon_h DESC LIMIT 1) metrics_json "
                      "FROM posts p ORDER BY p.id DESC LIMIT ?", (limit,))
        for r in rows:
            plan = r.pop("plan")
            r["imported"] = bool(plan.get("imported"))
            r["plan"] = {k: plan.get(k) for k in ("hook", "duration", "hour_bucket", "caption_length", "proposer")}
            r["generator"] = (plan.get("content") or {}).get("generator")
        return rows

    @app.get("/api/top_posts", dependencies=[Depends(auth)])
    def top_posts() -> list[dict[str, Any]]:
        return db.all("SELECT p.id, p.topic, p.media_type, MAX(r.horizon_h) horizon_h, r.reward FROM rewards r "
                      "JOIN posts p ON p.id=r.post_id GROUP BY p.id ORDER BY r.reward DESC LIMIT 5")

    @app.get("/api/agents", dependencies=[Depends(auth)])
    def agents() -> list[dict[str, Any]]:
        rows = engine.orch.agent_report()
        now = rt.clock.now()
        for r in rows:
            r["heartbeat_age_s"] = now - r["last_heartbeat"]
        return rows

    @app.get("/api/brain", dependencies=[Depends(auth)])
    def brain() -> dict[str, Any]:
        return {"status": rt.brain.status(), "snapshots": rt.brain.list_snapshots()[-5:],
                "strategies": db.all("SELECT * FROM strategies ORDER BY value DESC LIMIT 30"),
                "experiments": db.all("SELECT * FROM experiments ORDER BY id DESC LIMIT 10")}

    @app.get("/api/rewards", dependencies=[Depends(auth)])
    def rewards(limit: int = 60) -> list[dict[str, Any]]:
        return list(reversed(db.all("SELECT id, ts, post_id, horizon_h, reward, predicted, rpe, flags_json, components_json "
                                    "FROM rewards ORDER BY id DESC LIMIT ?", (limit,))))

    @app.get("/api/memory", dependencies=[Depends(auth)])
    def memory(q: str | None = None) -> dict[str, Any]:
        recent = db.all("SELECT id, ts, kind, text, salience, long_term FROM episodes ORDER BY id DESC LIMIT 25")
        hits = rt.memory.search(q, k=10) if q else []
        for h in hits:
            h.pop("meta", None)
        return {"recent": recent, "search": hits,
                "counts": db.all("SELECT kind, long_term, COUNT(*) n FROM episodes GROUP BY kind, long_term")}

    @app.get("/api/decisions", dependencies=[Depends(auth)])
    def decisions(limit: int = 40) -> list[dict[str, Any]]:
        return db.all("SELECT id, ts, agent, decision, rationale FROM decisions ORDER BY id DESC LIMIT ?", (limit,))

    @app.get("/api/logs", dependencies=[Depends(auth)])
    def logs(level: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if level:
            return db.all("SELECT * FROM event_log WHERE level=? ORDER BY id DESC LIMIT ?", (level, limit))
        return db.all("SELECT * FROM event_log WHERE level IN ('warning','error') ORDER BY id DESC LIMIT ?", (limit,))

    @app.get("/api/approvals", dependencies=[Depends(auth)])
    def approvals() -> list[dict[str, Any]]:
        return db.all("SELECT * FROM approvals ORDER BY (status='pending') DESC, id DESC LIMIT 30")

    @app.post("/api/approvals/{approval_id}", dependencies=[Depends(auth)])
    def decide(approval_id: int, body: Decision) -> dict[str, Any]:
        with engine.lock:
            try:
                return engine.orch.approve(approval_id, body.approved, body.note)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.get("/api/brain/circuit", dependencies=[Depends(auth)])
    def circuit() -> dict[str, Any]:
        mb = rt.brain.mb
        c = mb.circuit
        comps = []
        for j, name in enumerate(c.mbon_names):
            mask = c.kc_to_mbon[j]
            comps.append({"name": name, "valence": int(c.valence[j]), "timescale": str(c.timescale[j]),
                          "n_kc": int(mask.sum()), "mean_w": float(mb.w[j][mask].mean()) if mask.any() else 1.0})
        last = db.one("SELECT id, plan_json FROM posts ORDER BY id DESC LIMIT 1")
        recent = db.all("SELECT post_id, horizon_h, reward, predicted, rpe, ts FROM rewards ORDER BY id DESC LIMIT 12")
        last_pn: list[int] = []
        if last:
            try:
                last_pn = np.flatnonzero(rt.brain.space.encode(last["plan"]) > 0.5).tolist()
            except (KeyError, ValueError):
                pass
        return {"source": c.source, "n_pn": c.n_pn, "n_kc": c.n_kc, "compartments": comps,
                "pn_labels": rt.brain.space.labels(),
                "last_post": last["id"] if last else None, "last_pn": last_pn,
                "last_kc": (last["plan"].get("brain") or {}).get("kc", []) if last else [],
                "kc_usage_hist": np.histogram(mb.kc_usage, bins=[0, 1, 2, 4, 8, 16, 1e9])[0].tolist(),
                "recent_rpe": recent}

    @app.get("/api/posts/{post_id}", dependencies=[Depends(auth)])
    def post_detail(post_id: int) -> dict[str, Any]:
        p = db.one("SELECT * FROM posts WHERE id=?", (post_id,))
        if p is None:
            raise HTTPException(404, "post not found")
        plan = p["plan"]
        brain_info = plan.pop("brain", {})
        p["plan"] = plan
        p["brain"] = {k: brain_info.get(k) for k in ("v_fast", "v_slow", "value", "novelty", "score")}
        p["brain"]["n_active_kc"] = len(brain_info.get("kc", []))
        p["metrics"] = db.all("SELECT horizon_h, collected_at, data_json FROM metrics WHERE post_id=? ORDER BY horizon_h", (post_id,))
        p["rewards"] = db.all("SELECT horizon_h, reward, predicted, rpe, flags_json, components_json FROM rewards "
                              "WHERE post_id=? ORDER BY horizon_h", (post_id,))
        p["comments"] = db.all("SELECT username, text, category, reply_text, ts FROM comments WHERE post_id=? ORDER BY id", (post_id,))
        p["assets"] = db.all("SELECT id, kind, width, height, duration_s, model FROM media_assets WHERE post_id=? ORDER BY id",
                             (post_id,))
        return p

    @app.get("/api/comments", dependencies=[Depends(auth)])
    def comments(limit: int = 40) -> dict[str, Any]:
        return {"recent": db.all("SELECT c.*, p.topic FROM comments c LEFT JOIN posts p ON p.id=c.post_id "
                                 "ORDER BY c.id DESC LIMIT ?", (limit,)),
                "counts": db.all("SELECT category, COUNT(*) n, SUM(reply_text IS NOT NULL) replied FROM comments GROUP BY category")}

    @app.get("/api/tasks", dependencies=[Depends(auth)])
    def tasks() -> dict[str, Any]:
        return {"counts": rt.queue.counts(),
                "upcoming": db.all("SELECT id, agent, kind, run_at, attempts FROM tasks WHERE status='pending' ORDER BY run_at LIMIT 15"),
                "failed": db.all("SELECT id, agent, kind, attempts, last_error, finished_at FROM tasks WHERE status='dead' "
                                 "ORDER BY id DESC LIMIT 15")}

    @app.get("/api/system", dependencies=[Depends(auth)])
    def system() -> dict[str, Any]:
        s = rt.settings
        backups = sorted(s.backup_dir.glob("db_*.sqlite"))
        home = Path.home() / ".openclaw"
        with socket.socket() as sock:
            sock.settimeout(0.3)
            gateway_up = sock.connect_ex(("127.0.0.1", OPENCLAW_PORT)) == 0
        return {
            "mode": s.mode, "dry_run": s.dry_run, "llm": type(rt.llm).__name__, "llm_model": s.llm_model,
            "max_posts_per_day": s.max_posts_per_day, "max_replies_per_hour": s.max_replies_per_hour,
            "autopublish": rt.approvals.autopublish, "token_protected": bool(token),
            "db_mb": s.db_path.stat().st_size / 1e6 if s.db_path.exists() else 0,
            "last_backup": {"name": backups[-1].name, "ts": backups[-1].stat().st_mtime} if backups else None,
            "n_backups": len(backups), "brain_snapshots": rt.brain.list_snapshots()[-5:],
            "connectome": {"available": connectome.available(s.connectome_dir), "dir": str(s.connectome_dir),
                           "brain_source": rt.brain.mb.circuit.source},
            "vault_keys": sorted(rt.vault.describe()) if rt.vault else [],
            "openclaw": {"installed": shutil.which("openclaw") is not None or (home / "openclaw.json").exists(),
                         "config": (home / "openclaw.json").exists(),
                         "skill_installed": (home / "workspace" / "skills" / "neurogrowth" / "SKILL.md").exists(),
                         "gateway_up": gateway_up, "port": OPENCLAW_PORT},
            "engine": {"running": engine.running, "ticks": engine.ticks, "last_error": engine.last_error,
                       "tick_interval_s": engine.tick_interval_s},
        }

    def _studio():
        agent = engine.orch.agents.get("media")
        return agent.studio

    @app.get("/api/media/status", dependencies=[Depends(auth)])
    def media_status() -> dict[str, Any]:
        from ..media.system import gpu_stats, ram_stats, tool_status
        st = rt.settings
        studio = _studio()
        return {"tools": tool_status(st), "gpu": gpu_stats(), "ram": ram_stats(),
                "comfy_running": studio.comfy.alive(), "comfy_url": st.comfy_url,
                "auto_media": st.media_on, "media_setting": st.media_enabled, "gpu_min_free_mb": st.gpu_min_free_mb,
                "jobs": {r["status"]: r["n"] for r in db.all("SELECT status, COUNT(*) n FROM media_jobs GROUP BY status")},
                "hosting": get_host(st, db._get()).status()}

    @app.post("/api/hosting/test", dependencies=[Depends(auth)])
    def hosting_test() -> dict[str, Any]:
        import httpx

        from ..media import compose
        from ..media.share import HostingError
        host = get_host(rt.settings, db._get())
        probe = Path(rt.settings.media_dir) / "hosting_test.png"
        probe.parent.mkdir(parents=True, exist_ok=True)
        compose.cover(compose.procedural_background(540, 960, 3), "Bağlantı testi", "", "9:16").save(probe)
        try:
            url = host.share([probe], post_id=None, ttl_s=300)[0]
            r = httpx.get(url, timeout=30)
            ok = r.status_code == 200 and r.content == probe.read_bytes()
        except (HostingError, httpx.HTTPError) as exc:
            raise HTTPException(409, f"{type(exc).__name__}: {exc}") from exc
        finally:
            db.execute("UPDATE media_shares SET revoked=1 WHERE path=?", (str(probe.resolve()),))
        return {"ok": ok, "tunnel": url.split("/m/")[0], "status": r.status_code}

    @app.get("/api/media/jobs", dependencies=[Depends(auth)])
    def media_jobs() -> list[dict[str, Any]]:
        return db.all("SELECT * FROM media_jobs ORDER BY id DESC LIMIT 20")

    @app.get("/api/media/assets", dependencies=[Depends(auth)])
    def media_assets(limit: int = 40) -> list[dict[str, Any]]:
        rows = db.all("SELECT id, created_at, post_id, job_id, kind, width, height, duration_s, model, prompt, meta_json "
                      "FROM media_assets ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["url"] = f"/media/file/{r['id']}"
        return rows

    @app.get("/media/file/{asset_id}")
    def media_file(asset_id: int, t: str | None = None) -> FileResponse:
        if token and t != token:
            raise HTTPException(401, "token required")
        row = db.one("SELECT path FROM media_assets WHERE id=?", (asset_id,))
        if row is None:
            raise HTTPException(404, "asset not found")
        path = Path(row["path"]).resolve()
        root = Path(rt.settings.secrets_dir).resolve()
        if root not in path.parents or not path.exists():
            raise HTTPException(404, "file not available")
        return FileResponse(path)

    def _run_media_job(job_id: int, req: MediaRequest) -> None:
        db.update("media_jobs", "id=?", (job_id,), status="running")
        try:
            plan = {"topic": req.topic, "language": req.language, "media_type": MEDIA_KINDS[req.kind],
                    "hook": "step_by_step", "caption_length": "medium", "duration": "medium",
                    "visual_style": req.style}
            content = {"title": req.title, "hook_line": req.hook, "script_beats": [b for b in req.beats if b.strip()],
                       "technical_claims": []}
            text_source, text_error = "user", None
            if req.use_ai_text and not content["script_beats"]:
                agent = engine.orch.agents["content"]
                try:
                    content, text_source = agent._llm(plan, agent._sources(req.topic), []), "gemini"
                except Exception as exc:
                    content, text_source = agent._template(plan, agent._sources(req.topic)), "template"
                    text_error = f"{type(exc).__name__}: {exc}"[:300]
            plan["content"] = content
            engine.orch.agents["media"].refresh_handle()
            result = _studio().produce({"id": None, "media_type": MEDIA_KINDS[req.kind], "plan": plan}, job_id=job_id)
            result.update(text_source=text_source, text_error=text_error)
            db.update("media_jobs", "id=?", (job_id,), status="done", result_json=result, finished_at=time.time())
        except Exception as exc:
            db.update("media_jobs", "id=?", (job_id,), status="failed", error=f"{type(exc).__name__}: {exc}"[:1000],
                      finished_at=time.time())

    @app.post("/api/media/generate", dependencies=[Depends(auth)])
    def media_generate(req: MediaRequest) -> dict[str, Any]:
        if req.kind not in MEDIA_KINDS:
            raise HTTPException(400, f"kind must be one of {sorted(MEDIA_KINDS)}")
        job_id = db.insert("media_jobs", created_at=time.time(), status="queued", kind=req.kind,
                           params_json=req.model_dump())
        engine.media_pool.submit(_run_media_job, job_id, req)
        return {"job_id": job_id, "status": "queued"}

    @app.post("/api/media/comfy/{action}", dependencies=[Depends(auth)])
    def comfy_ctl(action: str) -> dict[str, Any]:
        studio = _studio()
        if action == "start":
            from ..media.comfy import ComfyError
            try:
                studio.comfy.ensure_running()
            except ComfyError as exc:
                raise HTTPException(409, str(exc)) from exc
        elif action == "stop":
            studio.comfy.stop()
        else:
            raise HTTPException(404, "unknown action")
        return {"running": studio.comfy.alive()}

    @app.get("/api/competitors", dependencies=[Depends(auth)])
    def competitors() -> dict[str, Any]:
        from ..competitors.analysis import analyze
        v = engine.rt.vault
        return {"access": bool(v and v.get("facebook_access_token") and v.get("facebook_ig_user_id")),
                "analysis": analyze(db), "insights": db.kv_get("competitor_insights"),
                "calendar": db.kv_get("content_calendar")}

    @app.post("/api/competitors", dependencies=[Depends(auth)])
    def competitor_add(body: CompetitorAdd) -> dict[str, Any]:
        from ..competitors.client import USERNAME_RE
        name = body.username.strip().lstrip("@").lower()
        if not USERNAME_RE.match(name):
            raise HTTPException(400, "Geçersiz Instagram kullanıcı adı.")
        db.execute("INSERT OR IGNORE INTO competitors (username, added_at, note, last_status) VALUES (?,?,?,?)",
                   (name, time.time(), body.note[:200], "pending"))
        rt.queue.enqueue("research", "scan_competitors", {}, dedupe=True)
        return {"username": name}

    @app.delete("/api/competitors/{username}", dependencies=[Depends(auth)])
    def competitor_delete(username: str) -> dict[str, Any]:
        for table in ("competitor_media", "competitor_snapshots", "competitors"):
            db.execute(f"DELETE FROM {table} WHERE username=?", (username.lower(),))
        return {"deleted": username.lower()}

    @app.post("/api/competitors/refresh", dependencies=[Depends(auth)])
    def competitor_refresh() -> dict[str, Any]:
        rt.queue.enqueue("research", "scan_competitors", {}, dedupe=True)
        return {"queued": True}

    @app.post("/api/competitors/credentials", dependencies=[Depends(auth)])
    def competitor_credentials(body: CompetitorCredentials) -> dict[str, Any]:
        token_value, uid = body.access_token.strip(), body.ig_user_id.strip()
        if len(token_value) < 20 or not uid.isdigit():
            raise HTTPException(400, "Token ya da Instagram hesap kimliği (yalnızca rakam) geçersiz görünüyor.")
        import httpx
        r = httpx.get(f"{rt.settings.graph_fb_host}/{rt.settings.graph_api_version}/{uid}",
                      params={"fields": "username", "access_token": token_value}, timeout=20)
        data = r.json() if r.content else {}
        if r.status_code >= 400 or "error" in data:
            raise HTTPException(400, "Facebook Graph API bu bilgileri kabul etmedi: "
                                     f"{data.get('error', {}).get('message', r.status_code)}")
        engine.rt.vault.set("facebook_access_token", token_value)
        engine.rt.vault.set("facebook_ig_user_id", uid)
        return {"ok": True, "username": data.get("username")}

    @app.post("/api/calendar/build", dependencies=[Depends(auth)])
    def calendar_build() -> dict[str, Any]:
        rt.queue.enqueue("growth", "weekly_calendar", {}, dedupe=True)
        return {"queued": True}

    @app.get("/api/account", dependencies=[Depends(auth)])
    def account() -> dict[str, Any]:
        vault = engine.rt.vault
        snap = db.one("SELECT ts, data_json FROM account_snapshots ORDER BY ts DESC LIMIT 1")
        prof = snap["data"] if snap else {}
        exp = vault.get("instagram_token_expires_at") if vault else None
        return {
            "mode": rt.settings.mode, "dry_run": rt.settings.dry_run,
            "connected": bool(vault and vault.get("instagram_access_token")),
            "saved_username": vault.get("instagram_username") if vault else None,
            "token_expires_at": float(exp) if exp else None,
            "profile": {k: prof.get(k) for k in ("username", "name", "followers_count", "follows_count",
                                                 "media_count", "profile_picture_url", "biography")},
            "profile_ts": snap["ts"] if snap else None,
            "llm": {"enabled": getattr(rt.llm, "provider", "none") != "none", "provider": "gemini",
                    "has_key": bool(vault and vault.get("gemini_api_key")), "model": rt.settings.llm_model},
        }

    @app.post("/api/connect", dependencies=[Depends(auth)])
    def connect(body: Connect) -> dict[str, Any]:
        from ..instagram.base import PlatformError
        from ..instagram.graph_client import GraphClient
        token_value = body.access_token.strip()
        if len(token_value) < 20 or " " in token_value:
            raise HTTPException(400, "Bu bir erişim token'ına benzemiyor. Meta panelindeki token çıktısını eksiksiz yapıştır.")
        client = GraphClient(token_value, "me", rt.settings.graph_api_version, rt.settings.graph_host,
                             dry_run=True, max_retries=1)
        try:
            prof = client.profile()
        except PlatformError as exc:
            hint = ("Token geçersiz ya da süresi dolmuş; Meta panelinden yeni token üret." if exc.code == 190
                    else "Instagram isteği reddetti; hesabın Profesyonel olduğundan ve izinlerin verildiğinden emin ol.")
            raise HTTPException(400, f"{hint} (Instagram: {exc})") from exc
        user_id = str(prof.get("user_id") or prof.get("id") or "")
        if not user_id:
            raise HTTPException(400, "Instagram hesap kimliği alınamadı. Token Instagram Login ile mi üretildi?")
        vault = engine.rt.vault
        vault.set("instagram_access_token", token_value)
        vault.set("instagram_user_id", user_id)
        vault.set("instagram_username", str(prof.get("username", "")))
        vault.set("instagram_token_expires_at", str(time.time() + TOKEN_LIFETIME_S))
        db.log("info", "account", f"Instagram hesabı bağlandı: @{prof.get('username')}")
        return {"username": prof.get("username"), "followers_count": prof.get("followers_count"),
                "media_count": prof.get("media_count"), "profile_picture_url": prof.get("profile_picture_url")}

    @app.post("/api/disconnect", dependencies=[Depends(auth)])
    def disconnect() -> dict[str, Any]:
        if rt.settings.mode == "live":
            engine.switch(rt.settings.for_mode("simulation"))
        for k in ("instagram_access_token", "instagram_user_id", "instagram_username", "instagram_token_expires_at"):
            engine.rt.vault.delete(k)
        return {"connected": False, "mode": engine.rt.settings.mode}

    @app.post("/api/mode", dependencies=[Depends(auth)])
    def set_mode(body: ModeChange) -> dict[str, Any]:
        if body.mode not in ("live", "simulation"):
            raise HTTPException(400, "mode must be 'live' or 'simulation'")
        if body.mode == "live" and not engine.rt.vault.get("instagram_access_token"):
            raise HTTPException(409, "Önce Instagram hesabını bağla.")
        if body.mode == "live" and not body.dry_run and not body.confirm_writes:
            raise HTTPException(409, "Instagram'a yazmayı açmak için açık onay gerekiyor.")
        was_running = engine.running
        engine.stop()
        try:
            engine.switch(rt.settings.for_mode(body.mode, dry_run=body.dry_run))
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.mode == "live":
            engine.rt.queue.enqueue("analytics", "snapshot_account", {})
            engine.rt.queue.enqueue("analytics", "import_history", {})
        if was_running or body.mode == "live":
            engine.start()
        return {"mode": engine.rt.settings.mode, "dry_run": engine.rt.settings.dry_run}

    @app.post("/api/llm", dependencies=[Depends(auth)])
    def set_llm(body: LLMChange) -> dict[str, Any]:
        from ..llm.provider import make_llm
        vault = engine.rt.vault
        if body.api_key:
            key = body.api_key.strip()
            if len(key) < 20 or " " in key:
                raise HTTPException(400, "Bu bir Gemini API anahtarına benzemiyor. Google AI Studio'daki anahtarı eksiksiz yapıştır.")
            vault.set("gemini_api_key", key)
        with engine.lock:
            engine.rt.settings.llm_enabled = body.enabled
            engine.rt.llm = make_llm(engine.rt.settings, vault.get("gemini_api_key"), engine.rt.db)
        engine.rt.settings.save_mode()
        return {"enabled": getattr(engine.rt.llm, "provider", "none") != "none",
                "reason": getattr(engine.rt.llm, "reason", None)}

    @app.get("/api/llm/status", dependencies=[Depends(auth)])
    def llm_status() -> dict[str, Any]:
        from ..llm.pricing import PRICES_CHECKED, price_for
        llm, st = rt.llm, rt.settings
        day0 = time.time() - (time.time() % 86400)
        agg = ("SELECT COUNT(*) calls, COALESCE(SUM(ok),0) ok, COALESCE(SUM(prompt_tokens),0) prompt_tokens, "
               "COALESCE(SUM(output_tokens),0) output_tokens, COALESCE(SUM(thoughts_tokens),0) thoughts_tokens, "
               "SUM(cost_usd) cost_usd, COALESCE(SUM(actual_cost_usd),0) actual_cost_usd FROM llm_calls")
        last = db.one("SELECT ts, ok, error, model, agent, purpose, latency_s FROM llm_calls ORDER BY id DESC LIMIT 1")
        last_ok = db.one("SELECT ts FROM llm_calls WHERE ok=1 ORDER BY id DESC LIMIT 1")
        if getattr(llm, "provider", "none") == "none":
            connection = "kapalı"
        elif last is None:
            connection = "denenmedi"
        else:
            connection = "bağlı" if last["ok"] else "hata"
        latest = ("SELECT p.id, p.plan_json, (SELECT reward FROM rewards r WHERE r.post_id=p.id ORDER BY horizon_h DESC LIMIT 1) reward "
                  "FROM posts p WHERE p.plan_json NOT LIKE '%\"imported\": true%'")
        by_gen: dict[str, list[float]] = {}
        by_prop: dict[str, list[float]] = {}
        for r in db.all(latest):
            if r["reward"] is None:
                continue
            gen = ((r["plan"].get("content") or {}).get("generator")) or "unknown"
            by_gen.setdefault(gen, []).append(r["reward"])
            by_prop.setdefault("gemini" if r["plan"].get("proposer") == "gemini" else "other", []).append(r["reward"])
        summarize = lambda d: {k: {"n": len(v), "mean_reward": sum(v) / len(v)} for k, v in d.items()}
        prices = price_for(st.llm_model)
        return {
            "provider": "gemini", "active": getattr(llm, "provider", "none") != "none",
            "reason": getattr(llm, "reason", None), "key_present": bool(engine.rt.vault and engine.rt.vault.get("gemini_api_key")),
            "allow_paid": st.llm_allow_paid, "free_models": st.llm_free_models,
            "quota_locks": {m: u for m, u in (db.kv_get("llm_quota_locks", {}) or {}).items() if u > time.time()},
            "quota_notice": db.kv_get("llm_quota_notice"),
            "model": st.llm_model, "fast_model": st.llm_fast_model, "timeout_s": st.llm_timeout_s,
            "max_retries": st.llm_max_retries, "daily_budget_usd": st.llm_daily_budget_usd,
            "connection": connection, "last_call": last, "last_ok_ts": last_ok["ts"] if last_ok else None,
            "today": db.one(agg + " WHERE ts>=?", (day0,)), "total": db.one(agg),
            "per_agent": db.all("SELECT agent, COUNT(*) calls, COALESCE(SUM(ok),0) ok, "
                                "COALESCE(SUM(prompt_tokens+output_tokens+thoughts_tokens),0) tokens, SUM(cost_usd) cost_usd "
                                "FROM llm_calls GROUP BY agent ORDER BY calls DESC"),
            "recent_errors": db.all("SELECT ts, agent, purpose, error FROM llm_calls WHERE ok=0 ORDER BY id DESC LIMIT 5"),
            "pricing": {"model": st.llm_model, "input_per_1m": prices[0] if prices else None,
                        "output_per_1m": prices[1] if prices else None, "checked": PRICES_CHECKED},
            "impact": {"by_generator": summarize(by_gen), "by_proposer": summarize(by_prop)},
            "briefing": db.kv_get("daily_briefing"),
            "strategy_note": db.kv_get("last_strategy_note"),
            "trend_analysis": db.kv_get("trend_analysis"),
        }

    @app.post("/api/llm/test", dependencies=[Depends(auth)])
    def llm_test(agents: bool = False) -> dict[str, Any]:
        from ..llm.provider import LLMUnavailable
        if agents:
            from ..llm.selftest import run_agent_selftest
            return run_agent_selftest(rt.settings)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}, "message": {"type": "string"}},
                  "required": ["ok", "message"], "additionalProperties": False}
        t0 = time.perf_counter()
        try:
            out = rt.llm.json("Kısa yanıt ver.", "Bağlantı testi: ok=true ve message='tamam' döndür.", schema,
                              max_tokens=200, agent="manager", purpose="connection_test")
        except LLMUnavailable as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": bool(out.get("ok")), "message": out.get("message"), "latency_s": time.perf_counter() - t0,
                "model": rt.settings.llm_model}

    @app.post("/api/engine/{action}", dependencies=[Depends(auth)])
    def engine_ctl(action: str) -> dict[str, Any]:
        if action == "start":
            engine.start()
        elif action == "stop":
            engine.stop()
        elif action == "tick":
            return engine.tick()
        elif action == "sleep":
            with engine.lock:
                return engine.orch.sleep()
        else:
            raise HTTPException(404, "unknown action")
        return {"running": engine.running}

    return app
