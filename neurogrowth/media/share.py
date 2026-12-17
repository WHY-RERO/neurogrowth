from __future__ import annotations

import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from ..storage.db import Database

TUNNEL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


class HostingError(RuntimeError):
    pass


def find_cloudflared(tools_dir: Path) -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    local = Path(tools_dir) / "bin" / "cloudflared.exe"
    return str(local) if local.exists() else None


def create_share_app(db: Database, media_root: Path):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, PlainTextResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    root = Path(media_root).resolve()

    @app.get("/healthz")
    def healthz() -> PlainTextResponse:
        return PlainTextResponse("ok")

    @app.api_route("/m/{token}/{name}", methods=["GET", "HEAD"])
    def serve(token: str, name: str) -> FileResponse:
        row = db.one("SELECT path, expires_at, revoked FROM media_shares WHERE token=?", (token,))
        if row is None or row["revoked"] or row["expires_at"] < time.time():
            raise HTTPException(404)
        path = Path(row["path"]).resolve()
        if path.name != name or root not in path.parents or not path.is_file():
            raise HTTPException(404)
        db.execute("UPDATE media_shares SET fetches=fetches+1, last_fetch_at=? WHERE token=?", (time.time(), token))
        return FileResponse(path)

    return app


class QuickTunnel:

    def __init__(self, exe: str, port: int, log_path: Path):
        self.exe, self.port, self.log_path = exe, port, Path(log_path)
        self.url: str | None = None
        self._proc: subprocess.Popen | None = None

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self.url is not None

    def start(self, wait_s: float = 60) -> str:
        if self.alive():
            return self.url
        self.url = None
        self._proc = subprocess.Popen([self.exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                      encoding="utf-8", errors="replace",
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        found = threading.Event()

        def pump() -> None:
            with open(self.log_path, "a", encoding="utf-8") as log:
                for line in self._proc.stderr:
                    log.write(line)
                    log.flush()
                    m = TUNNEL_RE.search(line)
                    if m and not found.is_set():
                        self.url = m.group(0)
                        found.set()

        threading.Thread(target=pump, daemon=True, name="cloudflared-log").start()
        if not found.wait(wait_s):
            self.stop()
            raise HostingError(f"cloudflared gave no tunnel URL in {wait_s:.0f}s; see {self.log_path}")
        return self.url

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self.url = None


class PublicHost:
    def __init__(self, settings: Any, db: Database):
        self.settings, self.db = settings, db
        self.port = settings.share_port
        self.media_root = Path(settings.media_dir)
        self._server = None
        self._lock = threading.Lock()
        exe = find_cloudflared(settings.tools_dir)
        self.tunnel = QuickTunnel(exe, self.port, Path(settings.tools_dir) / "cloudflared.log") if exe else None

    @property
    def enabled(self) -> bool:
        return self.settings.public_hosting == "cloudflare" and self.tunnel is not None

    def _port_open(self) -> bool:
        with socket.socket() as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def _start_server(self) -> None:
        if self._server is not None and self._port_open():
            return
        for _ in range(50):
            if not self._port_open():
                break
            time.sleep(0.1)
        else:
            raise HostingError(f"port {self.port} is used by another program")
        import uvicorn
        self.media_root.mkdir(parents=True, exist_ok=True)
        cfg = uvicorn.Config(create_share_app(self.db, self.media_root), host="127.0.0.1", port=self.port,
                             log_level="warning", access_log=False)
        self._server = uvicorn.Server(cfg)
        threading.Thread(target=self._server.run, daemon=True, name="share-server").start()
        for _ in range(50):
            if self._port_open():
                return
            time.sleep(0.1)
        raise HostingError(f"share server did not start on port {self.port}")

    def ensure(self, verify: bool = True) -> str:
        if not self.enabled:
            raise HostingError("public hosting is off or cloudflared is not installed")
        with self._lock:
            self._start_server()
            url = self.tunnel.start()
            if verify:
                last = None
                for _ in range(30):
                    try:
                        r = httpx.get(f"{url}/healthz", timeout=10)
                        if r.status_code == 200 and r.text == "ok":
                            return url
                        last = f"HTTP {r.status_code}"
                    except httpx.HTTPError as exc:
                        last = type(exc).__name__
                    time.sleep(2)
                raise HostingError(f"tunnel {url} not reachable ({last})")
            return url

    def share(self, paths: list[str | Path], post_id: int | None = None, ttl_s: float | None = None) -> list[str]:
        base = self.ensure()
        now, urls = time.time(), []
        for p in paths:
            path = Path(p).resolve()
            if self.media_root.resolve() not in path.parents or not path.is_file():
                raise HostingError(f"refusing to share a file outside the media folder: {path.name}")
            token = secrets.token_urlsafe(32)
            self.db.insert("media_shares", token=token, path=str(path), post_id=post_id, created_at=now,
                           expires_at=now + (ttl_s or self.settings.share_ttl_s))
            urls.append(f"{base}/m/{token}/{path.name}")
        return urls

    def revoke(self, post_id: int) -> int:
        return self.db.execute("UPDATE media_shares SET revoked=1 WHERE post_id=? AND revoked=0", (post_id,))

    def status(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "cloudflared": bool(self.tunnel), "setting": self.settings.public_hosting,
                "tunnel_url": self.tunnel.url if self.tunnel and self.tunnel.alive() else None,
                "server_up": self._port_open(),
                "active_shares": self.db.scalar("SELECT COUNT(*) FROM media_shares WHERE revoked=0 AND expires_at>?",
                                                (time.time(),))}

    def stop(self) -> None:
        if self.tunnel:
            self.tunnel.stop()
        if self._server is not None:
            self._server.should_exit = True


_hosts: dict[int, PublicHost] = {}


def release_host(db: Database) -> None:
    h = _hosts.pop(id(db), None)
    if h is not None:
        h.stop()


def get_host(settings: Any, db: Database) -> PublicHost:
    h = _hosts.get(id(db))
    if h is None:
        h = _hosts[id(db)] = PublicHost(settings, db)
    return h
