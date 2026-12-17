from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    status TEXT NOT NULL,                -- draft|scheduled|published|failed|rejected
    media_type TEXT NOT NULL,            -- IMAGE|REELS|CAROUSEL|STORIES
    topic TEXT NOT NULL,
    plan_json TEXT NOT NULL,             -- full content plan incl. features chosen by the brain
    caption TEXT,
    script TEXT,
    media_url TEXT,
    ig_media_id TEXT,
    scheduled_at REAL,
    published_at REAL,
    experiment_id INTEGER,
    variant TEXT,
    brain_value REAL,                    -- predicted value at decision time
    error TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL REFERENCES posts(id),
    horizon_h INTEGER NOT NULL,          -- hours after publish (e.g. 24, 168)
    collected_at REAL NOT NULL,
    data_json TEXT NOT NULL,
    UNIQUE(post_id, horizon_h)
);
CREATE TABLE IF NOT EXISTS account_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    followers INTEGER NOT NULL,
    follows INTEGER,
    media_count INTEGER,
    data_json TEXT
);
CREATE TABLE IF NOT EXISTS rewards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    post_id INTEGER NOT NULL REFERENCES posts(id),
    horizon_h INTEGER NOT NULL,
    reward REAL NOT NULL,
    predicted REAL NOT NULL,
    rpe REAL NOT NULL,
    components_json TEXT NOT NULL,
    flags_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,                  -- post_outcome|comment|trend|decision|insight
    text TEXT NOT NULL,
    embedding BLOB,
    salience REAL NOT NULL DEFAULT 0,
    consolidated INTEGER NOT NULL DEFAULT 0,
    long_term INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS strategies (
    key TEXT PRIMARY KEY,                -- e.g. "topic=kali_linux|format=REELS"
    description TEXT NOT NULL,
    value REAL NOT NULL,
    n INTEGER NOT NULL,
    status TEXT NOT NULL,                -- promising|proven|failing|retired
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    agent TEXT NOT NULL,
    decision TEXT NOT NULL,
    rationale TEXT,
    data_json TEXT
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    run_at REAL NOT NULL,
    agent TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,                -- pending|running|done|failed|dead
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    last_error TEXT,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS ix_tasks_due ON tasks(status, run_at);
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    agent TEXT NOT NULL,
    action TEXT NOT NULL,
    risk TEXT NOT NULL,                  -- low|medium|high|critical
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,                -- pending|approved|rejected|executed
    decided_at REAL,
    note TEXT
);
CREATE TABLE IF NOT EXISTS agent_status (
    agent TEXT PRIMARY KEY,
    status TEXT NOT NULL,                -- idle|running|error|stale
    last_heartbeat REAL NOT NULL,
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    total_runtime_s REAL NOT NULL DEFAULT 0,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ig_comment_id TEXT UNIQUE,
    post_id INTEGER,
    username TEXT,
    text TEXT NOT NULL,
    category TEXT,
    priority INTEGER DEFAULT 0,
    reply_text TEXT,
    replied_at REAL,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    factor TEXT NOT NULL,
    variants_json TEXT NOT NULL,
    status TEXT NOT NULL,                -- running|concluded
    result_json TEXT
);
CREATE TABLE IF NOT EXISTS event_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    level TEXT NOT NULL,
    source TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS media_assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    post_id INTEGER,
    job_id INTEGER,
    kind TEXT NOT NULL,                  -- image|slide|cover|video|audio|subtitle
    path TEXT NOT NULL,
    width INTEGER, height INTEGER, duration_s REAL,
    model TEXT,                          -- sd_xl_base_1.0.safetensors | procedural | piper:... | whisper:...
    prompt TEXT,
    params_json TEXT,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS media_shares (
    token TEXT PRIMARY KEY,              -- random, unguessable part of the public URL
    path TEXT NOT NULL,
    post_id INTEGER,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    fetches INTEGER NOT NULL DEFAULT 0,
    last_fetch_at REAL
);
CREATE TABLE IF NOT EXISTS media_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    status TEXT NOT NULL,                -- queued|running|done|failed
    kind TEXT NOT NULL,
    post_id INTEGER,
    params_json TEXT,
    result_json TEXT,
    error TEXT,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS competitors (
    username TEXT PRIMARY KEY,
    added_at REAL NOT NULL,
    note TEXT,
    last_status TEXT,                    -- ok|not_found|no_access|error
    last_error TEXT,
    last_checked REAL
);
CREATE TABLE IF NOT EXISTS competitor_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    ts REAL NOT NULL,
    followers INTEGER,
    follows INTEGER,
    media_count INTEGER,
    profile_json TEXT
);
CREATE TABLE IF NOT EXISTS competitor_media (
    media_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    ts REAL,
    media_type TEXT,
    product_type TEXT,
    caption TEXT,
    like_count INTEGER,                  -- NULL when the owner hides likes / API omits it
    comments_count INTEGER,
    permalink TEXT,
    topic TEXT,
    fmt TEXT,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    provider TEXT NOT NULL,
    model TEXT,
    agent TEXT NOT NULL,
    purpose TEXT,
    post_id INTEGER,
    ok INTEGER NOT NULL,
    error TEXT,
    prompt_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    thoughts_tokens INTEGER DEFAULT 0,
    cost_usd REAL,
    latency_s REAL,
    actual_cost_usd REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_llm_calls_ts ON llm_calls(ts);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reward_weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    weights_json TEXT NOT NULL,
    reason TEXT
);
"""

JSON_SUFFIX = "_json"
MIGRATIONS = [("llm_calls", "actual_cost_usd", "REAL DEFAULT 0")]


class Database:

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        for table, col, decl in MIGRATIONS:
            cols = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self._conn.commit()

    @staticmethod
    def _encode(row: dict[str, Any]) -> dict[str, Any]:
        return {k: (json.dumps(v, ensure_ascii=False) if k.endswith(JSON_SUFFIX) and not isinstance(v, str) else v)
                for k, v in row.items()}

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        for k, v in list(out.items()):
            if k.endswith(JSON_SUFFIX) and isinstance(v, str):
                out[k[: -len(JSON_SUFFIX)]] = json.loads(v)
                del out[k]
        return out

    def insert(self, table: str, **row: Any) -> int:
        row = self._encode(row)
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._lock:
            cur = self._conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values()))
            self._conn.commit()
            return int(cur.lastrowid)

    def upsert(self, table: str, conflict: str, **row: Any) -> None:
        row = self._encode(row)
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        updates = ", ".join(f"{c}=excluded.{c}" for c in row if c != conflict)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {table} ({cols}) VALUES ({marks}) ON CONFLICT({conflict}) DO UPDATE SET {updates}",
                tuple(row.values()),
            )
            self._conn.commit()

    def update(self, table: str, where: str, params: Iterable[Any], **values: Any) -> int:
        values = self._encode(values)
        sets = ", ".join(f"{k}=?" for k in values)
        with self._lock:
            cur = self._conn.execute(f"UPDATE {table} SET {sets} WHERE {where}", (*values.values(), *params))
            self._conn.commit()
            return cur.rowcount

    def execute(self, sql: str, params: Iterable[Any] = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            self._conn.commit()
            return cur.rowcount

    def all(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._decode(r) for r in rows]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return self._decode(row)

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return None if row is None else row[0]

    def log(self, level: str, source: str, message: str) -> None:
        self.insert("event_log", ts=time.time(), level=level, source=source, message=message[:4000])

    def decision(self, agent: str, decision: str, rationale: str = "", data: Any = None) -> None:
        self.insert("decisions", ts=time.time(), agent=agent, decision=decision, rationale=rationale,
                    data_json=data or {})

    def kv_get(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value_json FROM kv WHERE key=?", (key,))
        return default if row is None else row["value"]

    def kv_set(self, key: str, value: Any) -> None:
        self.upsert("kv", "key", key=key, value_json=json.dumps(value, ensure_ascii=False), updated_at=time.time())

    def backup(self, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(str(dest))
            with target:
                self._conn.backup(target)
            target.close()
        return dest

    def close(self) -> None:
        with self._lock:
            self._conn.close()
