from __future__ import annotations

import traceback
from typing import Any

from ..storage.db import Database
from .clock import Clock


class TaskQueue:
    def __init__(self, db: Database, clock: Clock):
        self.db = db
        self.clock = clock

    def enqueue(self, agent: str, kind: str, payload: dict[str, Any] | None = None, delay_s: float = 0,
                max_attempts: int = 3, dedupe: bool = False) -> int | None:
        payload = payload or {}
        if dedupe:
            import json
            existing = self.db.scalar(
                "SELECT id FROM tasks WHERE agent=? AND kind=? AND payload_json=? AND status IN ('pending','running')",
                (agent, kind, json.dumps(payload, ensure_ascii=False)))
            if existing:
                return None
        now = self.clock.now()
        return self.db.insert("tasks", created_at=now, run_at=now + delay_s, agent=agent, kind=kind,
                              payload_json=payload, status="pending", max_attempts=max_attempts)

    def due(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.all("SELECT * FROM tasks WHERE status='pending' AND run_at<=? ORDER BY run_at, id LIMIT ?",
                           (self.clock.now(), limit))
        for r in rows:
            self.db.update("tasks", "id=?", (r["id"],), status="running", attempts=r["attempts"] + 1)
            r["attempts"] += 1
        return rows

    def complete(self, task_id: int) -> None:
        self.db.update("tasks", "id=?", (task_id,), status="done", finished_at=self.clock.now(), last_error=None)

    def fail(self, task: dict[str, Any], exc: BaseException, retryable: bool = True) -> str:
        err = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:2000]
        if retryable and task["attempts"] < task["max_attempts"]:
            backoff = 60 * (4 ** (task["attempts"] - 1))
            self.db.update("tasks", "id=?", (task["id"],), status="pending", run_at=self.clock.now() + backoff,
                           last_error=err)
            return "retry"
        self.db.update("tasks", "id=?", (task["id"],), status="dead", finished_at=self.clock.now(), last_error=err)
        return "dead"

    def defer(self, task: dict[str, Any], run_at: float, reason: str) -> None:
        self.db.update("tasks", "id=?", (task["id"],), status="pending", run_at=run_at,
                       attempts=max(task["attempts"] - 1, 0), last_error=f"waiting: {reason}"[:2000])

    def recover_stuck(self, older_than_s: float = 3600) -> int:
        return self.db.execute("UPDATE tasks SET status='pending' WHERE status='running' AND run_at<?",
                               (self.clock.now() - older_than_s,))

    def counts(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self.db.all("SELECT status, COUNT(*) n FROM tasks GROUP BY status")}
