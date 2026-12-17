from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..instagram.base import PlatformError

if TYPE_CHECKING:
    from ..core.runtime import Runtime


@dataclass
class TaskResult:
    ok: bool
    data: dict[str, Any]


class Agent:
    name = "agent"

    def __init__(self, rt: "Runtime"):
        self.rt = rt
        self.handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.heartbeat("idle")

    def heartbeat(self, status: str, error: str | None = None) -> None:
        row = self.rt.db.one("SELECT agent FROM agent_status WHERE agent=?", (self.name,))
        if row is None:
            self.rt.db.insert("agent_status", agent=self.name, status=status, last_heartbeat=self.rt.clock.now(),
                              last_error=error)
        else:
            vals: dict[str, Any] = {"status": status, "last_heartbeat": self.rt.clock.now()}
            if error is not None:
                vals["last_error"] = error
            self.rt.db.update("agent_status", "agent=?", (self.name,), **vals)

    def run(self, task: dict[str, Any]) -> TaskResult:
        handler = self.handlers.get(task["kind"])
        if handler is None:
            raise ValueError(f"{self.name} has no handler for {task['kind']!r}")
        self.heartbeat("running")
        t0 = time.perf_counter()
        try:
            data = handler(task.get("payload") or {})
        except Exception as exc:
            dt = time.perf_counter() - t0
            self.rt.db.execute("UPDATE agent_status SET failures=failures+1, total_runtime_s=total_runtime_s+? "
                               "WHERE agent=?", (dt, self.name))
            self.heartbeat("error", error=f"{type(exc).__name__}: {exc}"[:1000])
            raise
        dt = time.perf_counter() - t0
        self.rt.db.execute("UPDATE agent_status SET successes=successes+1, total_runtime_s=total_runtime_s+? "
                           "WHERE agent=?", (dt, self.name))
        self.heartbeat("idle")
        return TaskResult(ok=True, data=data or {})

    @staticmethod
    def is_retryable(exc: BaseException) -> bool:
        if isinstance(exc, PlatformError):
            return exc.retryable
        return not isinstance(exc, (ValueError, KeyError, TypeError))
