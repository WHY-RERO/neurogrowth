from __future__ import annotations

import time


class Clock:
    def now(self) -> float:
        return time.time()


class SimClock(Clock):
    def __init__(self, start: float | None = None):
        self._t = start if start is not None else time.time()

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        self._t += seconds
