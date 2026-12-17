from __future__ import annotations

import time

PRICES: dict[str, list[tuple[str | None, float, float]]] = {
    "gemini-4-argon": [("2026-11-30", 2.00, 10.00), (None, 4.00, 20.00)],
    "gemini-3.8-flash": [("2026-12-31", 0.75, 3.75), (None, 1.50, 7.50)],
}
PRICES_CHECKED = "2026-11-01"


def price_for(model: str, ts: float | None = None) -> tuple[float, float] | None:
    periods = PRICES.get(model)
    if not periods:
        return None
    day = time.strftime("%Y-%m-%d", time.gmtime(ts if ts is not None else time.time()))
    for last_day, p_in, p_out in periods:
        if last_day is None or day <= last_day:
            return p_in, p_out
    return None


def estimate_cost(model: str, prompt_tokens: int, output_tokens: int, ts: float | None = None) -> float | None:
    p = price_for(model, ts)
    if p is None:
        return None
    return (prompt_tokens * p[0] + output_tokens * p[1]) / 1_000_000
