"""Tiny in-memory sliding-window rate limiter (per client IP).

Good enough for a single-process demo. In production, put this in the API gateway
or use Redis so limits are shared across workers.
"""
import time
from collections import defaultdict, deque

from fastapi import Request

from app.config import get_settings
from app.core.exceptions import AppError

_hits: dict[str, deque] = defaultdict(deque)
WINDOW_SECONDS = 60


def reset() -> None:
    _hits.clear()


async def rate_limit(request: Request) -> None:
    limit = get_settings().rate_limit_per_minute
    if limit <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    q = _hits[ip]
    while q and now - q[0] > WINDOW_SECONDS:
        q.popleft()
    if len(q) >= limit:
        raise AppError("Too many requests. Please wait a moment and try again.", "rate_limited", 429)
    q.append(now)
