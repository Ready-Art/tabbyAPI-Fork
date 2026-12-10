"""
In-flight concurrency + rolling-window rate limits for image processing (ReadyArt fork).

Two independent mechanisms, both read live from config.vision (0 = unlimited):

1. Concurrency caps (same admission pattern as common/embedding_limiter.py):
   - vision_max_concurrent: simultaneous image requests server-wide
   - vision_max_concurrent_per_key: simultaneous image requests per API key
     (auth-disabled traffic shares one anonymous bucket)

2. Rolling-window rate limits (count IMAGES, not requests):
   - vision_rate_limit: max images per vision_rate_window seconds server-wide
   - vision_rate_limit_per_key: max images per window per API key

A request over any cap is rejected immediately with 429 + Retry-After instead of
queueing. Concurrency counters are event-loop-local (check-and-increment runs with
no await between, so atomic under asyncio); the slot is always released in finally.
Rate-limit timestamps are recorded at admission and expire after the window.
"""

import math
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import HTTPException

from common.auth import current_api_key
from common.tabby_config import config

_inflight_total = 0
_inflight_per_key: dict = {}
_rate_total: deque = deque()
_rate_per_key: dict = {}


def vision_inflight() -> dict:
    """Snapshot of current in-flight counts (diagnostics/tests)."""
    return {"total": _inflight_total, "per_key": dict(_inflight_per_key)}


def _prune(dq: deque, window: float, now: float):
    while dq and now - dq[0] >= window:
        dq.popleft()


def _rate_wait(dq: deque, cap: int, num_images: int, window: float, now: float):
    """Seconds to wait before num_images fit under cap, or None if they fit now."""
    if cap <= 0:
        return None
    _prune(dq, window, now)
    overflow = len(dq) + num_images - cap
    if overflow <= 0:
        return None
    # the overflow-th oldest timestamp must expire to free enough slots
    wait = window - (now - dq[overflow - 1])
    return max(1, math.ceil(wait))


@asynccontextmanager
async def vision_slot(num_images: int = 1):
    global _inflight_total

    v = config.vision
    total_cap = int(v.vision_max_concurrent or 0)
    key_cap = int(v.vision_max_concurrent_per_key or 0)
    rate_total = int(v.vision_rate_limit or 0)
    rate_key = int(v.vision_rate_limit_per_key or 0)
    window = float(v.vision_rate_window or 60)
    key = current_api_key.get() or ""
    now = time.monotonic()

    if total_cap > 0 and _inflight_total >= total_cap:
        raise HTTPException(
            429, detail="Vision server concurrency limit reached. "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": "1"})
    if key_cap > 0 and _inflight_per_key.get(key, 0) >= key_cap:
        raise HTTPException(
            429, detail="This API key's vision concurrency limit reached. "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": "1"})

    wait = _rate_wait(_rate_total, rate_total, num_images, window, now)
    if wait is not None:
        raise HTTPException(
            429, detail="Server vision rate limit reached (images per window). "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": str(wait)})
    key_dq = _rate_per_key.get(key)
    if key_dq is None:
        key_dq = _rate_per_key[key] = deque()
    wait = _rate_wait(key_dq, rate_key, num_images, window, now)
    if wait is not None:
        raise HTTPException(
            429, detail="This API key's vision rate limit reached (images per window). "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": str(wait)})

    _inflight_total += 1
    _inflight_per_key[key] = _inflight_per_key.get(key, 0) + 1
    for _ in range(num_images):
        _rate_total.append(now)
        key_dq.append(now)
    try:
        yield
    finally:
        _inflight_total -= 1
        remaining = _inflight_per_key.get(key, 0) - 1
        if remaining <= 0:
            _inflight_per_key.pop(key, None)
        else:
            _inflight_per_key[key] = remaining