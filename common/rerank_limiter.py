"""
In-flight concurrency limits for /rerank + /v1/rerank (ReadyArt fork).

Two independent caps, both read live from config.rerank (0 = unlimited):
- rerank_max_concurrent: total simultaneous rerank requests server-wide
- rerank_max_concurrent_per_key: simultaneous requests per API key
  (auth-disabled traffic shares one anonymous bucket)

A request over either cap is rejected immediately with 429 + Retry-After
(same admission pattern as the embedding limiter / generation batch gate)
instead of queueing. Counters are event-loop-local: the check-and-increment
runs without an await in between, so it is atomic under asyncio; the slot is
always released in finally (errors and client disconnects included).
"""

from contextlib import asynccontextmanager

from fastapi import HTTPException

from common.auth import current_api_key
from common.tabby_config import config

_inflight_total = 0
_inflight_per_key: dict = {}


def rerank_inflight() -> dict:
    """Snapshot of current in-flight counts (diagnostics/tests)."""
    return {"total": _inflight_total, "per_key": dict(_inflight_per_key)}


@asynccontextmanager
async def rerank_slot():
    global _inflight_total

    total_cap = int(config.rerank.rerank_max_concurrent or 0)
    key_cap = int(config.rerank.rerank_max_concurrent_per_key or 0)
    key = current_api_key.get() or ""

    if total_cap > 0 and _inflight_total >= total_cap:
        raise HTTPException(
            429,
            detail="Rerank server concurrency limit reached. "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": "1"},
        )
    if key_cap > 0 and _inflight_per_key.get(key, 0) >= key_cap:
        raise HTTPException(
            429,
            detail="This API key's rerank concurrency limit reached. "
            "Retry after the delay given in Retry-After.",
            headers={"Retry-After": "1"},
        )

    _inflight_total += 1
    _inflight_per_key[key] = _inflight_per_key.get(key, 0) + 1
    try:
        yield
    finally:
        _inflight_total -= 1
        remaining = _inflight_per_key.get(key, 0) - 1
        if remaining <= 0:
            _inflight_per_key.pop(key, None)
        else:
            _inflight_per_key[key] = remaining
