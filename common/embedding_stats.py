"""Aggregated embedding usage logging (per API-key user).

Embedding traffic can be many requests per second; per-request lines are
DEBUG-only. Instead, one INFO summary line is logged per interval
(``logging.log_embedding_summary_interval``, default 60s, 0 = off),
attributing usage to the authenticated user identifiers:

    Embeddings (60s): user=alice 42 reqs, 128 inputs, 18432 tok; user=bob 3 reqs, 9 inputs, 1200 tok

Requests with no authenticated user (auth disabled) are counted under
"(anonymous)".
"""

import asyncio
import time

from loguru import logger

from common.tabby_config import config

# user label -> [requests, inputs, prompt_tokens]
_stats: dict[str, list[int]] = {}
_window_start: float | None = None


def _interval() -> int:
    return config.logging.log_embedding_summary_interval or 0


def record_embedding_request(user: str | None, inputs: int, tokens: int):
    """Count one successful embedding request (event-loop thread only)."""
    global _window_start
    if _interval() <= 0:
        return
    label = user or "(anonymous)"
    entry = _stats.get(label)
    if entry is None:
        entry = _stats[label] = [0, 0, 0]
    entry[0] += 1
    entry[1] += inputs
    entry[2] += tokens
    if _window_start is None:
        _window_start = time.monotonic()


def flush_embedding_stats() -> bool:
    """Log one summary line for the accumulated window; True if logged."""
    global _window_start
    if not _stats:
        _window_start = None
        return False
    elapsed = max(1, round(time.monotonic() - _window_start))
    parts = [
        f"user={user} {reqs} reqs, {inputs} inputs, {tokens} tok"
        for user, (reqs, inputs, tokens) in sorted(_stats.items())
    ]
    logger.info(f"Embeddings ({elapsed}s): " + "; ".join(parts))
    _stats.clear()
    _window_start = None
    return True


async def _flush_loop():
    while True:
        interval = _interval()
        await asyncio.sleep(interval if interval > 0 else 60)
        if interval > 0:
            flush_embedding_stats()


def start_embedding_stats_flusher() -> asyncio.Task:
    return asyncio.create_task(_flush_loop(), name="embedding-stats-flusher")
