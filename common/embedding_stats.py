"""Aggregated embedding + rerank usage logging (per API-key user).

Embedding/rerank traffic can be many requests per second; per-request lines
are DEBUG-only. Instead, one INFO summary line per kind is logged per interval
(``logging.log_embedding_summary_interval``, default 60s, 0 = off),
attributing usage to the authenticated user identifiers:

    Embeddings (60s): user=alice 42 reqs, 128 inputs, 18432 tok; user=bob 3 reqs, 9 inputs, 1200 tok
    Rerank (60s): user=alice 12 reqs, 240 pairs, 96000 tok

Requests with no authenticated user (auth disabled) are counted under
"(anonymous)".
"""

import asyncio
import time

from loguru import logger

from common.tabby_config import config

# kind -> {user label -> [requests, units, prompt_tokens]}
_stats: dict[str, dict[str, list[int]]] = {"embeddings": {}, "rerank": {}, "vision": {}}
_window_start: dict[str, float | None] = {"embeddings": None, "rerank": None, "vision": None}

# console line prefix + unit noun per kind
_KIND_LABEL = {"embeddings": ("Embeddings", "inputs"), "rerank": ("Rerank", "pairs"),
               "vision": ("Vision", "images")}


def _interval() -> int:
    return config.logging.log_embedding_summary_interval or 0


def _record(kind: str, user: str | None, units: int, tokens: int):
    if _interval() <= 0:
        return
    label = user or "(anonymous)"
    bucket = _stats[kind]
    entry = bucket.get(label)
    if entry is None:
        entry = bucket[label] = [0, 0, 0]
    entry[0] += 1
    entry[1] += units
    entry[2] += tokens
    if _window_start[kind] is None:
        _window_start[kind] = time.monotonic()


def record_embedding_request(user: str | None, inputs: int, tokens: int):
    """Count one successful embedding request (event-loop thread only)."""
    _record("embeddings", user, inputs, tokens)


def record_rerank_request(user: str | None, pairs: int, tokens: int):
    """Count one successful rerank request (event-loop thread only)."""
    _record("rerank", user, pairs, tokens)


def record_vision_request(user: str | None, images: int, tokens: int):
    """Count one successful image-processing request (event-loop thread only).
    ``tokens`` is the soft-token count produced for the prompt's images."""
    _record("vision", user, images, tokens)


def _flush_kind(kind: str) -> bool:
    bucket = _stats[kind]
    if not bucket:
        _window_start[kind] = None
        return False
    elapsed = max(1, round(time.monotonic() - _window_start[kind]))
    name, unit = _KIND_LABEL[kind]
    parts = [
        f"user={user} {reqs} reqs, {units} {unit}, {tokens} tok"
        for user, (reqs, units, tokens) in sorted(bucket.items())
    ]
    logger.info(f"{name} ({elapsed}s): " + "; ".join(parts))
    bucket.clear()
    _window_start[kind] = None
    return True


def flush_embedding_stats() -> bool:
    """Log one summary line per kind with activity; True if anything logged."""
    flushed = False
    for kind in _stats:
        if _flush_kind(kind):
            flushed = True
    return flushed


async def _flush_loop():
    while True:
        interval = _interval()
        await asyncio.sleep(interval if interval > 0 else 60)
        if interval > 0:
            flush_embedding_stats()


def start_embedding_stats_flusher() -> asyncio.Task:
    return asyncio.create_task(_flush_loop(), name="embedding-stats-flusher")
