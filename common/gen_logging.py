"""
Functions for logging generation events.
"""

from common.logger import xlogger
from typing import Optional


def broadcast_status():
    """Prompt/response content is never logged (privacy)."""
    xlogger.info("Generation logging is disabled (prompt/response content is never logged)")


def log_generation_params(**kwargs):
    """No-op: generation parameters (which can embed user content) are never logged."""
    return None


def log_prompt(prompt: str, request_id: str, negative_prompt: Optional[str] = None):
    """No-op: prompts (user chat content) are never written to logs."""
    return None


def log_response(request_id: str, response: str):
    """No-op: generated responses are never written to logs."""
    return None


def log_metrics(
    request_id: str,
    metrics: dict,
    context_len: Optional[int],
    max_seq_len: int,
):
    initial_response = (
        f"Metrics (ID: {request_id}): {metrics.get('gen_tokens')} "
        f"tokens generated in {metrics.get('total_time')} seconds"
    )
    itemization = []
    extra_parts = []

    itemization.append(f"Queue: {metrics.get('queue_time')} s")

    cached_tokens = metrics.get("cached_tokens")
    prompt_tokens = metrics.get("prompt_tokens")

    itemization.append(
        f"Process: {cached_tokens} cached tokens and "
        f"{prompt_tokens - cached_tokens} new tokens at "
        f"{metrics.get('prompt_tokens_per_sec')} T/s"
    )

    itemization.append(f"Generate: {metrics.get('gen_tokens_per_sec')} T/s")

    # Add context (original token count)
    if context_len:
        itemization.append(f"Context: {context_len} tokens")

        if context_len > max_seq_len:
            extra_parts.append("<-- Not accurate (truncated)")

    # Add draft metrics
    if "draft_accept" in metrics:
        accept = metrics.get("draft_accept")
        reject = metrics.get("draft_reject", 1)
        total_draft = accept + reject
        accept_rate = accept / total_draft
        itemization.append(
            f"Draft: {accept} / {total_draft} tokens accepted ({accept_rate * 100:.2f}%)"
        )

    # Print output
    xlogger.info(
        initial_response,
        {
            "new_tokens": prompt_tokens - cached_tokens,
            "cached_tokens": cached_tokens,
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_per_second": metrics.get("prompt_tokens_per_sec"),
            "gen_tokens_per_second": metrics.get("gen_tokens_per_sec"),
            "context_len": context_len,
            "max_seq_len": max_seq_len,
        },
        details="(" + ", ".join(itemization) + ") " + " ".join(extra_parts),
    )
