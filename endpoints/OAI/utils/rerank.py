"""Rerank endpoint logic (native DeBERTa-v2 cross-encoder backend)."""

from fastapi import HTTPException, Request

from common import model
from common.logger import xlogger
from endpoints.OAI.types.rerank import (
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankUsage,
)


async def get_rerank(data: RerankRequest, request: Request) -> RerankResponse:
    model_path = model.rerank_container.model_dir

    xlogger.debug(f"Received rerank request {request.state.id}")

    if data.top_n is not None and data.top_n < 1:
        raise HTTPException(400, "top_n must be a positive integer.")

    from common.rerank_limiter import rerank_slot

    try:
        # Per-key + server-wide in-flight caps; over-cap -> 429 + Retry-After.
        # The slot is released on errors and client disconnects alike.
        async with rerank_slot():
            rerank_data = await model.rerank_container.generate(data.query, data.documents)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    scores = rerank_data.get("scores")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    if data.top_n is not None:
        order = order[: data.top_n]

    results = [
        RerankResult(
            index=i,
            relevance_score=scores[i],
            document=data.documents[i] if data.return_documents else None,
        )
        for i in order
    ]

    usage = rerank_data.get("usage")
    response = RerankResponse(
        id=request.state.id,
        model=model_path.name,
        results=results,
        usage=RerankUsage(prompt_tokens=usage, total_tokens=usage),
    )

    # Aggregated per-user usage summary (one INFO line per interval) instead
    # of per-request spam. The user identifier comes from the API key.
    from common.auth import current_user_id
    from common.embedding_stats import record_rerank_request

    record_rerank_request(current_user_id.get(), len(data.documents), usage or 0)

    xlogger.debug(f"Finished rerank request {request.state.id}")

    return response
