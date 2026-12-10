import asyncio
from asyncio import CancelledError, InvalidStateError

from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette import EventSourceResponse

from common import model
from common.auth import check_api_key, check_embeddings_permission, check_rerank_permission
from common.key_limits import check_key_rate_limit
from common.debug_requests import log_chat_completion_request
from common.model import check_embeddings_container, check_model_container, check_rerank_container
from common.networking import handle_request_error, DisconnectHandler, run_with_request_disconnect
from common.request_summary import log_request_summary
from common.tabby_config import config
from common.logger import xlogger
from endpoints.OAI.types.completion import CompletionRequest, CompletionResponse
from endpoints.OAI.types.chat_completion import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from endpoints.OAI.types.embedding import EmbeddingsRequest, EmbeddingsResponse
from endpoints.OAI.types.rerank import RerankRequest, RerankResponse
from endpoints.OAI.utils.common_ import load_inline_model
from endpoints.OAI.utils.chat_completion import (
    apply_chat_template,
    generate_chat_completion,
    stream_generate_chat_completion,
)
from endpoints.OAI.utils.completion import (
    generate_completion,
    stream_generate_completion,
)
from endpoints.OAI.utils.embeddings import get_embeddings
from endpoints.OAI.utils.rerank import get_rerank


api_name = "OAI"
router = APIRouter()
urls = {
    "Completions": "http://{host}:{port}/v1/completions",
    "Chat completions": "http://{host}:{port}/v1/chat/completions",
}

# Block when model is still loading while second inline load request comes in
load_lock: asyncio.Lock = asyncio.Lock()


def setup():
    return router


def _reserve_capacity(request: Request, n_jobs: int):
    """Admission gate for the fork TP/MTP generator: when every batch slot is
    busy (or reserved), answer 429 + Retry-After immediately instead of queueing
    the request behind a full batch. Returns the generator when a reservation
    was taken; the caller releases it if the request fails before enqueueing.
    Non-fork backends are unaffected (no try_reserve -> no gate)."""

    fork_gen = getattr(model.container, "generator", None)
    if fork_gen is None or not hasattr(fork_gen, "try_reserve"):
        return None
    if not fork_gen.try_reserve(request.state.id, n_jobs):
        raise HTTPException(
            status_code=429,
            detail="Server batch capacity is full. Retry after the delay given in Retry-After.",
            headers={"Retry-After": str(fork_gen.retry_after_seconds())},
        )
    return fork_gen


def _apply_response_format(data) -> None:
    """Normalize the OAI `response_format` into a `json_schema` grammar constraint.

    Supported forms:
      - {"type": "json_object"}                        -> any JSON object
      - {"type": "json_schema", "json_schema": {...}}   -> the given schema
      - {"type": "json"}                               -> tabbyAPI's historical alias

    A schema passed directly as the top-level `json_schema` argument (a tabbyAPI
    extension) is left untouched; an explicit `response_format` wins over it.
    """

    rf = getattr(data, "response_format", None)
    rf_type = (getattr(rf, "type", None) or "text").strip().lower()

    if rf_type in ("json", "json_object"):
        # `json_object` is the standard OAI name, `json` is tabbyAPI's alias for
        # it. Constrain to a JSON object instead of leaving the model
        # unconstrained -- previously `json_object` was not recognized at all, so
        # the model replied with prose or ```json fenced blocks.
        data.json_schema = {"type": "object"}
        return

    if rf_type == "json_schema":
        schema = getattr(rf, "json_schema", None)
        if schema is None:
            xlogger.warning(
                "response_format.type is 'json_schema' but no schema was supplied. "
                "Falling back to a bare JSON object."
            )
            data.json_schema = {"type": "object"}
        else:
            data.json_schema = schema
        return

    # "text" (or an unknown type): no grammar constraint from response_format.
    # Leave any top-level `json_schema` the client supplied in place.


# Completions endpoint
@router.post(
    "/v1/completions",
    dependencies=[
        Depends(check_api_key),
        Depends(check_key_rate_limit),
        Depends(log_request_summary),
    ],
)
async def completion_request(request: Request, data: CompletionRequest) -> CompletionResponse:
    """
    Generates a completion from a prompt.

    If stream = true, this returns an SSE stream.
    """

    if config.network.disable_text_completion:
        raise HTTPException(
            404,
            "Text completions are disabled on this server (network.disable_text_completion). "
            "Use /v1/chat/completions instead.",
        )

    raw_json = await request.json()
    xlogger.debug("[ENDPOINT] /v1/completions", {"raw": raw_json})

    await load_lock.acquire()
    if data.model:
        await load_inline_model(data.model, request)
    else:
        await check_model_container()
    model_path = model.container.model_dir
    load_lock.release()

    # Prepare raw prompt (will be str or list[str])
    prompt = data.prompt

    n_jobs = data.n * (len(prompt) if isinstance(prompt, list) else 1)
    fork_gen = _reserve_capacity(request, n_jobs)

    try:
        _apply_response_format(data)

        disconnect_handler = DisconnectHandler(request, "/v1/completions")
        await disconnect_handler.poll()

        if data.stream and not config.developer.disable_request_streaming:
            model.check_context_length(prompt, data)
            return EventSourceResponse(
                stream_generate_completion(prompt, data, request, model_path, disconnect_handler),
                ping=config.network.sse_ping_interval,
            )
        else:
            response = await generate_completion(
                prompt, data, request, model_path, disconnect_handler
            )
            return response

    except (CancelledError, InvalidStateError) as ex:
        if fork_gen is not None:
            fork_gen.release_reservation(request.state.id)
        raise HTTPException(422, "/v1/completions request cancelled by user.") from ex

    except BaseException:
        # Failed before the job enqueued (template/context/auth): free the
        # reservation. After enqueue it was already consumed -> no-op.
        if fork_gen is not None:
            fork_gen.release_reservation(request.state.id)
        raise


# Chat completions endpoint
@router.post(
    "/v1/chat/completions",
    dependencies=[
        Depends(check_api_key),
        Depends(check_key_rate_limit),
        Depends(log_chat_completion_request),
        Depends(log_request_summary),
    ],
)
async def chat_completion_request(
    request: Request, data: ChatCompletionRequest
) -> ChatCompletionResponse:
    """
    Generates a chat completion from a prompt.

    If stream = true, this returns an SSE stream.
    """

    raw_json = await request.json()
    xlogger.debug("[ENDPOINT] /v1/chat/completions", {"raw": raw_json})

    await load_lock.acquire()
    if data.model:
        await load_inline_model(data.model, request)
    else:
        await check_model_container()
    model_path = model.container.model_dir
    load_lock.release()

    fork_gen = _reserve_capacity(request, data.n)

    try:
        # Prepare raw prompt
        if model.container.prompt_template is None:
            error_message = handle_request_error(
                "Chat completions are disabled because a prompt template is not set.",
                exc_info=False,
            ).error.message
            raise HTTPException(422, error_message)
        prompt, mm_embeddings = await apply_chat_template(data)

        _apply_response_format(data)

        disconnect_handler = DisconnectHandler(request, "/v1/chat/completions")
        await disconnect_handler.poll()

        if data.stream and not config.developer.disable_request_streaming:
            model.check_context_length(prompt, data, mm_embeddings)
            return EventSourceResponse(
                stream_generate_chat_completion(
                    prompt, mm_embeddings, data, request, model_path, disconnect_handler
                ),
                ping=config.network.sse_ping_interval,
            )
        else:
            response = await generate_chat_completion(
                prompt, mm_embeddings, data, request, model_path, disconnect_handler
            )
            return response

    except (CancelledError, InvalidStateError) as ex:
        if fork_gen is not None:
            fork_gen.release_reservation(request.state.id)
        raise HTTPException(422, "/v1/chat/completions request cancelled by user.") from ex

    except BaseException:
        # Failed before the job enqueued (template/context/auth): free the
        # reservation. After enqueue it was already consumed -> no-op.
        if fork_gen is not None:
            fork_gen.release_reservation(request.state.id)
        raise


# Embeddings endpoint
@router.post(
    "/v1/embeddings",
    dependencies=[
        Depends(check_api_key),
        Depends(check_embeddings_permission),
        Depends(check_embeddings_container),
    ],
)
async def embeddings(request: Request, data: EmbeddingsRequest) -> EmbeddingsResponse:
    embeddings_task = asyncio.create_task(get_embeddings(data, request))
    response = await run_with_request_disconnect(
        request,
        embeddings_task,
        f"Embeddings request {request.state.id} cancelled",
    )

    return response


# Rerank endpoint (Jina/Cohere/infinity-compatible; /rerank and /v1/rerank aliases)
@router.post(
    "/rerank",
    dependencies=[
        Depends(check_api_key),
        Depends(check_rerank_permission),
        Depends(check_rerank_container),
    ],
)
@router.post(
    "/v1/rerank",
    dependencies=[
        Depends(check_api_key),
        Depends(check_rerank_permission),
        Depends(check_rerank_container),
    ],
)
async def rerank(request: Request, data: RerankRequest) -> RerankResponse:
    rerank_task = asyncio.create_task(get_rerank(data, request))
    response = await run_with_request_disconnect(
        request,
        rerank_task,
        f"Rerank request {request.state.id} cancelled",
    )

    return response
