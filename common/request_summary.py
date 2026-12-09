"""Per-request summary logging: where a request came from and what kind it is.

One concise console/log line per generation request (chat completions,
completions, Kobold generate), e.g.:

    Request 3f9a2c1d: BeaverNET POST /v1/chat/completions model=my-model kind=chat+tools+reasoning stream=yes
    Request 91b07e2a: direct(192.168.1.50) POST /v1/chat/completions model=my-model kind=chat stream=no

Source: requests routed in-process by the built-in BeaverNet agent carry the
``x-tabby-source: beavernet`` header; everything else is a direct HTTP client
(shown with its address). Kind: tool usage (tools/functions/tool_choice or a
tool-loop message history), reasoning usage (reasoning_effort low..xhigh,
enable_thinking, or a reasoning budget), or regular chat. Gated by
``logging.log_request_summary`` (default: on).
"""

from fastapi import Request
from loguru import logger

from common.tabby_config import config

# Injected by common/beavernet.py on every request it routes in-process.
SOURCE_HEADER = "x-tabby-source"

REASONING_EFFORTS_ON = {"low", "medium", "high", "xhigh"}


def describe_source(request: Request) -> str:
    """Where the request came from: BeaverNET (agent) or a direct client."""
    source = request.headers.get(SOURCE_HEADER)
    if source == "beavernet":
        bn_id = request.headers.get("x-beavernet-request-id")
        return f"BeaverNET({bn_id})" if bn_id else "BeaverNET"
    if source:
        return source
    client = request.client.host if request.client else "unknown"
    return f"direct({client})"


def _is_true(value) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() in ("true", "1", "yes"))


def classify_chat_body(body: dict) -> str:
    """Classify a chat-completion request body: chat / +tools / +reasoning.

    Based on explicit request signals only — with neither tools nor a
    reasoning switch present, whether the model thinks is up to the chat
    template's default, which isn't known until rendering.
    """
    if not isinstance(body, dict):
        return "chat"

    tool_choice = body.get("tool_choice")
    tools = bool(
        body.get("tools")
        or body.get("functions")
        or (tool_choice is not None and tool_choice != "none")
    )
    if not tools:
        for message in body.get("messages") or []:
            if isinstance(message, dict) and (
                message.get("role") == "tool" or message.get("tool_calls")
            ):
                tools = True
                break

    reasoning = body.get("reasoning_effort") in REASONING_EFFORTS_ON
    if not reasoning:
        template_vars = body.get("chat_template_kwargs") or body.get("template_vars") or {}
        if isinstance(template_vars, dict):
            reasoning = _is_true(template_vars.get("enable_thinking")) or (
                template_vars.get("reasoning_effort") in REASONING_EFFORTS_ON
            )
    if not reasoning:
        reasoning = bool(body.get("reasoning_budget_tokens"))

    kind = "chat"
    if tools:
        kind += "+tools"
    if reasoning:
        kind += "+reasoning"
    return kind


def classify_request(request: Request, body: dict) -> str:
    """Request kind for the summary line, by route."""
    path = request.url.path
    if path == "/v1/chat/completions":
        return classify_chat_body(body)
    if path == "/v1/completions":
        return "completion"
    return "kobold"


async def log_request_summary(request: Request):
    """FastAPI dependency: log one summary line per generation request."""
    if not config.logging.log_request_summary:
        return

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    request_id = (getattr(request.state, "id", "") or "")[:8]
    source = describe_source(request)
    kind = classify_request(request, body)
    model_name = body.get("model") or "(loaded)"
    stream = "yes" if body.get("stream") else "no"

    # Authenticated user identifier (multi-user API keys); omitted when unknown
    # or auth disabled. Set by the auth dependency for this request.
    from common.auth import current_user_id
    user = current_user_id.get()
    user_part = f" user={user}" if user else ""

    logger.info(
        f"Request {request_id}: {source} {request.method} {request.url.path} "
        f"model={model_name} kind={kind} stream={stream}{user_part}"
    )
