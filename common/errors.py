from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


class ContextLengthExceededError(ValueError):
    """Raised when a tokenized prompt exceeds the loaded model's context limit."""


class ContextLengthHTTPException(HTTPException):
    """HTTP error for OpenAI-compatible context overflow responses."""

    def __init__(self, message: str):
        super().__init__(status_code=400, detail=message)


def context_length_error_content(message: str) -> dict:
    """Build an OpenAI-compatible context overflow error."""

    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": None,
            "code": "context_length_exceeded",
        }
    }


async def context_length_exception_handler(
    request: Request, exc: ContextLengthHTTPException
) -> JSONResponse:
    """Return the OpenAI error shape expected by compatible clients."""

    return JSONResponse(
        status_code=exc.status_code,
        content=context_length_error_content(exc.detail),
    )


class FullReprocessExceededError(ValueError):
    """Raised when a prompt over the max_reprocess_tokens cap would prefill from
    scratch (brand-new or full re-process) on the MP+MTP prompt-cache paths.
    Partial reuse (continuations, boundary restores, prefix rewinds) is never
    gated, so conversations may grow past the cap naturally."""


class FullReprocessHTTPException(HTTPException):
    """HTTP error for full-reprocess-disabled responses."""

    def __init__(self, message: str):
        super().__init__(status_code=400, detail=message)


def full_reprocess_error_content(message: str) -> dict:
    """Build an OpenAI-compatible full-reprocess-disabled error."""

    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": None,
            "code": "full_reprocess_disabled",
        }
    }


async def full_reprocess_exception_handler(
    request: Request, exc: FullReprocessHTTPException
) -> JSONResponse:
    """Return the OpenAI error shape expected by compatible clients."""

    return JSONResponse(
        status_code=exc.status_code,
        content=full_reprocess_error_content(exc.detail),
    )


class KeyLimitExceededError(ValueError):
    """Raised when a request exceeds its API key's per-key abuse limits
    (prompt-context cap or generation-length cap). Rate/budget limits answer
    429 at endpoint admission instead; this is the 400 size-cap path."""


class KeyLimitHTTPException(HTTPException):
    """HTTP error for per-key limit violations."""

    def __init__(self, message: str):
        super().__init__(status_code=400, detail=message)


def key_limit_error_content(message: str) -> dict:
    """Build an OpenAI-compatible per-key-limit error."""

    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": None,
            "code": "key_limit_exceeded",
        }
    }


async def key_limit_exception_handler(
    request: Request, exc: KeyLimitHTTPException
) -> JSONResponse:
    """Return the OpenAI error shape expected by compatible clients."""

    return JSONResponse(
        status_code=exc.status_code,
        content=key_limit_error_content(exc.detail),
    )


class GrammarTooComplexError(ValueError):
    """Raised when a JSON schema / grammar constraint cannot be compiled safely:
    either the structural complexity guard rejected it, or the kbnf compiler
    exceeded the build timeout. Compiling such a schema synchronously would
    wedge the request (and, before the off-loop build, the whole event loop)."""


class GrammarHTTPException(HTTPException):
    """HTTP error for unbuildable grammar/schema constraints."""

    def __init__(self, message: str):
        super().__init__(status_code=400, detail=message)


def grammar_error_content(message: str) -> dict:
    """Build an OpenAI-compatible grammar-constraint error."""

    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": None,
            "code": "grammar_too_complex",
        }
    }


async def grammar_exception_handler(
    request: Request, exc: GrammarHTTPException
) -> JSONResponse:
    """Return the OpenAI error shape expected by compatible clients."""

    return JSONResponse(
        status_code=exc.status_code,
        content=grammar_error_content(exc.detail),
    )


def validate_context_requirements(
    context_len: int,
    max_seq_len: int,
    max_tokens: int,
    cache_capacity: int,
    max_rq_tokens: int | None = None,
    allocation_boundary: int = 256,
):
    """Validate the initial cache allocation required by an ExLlamaV3 job."""

    if context_len > max_seq_len:
        raise ContextLengthExceededError(
            f"Prompt length {context_len} exceeds the available context size "
            f"of {max_seq_len} tokens"
        )

    if max_tokens <= 0:
        max_tokens = max_seq_len - context_len - 1

    if max_rq_tokens is not None:
        required_tokens = (
            (context_len - 1 + max_rq_tokens + allocation_boundary - 1) // allocation_boundary
        ) * allocation_boundary
    else:
        required_tokens = context_len + max_tokens

    if required_tokens > cache_capacity:
        raise ContextLengthExceededError(
            f"Initial job allocation requires {required_tokens} cache tokens, "
            f"which exceeds the available context size of {cache_capacity} tokens"
        )
