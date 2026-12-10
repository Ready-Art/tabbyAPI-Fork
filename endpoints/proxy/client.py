"""Shared HTTP client for the internal service proxies (TTS, ComfyUI).

End users only ever talk to tabbyAPI. The upstream base URLs are INTERNAL:
they must never appear in an API response, error message, header or websocket
close reason. This module enforces that:

  * redirects are NEVER followed (a 3xx becomes a generic 502; Location and
    other hop-by-hop headers are never forwarded),
  * connection failures / timeouts become a generic "service unavailable"
    (aiohttp exception strings contain the internal host:port),
  * upstream 4xx detail text passes a URL-redaction filter; upstream 5xx
    bodies (often tracebacks with internal paths) are replaced wholesale,
  * only Content-Type / Content-Disposition are forwarded from upstream.

Internal URLs appear only in DEBUG-level admin console logs.
"""

import asyncio
import json
import re
from typing import Optional

import aiohttp
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from common.logger import xlogger

_session: Optional[aiohttp.ClientSession] = None

_URL_RE = re.compile(r"(?:https?|wss?)://[^\s\"'<>]+", re.IGNORECASE)


def get_session() -> aiohttp.ClientSession:
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
    return _session


async def close_session():
    global _session
    if _session is not None and not _session.closed:
        await _session.close()
    _session = None


def redact_urls(text: str) -> str:
    """Replace anything URL-shaped so internal hosts never reach a client."""
    return _URL_RE.sub("[redacted]", text)


def _upstream_error_detail(status: int, body: bytes, service: str) -> str:
    if status >= 500:
        return f"The {service} service reported an internal error (HTTP {status})."
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            detail = data.get("detail")
            if detail is None:
                detail = data.get("error") or data.get("message")
            if detail is not None:
                return redact_urls(str(detail))[:2000]
    except Exception:
        pass
    return f"The {service} service rejected the request (HTTP {status})."


async def open_upstream(
    method: str, url: str, *, service: str, timeout: float, **kwargs
) -> aiohttp.ClientResponse:
    """Send a request to an internal upstream and return the LIVE response on
    success (caller streams it or reads it, then releases). Never follows
    redirects. Maps transport failures and upstream error statuses to
    sanitized HTTPExceptions that never contain the internal URL."""
    session = get_session()
    try:
        resp = await session.request(
            method,
            url,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=timeout, connect=10),
            **kwargs,
        )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        xlogger.debug(f"[proxy] {service} upstream unreachable: {type(e).__name__}: {e}")
        raise HTTPException(
            502, f"The {service} service is currently unavailable. Try again later."
        ) from None

    if 300 <= resp.status < 400:
        resp.release()
        xlogger.debug(f"[proxy] {service} upstream redirect ({resp.status}) not followed")
        raise HTTPException(502, f"The {service} service returned an unexpected response.")

    if resp.status >= 400:
        body = await resp.read()
        resp.release()
        detail = _upstream_error_detail(resp.status, body, service)
        status = resp.status if resp.status < 500 else 502
        headers = {}
        retry_after = resp.headers.get("Retry-After")
        if retry_after and status == 429:
            headers["Retry-After"] = retry_after
        raise HTTPException(status, detail, headers=headers or None)

    return resp


async def read_json_body(resp: aiohttp.ClientResponse, *, service: str):
    """Read a full upstream JSON body (success path) and release the response."""
    body = await resp.read()
    resp.release()
    try:
        return json.loads(body)
    except Exception:
        raise HTTPException(
            502, f"The {service} service returned an unexpected response."
        ) from None


def safe_response_headers(resp: aiohttp.ClientResponse) -> dict:
    """Only content headers are forwarded — never Location, Server, etc."""
    headers = {}
    content_type = resp.headers.get("Content-Type")
    if content_type:
        headers["Content-Type"] = content_type
    disposition = resp.headers.get("Content-Disposition")
    if disposition:
        headers["Content-Disposition"] = redact_urls(disposition)
    return headers


async def stream_response(
    resp: aiohttp.ClientResponse, default_content_type: str = "application/octet-stream"
) -> StreamingResponse:
    """Stream an upstream body through to the client chunk by chunk (TTS audio,
    ComfyUI /view images). Releases the upstream connection when the stream
    ends or the client disconnects."""
    headers = safe_response_headers(resp)
    media_type = headers.pop("Content-Type", default_content_type)

    async def chunks():
        try:
            async for chunk in resp.content.iter_chunked(65536):
                yield chunk
        finally:
            resp.release()

    return StreamingResponse(chunks(), media_type=media_type, headers=headers)