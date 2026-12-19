"""MCP bridge for the built-in chat's assistant mode (/v1/web/mcp/*).

Users register their own remote MCP servers in the browser (Assistant →
Tools). The browser cannot call arbitrary MCP servers directly (CORS), so
tabbyAPI speaks the MCP protocol on the user's behalf: initialize, tools/list
and tools/call over Streamable HTTP (legacy HTTP+SSE fallback).

Server URLs and auth headers are supplied by the browser on every request and
are never stored server-side; live sessions are cached in memory per API key
with idle expiry (common/mcp_client.py). Every route requires an API key with
MCP access (user keys: allow_mcp, granted via POST /v1/auth/keys/mcp; legacy
api/admin keys always may) and passes the per-key request rate limits.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import common.auth as auth
from common.auth import check_api_key, check_mcp_permission
from common.key_limits import check_key_rate_limit
from common.tabby_config import config

router = APIRouter()

_DEPS = [
    Depends(check_api_key),
    Depends(check_mcp_permission),
    Depends(check_key_rate_limit),
]


def _mcp_enabled():
    if not config.web.enable or not config.mcp.enable:
        raise HTTPException(404, "The MCP bridge is disabled on this server.")


class McpServerRef(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    headers: Optional[dict] = Field(
        default=None,
        description="Extra headers forwarded to the MCP server (e.g. Authorization).",
    )


class McpCallRequest(McpServerRef):
    name: str = Field(..., min_length=1, max_length=256)
    arguments: Optional[dict] = None


@router.get("/v1/web/mcp/status", dependencies=_DEPS)
async def mcp_status():
    """Lightweight probe: this key may use the MCP bridge. 403 = not granted."""
    _mcp_enabled()
    return {
        "ok": True,
        "timeout": int(config.mcp.timeout or 120),
        "max_servers_per_key": int(config.mcp.max_servers_per_key or 10),
    }


@router.post("/v1/web/mcp/test", dependencies=_DEPS)
async def mcp_test(data: McpServerRef):
    """Connect + initialize + list tools (add-server / test-connection flow).
    The session stays cached for subsequent tools/call requests."""
    _mcp_enabled()
    from common import mcp_client

    try:
        return await mcp_client.probe(
            auth.current_api_key.get(), data.url, data.headers
        )
    except mcp_client.McpError as e:
        raise HTTPException(e.status, e.message) from e


@router.post("/v1/web/mcp/tools", dependencies=_DEPS)
async def mcp_tools(data: McpServerRef):
    """tools/list on an MCP server (cached session, re-initialized if stale)."""
    _mcp_enabled()
    from common import mcp_client

    try:
        return await mcp_client.list_tools(
            auth.current_api_key.get(), data.url, data.headers
        )
    except mcp_client.McpError as e:
        raise HTTPException(e.status, e.message) from e


@router.post("/v1/web/mcp/call", dependencies=_DEPS)
async def mcp_call(data: McpCallRequest):
    """tools/call on an MCP server. Returns {content, isError} — the MCP
    result content blocks (text / image / resource) pass through unchanged."""
    _mcp_enabled()
    from common import mcp_client

    try:
        return await mcp_client.call_tool(
            auth.current_api_key.get(), data.url, data.headers,
            data.name, data.arguments or {},
        )
    except mcp_client.McpError as e:
        raise HTTPException(e.status, e.message) from e