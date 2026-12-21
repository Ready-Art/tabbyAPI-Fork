"""MCP client for the chat assistant's tool bridge (/v1/web/mcp/*).

Speaks the Model Context Protocol to USER-PROVIDED remote servers on behalf
of browser clients (browsers cannot call arbitrary MCP servers directly —
CORS). Two transports:

  * Streamable HTTP (2025-03-26 / 2025-06-18): JSON-RPC over POST to the
    server URL; responses arrive as application/json or an SSE stream on the
    POST itself. Sessions are tracked via the Mcp-Session-Id header.
  * Legacy HTTP+SSE (2024-11-05) fallback: GET the URL as an SSE stream, read
    the `endpoint` event, POST messages to that endpoint; responses arrive on
    the held GET stream.

Server URLs and auth headers are supplied by the browser on EVERY request and
are never persisted server-side. Live sessions are cached in memory per
(API key, URL, headers) with idle expiry; a stale session (HTTP 404) is
re-initialized once transparently. Only http/https URLs are accepted.

The shared aiohttp session from endpoints/proxy/client is reused (closed at
server shutdown). Transport failures become generic 502s; JSON-RPC error
messages from the server pass through capped (they are the server's own
words about the user's own request).
"""

import asyncio
import hashlib
import ipaddress
import itertools
import json
import re
import socket
import time
from functools import lru_cache
from typing import Optional
from urllib.parse import urljoin, urlsplit

import aiohttp
from fastapi import HTTPException

from common.logger import xlogger


def _mcp_cfg():
    # Lazy: config_models imports this module's allowlist parser for its field
    # validator, so a module-level config import would cycle (tabby_config
    # builds the config object at import time).
    from common.tabby_config import config

    return config.mcp

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
_CLIENT_INFO = {"name": "tabbyapi-chat-bridge", "version": "1.0"}
_MAX_BODY_BYTES = 8 * 1024 * 1024
_MAX_URL_LEN = 2048
_MAX_HEADER_LEN = 4096
_MAX_LIST_PAGES = 10

_ids = itertools.count(1)


class McpError(Exception):
    """Upstream MCP failure mapped to an HTTP status + client-safe message.
    keep_session=True marks protocol-level errors (the server answered with a
    JSON-RPC error) — the session itself is healthy and must not be dropped."""

    def __init__(self, status: int, message: str, keep_session: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.keep_session = keep_session


def _http_error(status: int, message: str):
    return HTTPException(status, message)


def validate_url(url: str) -> str:
    """http/https only, no embedded credentials, sane length."""
    if not isinstance(url, str) or not url or len(url) > _MAX_URL_LEN:
        raise _http_error(400, "MCP server URL is missing or too long.")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise _http_error(400, "MCP server URL must be http:// or https://.")
    if parts.username or parts.password:
        raise _http_error(400, "Put credentials in headers, not in the URL.")
    return url


def clean_headers(headers) -> dict:
    """User-supplied auth headers forwarded upstream (string->string, capped).
    Hop-by-hop / framing headers are dropped — aiohttp sets those itself."""
    if headers is None:
        return {}
    if not isinstance(headers, dict):
        raise _http_error(400, "MCP headers must be an object of strings.")
    drop = {
        "host", "content-length", "content-type", "accept", "connection",
        "transfer-encoding", "keep-alive", "upgrade", "te", "trailer",
        "mcp-session-id", "mcp-protocol-version",
    }
    out = {}
    for k, v in headers.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise _http_error(400, "MCP headers must be an object of strings.")
        if k.lower() in drop:
            continue
        if len(k) > 256 or len(v) > _MAX_HEADER_LEN:
            raise _http_error(400, "MCP header too long.")
        out[k] = v
    return out


# ---------------------------------------------------------------- URL allowlist
#
# Two layers: a GLOBAL boundary (config mcp.allowed_urls — binds every key,
# including legacy api/admin keys and DISABLE_AUTH servers) and optional
# PER-KEY narrowing (UserKey.mcp_allowed_urls — intersection with the global
# list; legacy keys bypass this layer only). Empty/absent lists = unrestricted
# (byte-identical legacy behavior).
#
# Entry grammar: exact URL (scheme+host+port+path; query/fragment ignored),
# origin (scheme+host+port, any path), hostname (any port, http or https),
# IP literal (any port/path), CIDR (v4/v6). A hostname URL checked against
# IP/CIDR entries resolves at check time and requires ALL resolved addresses
# to match. (DNS TOCTOU vs aiohttp's connect-time resolution is a documented
# residual — prefer IP/CIDR/origin entries for anything sensitive.)


class _UrlRule:
    __slots__ = ("kind", "scheme", "host", "port", "path", "addr", "network")

    def __init__(self, kind, scheme=None, host=None, port=None, path=None,
                 addr=None, network=None):
        self.kind = kind          # url | origin | host | ip | cidr
        self.scheme = scheme
        self.host = host          # normalized ip_address OR lowercase name
        self.port = port
        self.path = path
        self.addr = addr
        self.network = network


def _norm_ip(host: str):
    """ip_address for an IP literal (IPv4-mapped IPv6 normalized to v4),
    None for a hostname. Brackets stripped, case folded."""
    h = (host or "").lower().strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    try:
        a = ipaddress.ip_address(h)
    except ValueError:
        return None
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a


_HOSTNAME_RE = re.compile(r"^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$")


def parse_allowlist_entry(entry: str) -> _UrlRule:
    """One allowlist entry -> rule. Raises ValueError on malformed entries
    (bad scheme, embedded credentials, wildcards, bad CIDR, junk)."""
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError("empty allowlist entry")
    e = entry.strip()
    if len(e) > _MAX_URL_LEN:
        raise ValueError("allowlist entry too long")
    if "://" in e:
        parts = urlsplit(e)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"allowlist URL scheme must be http/https: {e}")
        if parts.username or parts.password:
            raise ValueError(f"allowlist URL must not embed credentials: {e}")
        host = (parts.hostname or "").lower()
        if not host:
            raise ValueError(f"allowlist URL has no host: {e}")
        addr = _norm_ip(host)
        if "*" in host or (addr is None and not _HOSTNAME_RE.match(host)):
            raise ValueError(f"allowlist URL host is invalid: {e}")
        try:
            port = parts.port or (443 if scheme == "https" else 80)
        except ValueError:
            raise ValueError(f"allowlist URL port is invalid: {e}") from None
        path = (parts.path or "").rstrip("/")
        norm_host = addr if addr is not None else host
        if not path:
            return _UrlRule("origin", scheme=scheme, host=norm_host, port=port)
        return _UrlRule("url", scheme=scheme, host=norm_host, port=port, path=path)
    if "/" in e:
        try:
            net = ipaddress.ip_network(e, strict=False)
        except ValueError:
            raise ValueError(f"allowlist entry is not a valid CIDR network: {e}") from None
        if net.num_addresses == 1:
            a = net.network_address
            if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
                a = a.ipv4_mapped
            return _UrlRule("ip", addr=a)
        return _UrlRule("cidr", network=net)
    addr = _norm_ip(e)
    if addr is not None:
        return _UrlRule("ip", addr=addr)
    host = e.lower()
    if "*" in host or not _HOSTNAME_RE.match(host):
        raise ValueError(f"allowlist entry is not a valid hostname/IP/CIDR: {e}")
    return _UrlRule("host", host=host)


@lru_cache(maxsize=64)
def _parse_rules(entries: tuple) -> tuple:
    return tuple(parse_allowlist_entry(e) for e in entries)


def _match_addr(addr, rules) -> bool:
    for r in rules:
        if r.kind == "ip" and addr == r.addr:
            return True
        if r.kind == "cidr" and addr.version == r.network.version and addr in r.network:
            return True
    return False


def _match_url_direct(parts, rules) -> bool:
    """Match without DNS: URL/origin/hostname rules, and IP-literal URLs
    against IP/CIDR rules."""
    scheme = parts.scheme.lower()
    addr = _norm_ip(parts.hostname or "")
    host = addr if addr is not None else (parts.hostname or "").lower()
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError:
        return False
    path = (parts.path or "").rstrip("/")
    for r in rules:
        if r.kind == "host":
            if addr is None and host == r.host:
                return True
        elif r.kind in ("ip", "cidr"):
            if addr is not None and _match_addr(addr, (r,)):
                return True
        elif r.kind == "origin":
            if scheme == r.scheme and host == r.host and port == r.port:
                return True
        elif r.kind == "url":
            if (scheme == r.scheme and host == r.host and port == r.port
                    and path == r.path):
                return True
    return False


async def _url_allowed(url: str, rules: tuple) -> bool:
    parts = urlsplit(url)
    if _match_url_direct(parts, rules):
        return True
    host = parts.hostname
    if host and _norm_ip(host) is None and any(r.kind in ("ip", "cidr") for r in rules):
        # Hostname URL vs IP/CIDR entries: resolve (off-loop) and require ALL
        # addresses to match an IP/CIDR entry.
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.run_in_executor(None, socket.getaddrinfo, host, None)
        except OSError:
            return False
        addrs = [a for a in (_norm_ip(i[4][0]) for i in infos) if a is not None]
        if not addrs:
            return False
        ip_rules = tuple(r for r in rules if r.kind in ("ip", "cidr"))
        return all(_match_addr(a, ip_rules) for a in addrs)
    return False


async def _enforce_allowlist(url: str, key: Optional[str]):
    """Global boundary + per-key narrowing; 403 names the denying layer.
    Runs before any connection and on every POST target (including the
    server-controlled legacy-SSE endpoint URL)."""
    from common import auth

    entries = _mcp_cfg().allowed_urls or []
    if entries:
        try:
            rules = _parse_rules(tuple(entries))
        except ValueError:
            raise _http_error(403, "MCP allowlist is misconfigured; all MCP URLs are denied.") from None
        if not await _url_allowed(url, rules):
            raise _http_error(
                403, "MCP server URL is not in this server's MCP allowlist (mcp.allowed_urls)."
            )
    key_entries = auth.mcp_urls_for_key(key)
    if key_entries:
        try:
            rules = _parse_rules(tuple(key_entries))
        except ValueError:
            raise _http_error(
                403, "This API key's MCP URL list is misconfigured; all MCP URLs are denied for it."
            ) from None
        if not await _url_allowed(url, rules):
            raise _http_error(403, "MCP server URL is not permitted for this API key.")


def _key_id(key: Optional[str]) -> str:
    return hashlib.sha256((key or "anon").encode("utf8")).hexdigest()[:32]


def _session_key(key: Optional[str], url: str, headers: dict) -> str:
    h = hashlib.sha256(
        json.dumps(headers, sort_keys=True).encode("utf8")
    ).hexdigest()[:16]
    return f"{_key_id(key)}|{url}|{h}"


# ---------------------------------------------------------------- sessions


class _Session:
    """One live MCP session (streamable or legacy-SSE) to one server."""

    def __init__(self, url: str, headers: dict, key: Optional[str] = None):
        self.url = url
        self.headers = headers
        self.key = key
        self.session_id: Optional[str] = None
        self.protocol: Optional[str] = None
        self.transport = "http"  # or "sse"
        self.last_used = time.monotonic()
        self.lock = asyncio.Lock()
        # Legacy SSE state:
        self.sse_resp: Optional[aiohttp.ClientResponse] = None
        self.post_url: Optional[str] = None
        self.server_info: Optional[dict] = None

    async def close(self):
        if self.sse_resp is not None:
            self.sse_resp.close()
            self.sse_resp = None


_sessions: dict = {}


def reset_for_tests():
    for s in _sessions.values():
        if s.sse_resp is not None:
            s.sse_resp.close()
    _sessions.clear()


def _evict_idle(now: float):
    idle = float(_mcp_cfg().session_idle or 600)
    dead = [k for k, s in _sessions.items() if now - s.last_used > idle]
    for k in dead:
        s = _sessions.pop(k)
        asyncio.get_running_loop().create_task(s.close())


def _cap_sessions(per_key: int):
    # Cap live sessions per API key (oldest idle first).
    by_key: dict = {}
    for k, s in _sessions.items():
        by_key.setdefault(k.split("|", 1)[0], []).append((s.last_used, k))
    for entries in by_key.values():
        entries.sort()
        while len(entries) > per_key:
            _, k = entries.pop(0)
            s = _sessions.pop(k, None)
            if s is not None:
                asyncio.get_running_loop().create_task(s.close())


def _get_session(key: Optional[str], url: str, headers: dict) -> _Session:
    now = time.monotonic()
    _evict_idle(now)
    sk = _session_key(key, url, headers)
    s = _sessions.get(sk)
    if s is None:
        s = _Session(url, headers, key)
        _sessions[sk] = s
        _cap_sessions(int(_mcp_cfg().max_servers_per_key or 10))
    s.last_used = now
    return s


# ---------------------------------------------------------------- HTTP plumbing


def _timeout() -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(
        total=float(_mcp_cfg().timeout or 120), connect=10
    )


def _base_headers(s: _Session) -> dict:
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **s.headers,
    }
    if s.session_id:
        h["Mcp-Session-Id"] = s.session_id
    if s.protocol:
        h["MCP-Protocol-Version"] = s.protocol
    return h


async def _post_json(s: _Session, url: str, payload: dict) -> aiohttp.ClientResponse:
    from endpoints.proxy.client import get_session

    # Every POST target is re-checked (ping replies, re-init, derived paths).
    await _enforce_allowlist(url, s.key)
    try:
        return await get_session().request(
            "POST", url,
            json=payload,
            headers=_base_headers(s),
            allow_redirects=False,
            timeout=_timeout(),
        )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        xlogger.debug(f"[mcp] upstream unreachable: {type(e).__name__}: {e}")
        raise McpError(502, "The MCP server is unreachable (connection failed or timed out).") from None


def _rpc_error_message(body: bytes) -> Optional[str]:
    try:
        data = json.loads(body)
    except Exception:
        return None
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        msg = str(err.get("message") or "unknown error")
        return f"MCP error {err.get('code', '')}: {msg[:2000]}"
    return None


async def _read_capped(resp: aiohttp.ClientResponse) -> bytes:
    body = await resp.read()
    if len(body) > _MAX_BODY_BYTES:
        raise McpError(502, "MCP server response too large (8 MB cap).")
    return body


def _parse_sse_event(raw: bytes):
    event, data_lines = "message", []
    for line in raw.decode("utf8", "replace").split("\n"):
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        return event, "\n".join(data_lines)
    return None


async def _sse_events(resp: aiohttp.ClientResponse):
    """Yield (event, data) pairs from an SSE byte stream, with a size cap.
    Accepts LF, CRLF and lone-CR line endings — sse-starlette (fastmcp, and
    most Python MCP servers) frames events with CRLF, so splitting on \\n\\n
    alone never finds a boundary on a real server."""
    buf = b""
    total = 0
    async for chunk in resp.content.iter_any():
        total += len(chunk)
        if total > _MAX_BODY_BYTES:
            raise McpError(502, "MCP server response too large (8 MB cap).")
        buf += chunk
        # A trailing \r may be the first half of a \r\n split across chunks —
        # hold it back until the next chunk arrives.
        hold = b""
        if buf.endswith(b"\r"):
            buf, hold = buf[:-1], b"\r"
        buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n") + hold
        while b"\n\n" in buf:
            raw, buf = buf.split(b"\n\n", 1)
            parsed = _parse_sse_event(raw)
            if parsed:
                yield parsed
    # Stream ended: flush a final event whose terminator included the held \r.
    buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if buf.strip():
        parsed = _parse_sse_event(buf)
        if parsed:
            yield parsed


async def _await_sse_response(resp: aiohttp.ClientResponse, rid: int, s: _Session):
    """Read SSE events until the JSON-RPC response with id==rid arrives.
    Server-initiated pings are answered; other notifications are ignored."""
    async for event, data in _sse_events(resp):
        try:
            msg = json.loads(data)
        except Exception:
            continue
        if not isinstance(msg, dict):
            continue
        if msg.get("id") == rid and ("result" in msg or "error" in msg):
            return msg
        if "method" in msg and "id" in msg and msg.get("method") == "ping":
            # Answer server pings so long-lived streams stay healthy.
            try:
                ping_url = s.post_url if s.transport == "sse" else s.url
                presp = await _post_json(
                    s, ping_url, {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
                )
                presp.release()
            except Exception:
                pass
    raise McpError(502, "MCP server closed the stream before responding.")


# ---------------------------------------------------------------- protocol


async def _initialize(s: _Session):
    """Streamable-HTTP initialize; falls back to legacy HTTP+SSE on 404/405."""
    payload = {
        "jsonrpc": "2.0", "id": next(_ids), "method": "initialize",
        "params": {
            "protocolVersion": PROTOCOL_VERSIONS[0],
            "capabilities": {},
            "clientInfo": _CLIENT_INFO,
        },
    }
    resp = await _post_json(s, s.url, payload)
    if resp.status in (404, 405):
        resp.release()
        await _initialize_legacy_sse(s)
        return
    if resp.status >= 400:
        body = await _read_capped(resp)
        detail = _rpc_error_message(body)
        resp.release()
        if resp.status in (401, 403):
            raise McpError(resp.status, detail or "MCP server rejected the credentials (check the Authorization header).")
        raise McpError(502, detail or f"MCP server rejected initialize (HTTP {resp.status}).")

    sid = resp.headers.get("Mcp-Session-Id")
    ctype = (resp.headers.get("Content-Type") or "").lower()
    msg = None
    if "text/event-stream" in ctype:
        msg = await _await_sse_response(resp, payload["id"], s)
    else:
        body = await _read_capped(resp)
        try:
            msg = json.loads(body)
        except Exception:
            raise McpError(502, "MCP server returned a non-JSON initialize response.") from None
    resp.release()

    if not isinstance(msg, dict) or "error" in msg:
        detail = (msg or {}).get("error", {})
        raise McpError(502, f"MCP initialize failed: {str(detail.get('message') or 'unknown error')[:2000]}")
    result = msg.get("result") or {}
    version = result.get("protocolVersion")
    if version not in PROTOCOL_VERSIONS:
        # Unknown revision — continue with our newest supported one; most
        # servers are tolerant, and tools/list will surface real problems.
        version = PROTOCOL_VERSIONS[0]
    s.protocol = version
    s.session_id = sid
    s.server_info = result.get("serverInfo")
    s.transport = "http"

    # initialized notification (no response expected).
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    nresp = await _post_json(s, s.url, note)
    await _read_capped(nresp)
    nresp.release()


async def _initialize_legacy_sse(s: _Session):
    """2024-11-05 transport: GET SSE stream -> endpoint event -> POST there."""
    from endpoints.proxy.client import get_session

    try:
        resp = await get_session().request(
            "GET", s.url,
            headers={"Accept": "text/event-stream", **s.headers},
            allow_redirects=False, timeout=_timeout(),
        )
    except (aiohttp.ClientError, asyncio.TimeoutError):
        raise McpError(502, "The MCP server is unreachable (connection failed or timed out).") from None
    if resp.status >= 400:
        resp.release()
        raise McpError(502, f"MCP server rejected the SSE connection (HTTP {resp.status}).")
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/event-stream" not in ctype:
        resp.release()
        raise McpError(502, "URL is neither a Streamable HTTP nor a legacy SSE MCP endpoint.")

    endpoint = None
    try:
        async for event, data in _sse_events(resp):
            if event == "endpoint":
                endpoint = urljoin(s.url, data.strip())
                break
    except McpError:
        resp.close()
        raise
    if not endpoint:
        resp.close()
        raise McpError(502, "MCP SSE stream never sent its endpoint event.")
    # The endpoint event is a SERVER-CONTROLLED URL (urljoin can cross hosts) —
    # it must pass the same allowlist before it is stored or POSTed to.
    try:
        await _enforce_allowlist(endpoint, s.key)
    except Exception:
        resp.close()
        raise
    s.sse_resp = resp
    s.post_url = endpoint
    s.transport = "sse"
    s.protocol = "2024-11-05"

    rid = next(_ids)
    payload = {
        "jsonrpc": "2.0", "id": rid, "method": "initialize",
        "params": {
            "protocolVersion": s.protocol,
            "capabilities": {},
            "clientInfo": _CLIENT_INFO,
        },
    }
    presp = await _post_json(s, endpoint, payload)
    await _read_capped(presp)
    presp.release()
    msg = await _await_sse_response(resp, rid, s)
    if "error" in msg:
        raise McpError(502, f"MCP initialize failed: {str(msg['error'].get('message') or 'unknown error')[:2000]}")
    result = msg.get("result") or {}
    s.server_info = result.get("serverInfo")
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    nresp = await _post_json(s, endpoint, note)
    await _read_capped(nresp)
    nresp.release()


async def _rpc(s: _Session, method: str, params: dict, retry_on_404: bool = True):
    """One JSON-RPC request on an initialized session (caller holds s.lock)."""
    rid = next(_ids)
    payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
    url = s.post_url if s.transport == "sse" else s.url
    resp = await _post_json(s, url, payload)

    if resp.status == 404 and s.transport == "http" and s.session_id and retry_on_404:
        # Session expired server-side: re-initialize once and retry.
        resp.release()
        s.session_id = None
        await _initialize(s)
        return await _rpc(s, method, params, retry_on_404=False)

    if resp.status >= 400:
        body = await _read_capped(resp)
        detail = _rpc_error_message(body)
        resp.release()
        if resp.status in (401, 403):
            raise McpError(resp.status, detail or "MCP server rejected the credentials.")
        raise McpError(502, detail or f"MCP server rejected {method} (HTTP {resp.status}).")

    if s.transport == "sse":
        await _read_capped(resp)
        resp.release()
        msg = await _await_sse_response(s.sse_resp, rid, s)
    else:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            msg = await _await_sse_response(resp, rid, s)
        else:
            body = await _read_capped(resp)
            try:
                msg = json.loads(body)
            except Exception:
                raise McpError(502, "MCP server returned a non-JSON response.") from None
        resp.release()

    if not isinstance(msg, dict):
        raise McpError(502, "MCP server returned an invalid response.")
    if "error" in msg:
        err = msg["error"]
        raise McpError(
            502,
            f"MCP error {err.get('code', '')}: {str(err.get('message') or 'unknown error')[:2000]}",
            keep_session=True,
        )
    return msg.get("result") or {}


async def _with_session(key: Optional[str], url: str, headers: dict, fn):
    """Run fn(session) under the per-session lock, initializing on first use.
    A broken legacy stream is discarded and re-initialized once."""
    url = validate_url(url)
    headers = clean_headers(headers)
    # Global boundary + per-key narrowing, before any connection is made.
    await _enforce_allowlist(url, key)
    s = _get_session(key, url, headers)
    async with s.lock:
        try:
            if s.transport == "sse" and (s.sse_resp is None or s.sse_resp.closed):
                await s.close()
                s.session_id = None
                s.post_url = None
            if s.protocol is None:
                await _initialize(s)
            return await fn(s)
        except McpError as e:
            # Drop the session on auth/transport failures so the next call
            # starts clean (a stale SSE stream must not be reused). A
            # protocol-level error (keep_session) leaves the session intact.
            if e.status in (401, 403, 502) and not e.keep_session:
                await s.close()
                s.protocol = None
                s.session_id = None
                s.post_url = None
            raise


# ---------------------------------------------------------------- public API


async def probe(key: Optional[str], url: str, headers: dict) -> dict:
    """Connect + initialize + tools/list in one shot (server add/test flow)."""
    async def run(s: _Session):
        tools = await _list_tools(s)
        return {
            "ok": True,
            "serverInfo": s.server_info,
            "protocolVersion": s.protocol,
            "transport": s.transport,
            "tools": tools,
        }
    return await _with_session(key, url, headers, run)


async def list_tools(key: Optional[str], url: str, headers: dict) -> dict:
    async def run(s: _Session):
        return {"tools": await _list_tools(s)}
    return await _with_session(key, url, headers, run)


async def _list_tools(s: _Session) -> list:
    tools = []
    cursor = None
    for _ in range(_MAX_LIST_PAGES):
        params = {"cursor": cursor} if cursor else {}
        result = await _rpc(s, "tools/list", params)
        page = result.get("tools") or []
        if not isinstance(page, list):
            raise McpError(502, "MCP server returned an invalid tool list.")
        tools.extend(page)
        cursor = result.get("nextCursor")
        if not cursor:
            break
    if len(tools) > 512:
        tools = tools[:512]
    return tools


async def call_tool(key: Optional[str], url: str, headers: dict, name: str, arguments: dict) -> dict:
    if not isinstance(name, str) or not name or len(name) > 256:
        raise _http_error(400, "Tool name is missing or too long.")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise _http_error(400, "Tool arguments must be a JSON object.")

    async def run(s: _Session):
        result = await _rpc(s, "tools/call", {"name": name, "arguments": arguments})
        content = result.get("content")
        if content is None:
            # Some servers return structuredContent only.
            content = [{"type": "text", "text": json.dumps(result.get("structuredContent"), ensure_ascii=False)}]
        if not isinstance(content, list):
            raise McpError(502, "MCP server returned an invalid tool result.")
        return {"content": content, "isError": bool(result.get("isError", False))}
    return await _with_session(key, url, headers, run)