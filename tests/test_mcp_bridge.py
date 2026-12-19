"""MCP bridge (/v1/web/mcp/*) — no GPU/server needed.

Runs a mock MCP server (aiohttp) implementing Streamable HTTP (JSON and
SSE-framed responses) plus the legacy HTTP+SSE transport, and the real web
router in a uvicorn thread. Verifies: per-key auth gates + hot grant/revoke,
admin exemption, config gate, initialize/session caching, tools/list,
tools/call (text + isError + JSON-RPC errors), session-expiry re-init,
header forwarding, URL validation, redirect refusal, rate limits and
per-key session isolation.

Usage: cd tabbyAPI-Fork && PYTHONPATH=. python tests/test_mcp_bridge.py
"""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
import uuid
from contextlib import asynccontextmanager

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import aiohttp
import uvicorn
from aiohttp import web
from fastapi import Depends, FastAPI

import common.auth as auth
import common.key_limits as key_limits
import common.mcp_client as mcp_client
from common.auth import AuthKeys, UserKey
from common.config_models import McpConfig
from common.networking import add_request_id
from common.tabby_config import config
from endpoints.proxy.client import close_session
from endpoints.web.router import router as web_router

MOCK_KEY = "mock-mcp-key"


class MockMcp:
    """Mock MCP server: streamable /mcp (JSON), /mcp-sse (SSE-framed),
    legacy /sse + /messages. Requires Bearer MOCK_KEY when auth_on."""

    def __init__(self):
        self.sessions = {}          # sid -> True
        self.init_count = 0
        self.calls = []
        self.auth_on = False
        # Real Python MCP servers (fastmcp/sse-starlette) frame SSE with CRLF.
        self.sep = b"\r\n"
        self.sse_queues = {}        # legacy sid -> asyncio.Queue
        self.app = web.Application()
        self.app.router.add_post("/mcp", self.streamable)
        self.app.router.add_post("/mcp-sse", self.streamable_sse)
        self.app.router.add_get("/sse", self.legacy_sse)
        self.app.router.add_post("/messages", self.legacy_message)
        self.app.router.add_post("/redirect", self.redirect)
        self.runner = None
        self.port = None

    async def start(self):
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def stop(self):
        for q in self.sse_queues.values():
            q.put_nowait(None)
        await self.runner.cleanup()

    def url(self, path="/mcp"):
        return f"http://127.0.0.1:{self.port}{path}"

    def _check_auth(self, request):
        if not self.auth_on:
            return None
        if request.headers.get("Authorization") != f"Bearer {MOCK_KEY}":
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized"}},
                status=401,
            )
        return None

    def _handle(self, body, request):
        """Return (response_dict, new_sid|None, http_status)."""
        method = body.get("method")
        rid = body.get("id")
        if method == "initialize":
            self.init_count += 1
            sid = str(uuid.uuid4())
            self.sessions[sid] = True
            return ({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mock-mcp", "version": "0.1"},
                },
            }, sid, 200)
        if method == "notifications/initialized":
            return (None, None, 202)
        # Every other method needs a valid session (when the client sends one).
        sid = request.headers.get("Mcp-Session-Id")
        if sid is not None and sid not in self.sessions:
            return (None, None, 404)
        if method == "tools/list":
            return ({
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [{
                    "name": "echo",
                    "description": "Echo text back",
                    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
                }]},
            }, None, 200)
        if method == "tools/call":
            name = body["params"]["name"]
            args = body["params"].get("arguments") or {}
            self.calls.append((name, args))
            if name != "echo":
                return ({
                    "jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                }, None, 200)
            text = args.get("text", "")
            return ({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "content": [{"type": "text", "text": f"echo: {text}"}],
                    "isError": text == "fail",
                },
            }, None, 200)
        if method == "ping":
            return ({"jsonrpc": "2.0", "id": rid, "result": {}}, None, 200)
        return ({
            "jsonrpc": "2.0", "id": rid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }, None, 200)

    async def streamable(self, request):
        denied = self._check_auth(request)
        if denied:
            return denied
        body = await request.json()
        resp, sid, status = self._handle(body, request)
        if resp is None:
            return web.Response(status=status)
        headers = {"Mcp-Session-Id": sid} if sid else {}
        return web.json_response(resp, status=status, headers=headers)

    async def streamable_sse(self, request):
        denied = self._check_auth(request)
        if denied:
            return denied
        body = await request.json()
        resp, sid, status = self._handle(body, request)
        if resp is None:
            return web.Response(status=status)
        headers = {"Mcp-Session-Id": sid} if sid else {}
        out = web.StreamResponse(status=status, headers={
            "Content-Type": "text/event-stream", **headers,
        })
        await out.prepare(request)
        # A notification first, then the response — clients must skip it.
        s = self.sep
        await out.write(b"event: message" + s + b"data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}" + s + s)
        await out.write(b"event: message" + s + b"data: " + json.dumps(resp).encode() + s + s)
        await out.write_eof()
        return out

    async def legacy_sse(self, request):
        denied = self._check_auth(request)
        if denied:
            return denied
        sid = str(uuid.uuid4())
        q = asyncio.Queue()
        self.sse_queues[sid] = q
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(request)
        s = self.sep
        await out.write(b"event: endpoint" + s + f"data: /messages?sid={sid}".encode() + s + s)
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                await out.write(b"event: message" + s + b"data: " + json.dumps(item).encode() + s + s)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self.sse_queues.pop(sid, None)
        return out

    async def legacy_message(self, request):
        denied = self._check_auth(request)
        if denied:
            return denied
        sid = request.query.get("sid")
        q = self.sse_queues.get(sid)
        if q is None:
            return web.Response(status=404)
        body = await request.json()
        resp, new_sid, status = self._handle(body, request)
        if resp is not None:
            q.put_nowait(resp)
        return web.Response(status=202)

    async def redirect(self, request):
        return web.Response(status=302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})


class TestMcpBridge(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 2.0
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)

        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(
            api_key="legacy-api",
            admin_key="legacy-admin",
            user_keys=[
                UserKey(key="key-a", user="alice", allow_mcp=True),
                UserKey(key="key-b", user="bob", allow_mcp=True),
                UserKey(key="plain-key", user="plain"),
                UserKey(key="rate-key", user="rate", allow_mcp=True, rate_per_min=3),
            ],
        )
        key_limits.reset_for_tests()
        mcp_client.reset_for_tests()

        self.mock = MockMcp()
        await self.mock.start()

        self._old_mcp = config.mcp
        config.mcp = McpConfig(enable=True, timeout=15)
        self._old_web_enable = config.web.enable
        config.web.enable = True

        @asynccontextmanager
        async def lifespan(app):
            yield
            await close_session()

        app = FastAPI(dependencies=[Depends(add_request_id)], lifespan=lifespan)
        app.include_router(web_router)
        self.uvicorn = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        )
        self.thread = threading.Thread(target=self.uvicorn.run, daemon=True)
        self.thread.start()
        while not self.uvicorn.started:
            await asyncio.sleep(0.01)
        self.port = self.uvicorn.servers[0].sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.client = aiohttp.ClientSession()

    async def asyncTearDown(self):
        await self.client.close()
        self.uvicorn.should_exit = True
        self.thread.join(timeout=10)
        await self.mock.stop()
        config.mcp = self._old_mcp
        config.web.enable = self._old_web_enable
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        key_limits.reset_for_tests()
        mcp_client.reset_for_tests()
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _headers(self, key):
        return {"x-api-key": key} if key else {}

    async def _post(self, key, path, body):
        resp = await self.client.post(
            f"{self.base}{path}", json=body, headers=self._headers(key)
        )
        return resp

    async def _status(self, key):
        return await self.client.get(
            f"{self.base}/v1/web/mcp/status", headers=self._headers(key)
        )

    async def _call(self, key, text="hi", url=None):
        return await self._post(key, "/v1/web/mcp/call", {
            "url": url or self.mock.url(),
            "headers": {"Authorization": f"Bearer {MOCK_KEY}"} if self.mock.auth_on else {},
            "name": "echo",
            "arguments": {"text": text},
        })

    # ---------------------------------------------------------------- auth

    async def test_no_key_rejected(self):
        resp = await self._status(None)
        self.assertEqual(resp.status, 401)

    async def test_key_without_grant_rejected(self):
        resp = await self._status("plain-key")
        self.assertEqual(resp.status, 403)

    async def test_hot_grant_revoke(self):
        self.assertTrue(auth.set_user_key_mcp("plain-key", True))
        resp = await self._status("plain-key")
        self.assertEqual(resp.status, 200)
        self.assertTrue(auth.reload_auth_keys())  # persisted to api_tokens.yml
        resp = await self._status("plain-key")
        self.assertEqual(resp.status, 200)
        self.assertTrue(auth.set_user_key_mcp("plain-key", False))
        resp = await self._status("plain-key")
        self.assertEqual(resp.status, 403)

    async def test_legacy_keys_exempt(self):
        for key in ("legacy-api", "legacy-admin"):
            resp = await self._status(key)
            self.assertEqual(resp.status, 200, key)

    async def test_disable_auth_allows_all(self):
        auth.DISABLE_AUTH = True
        resp = await self._status(None)
        self.assertEqual(resp.status, 200)

    async def test_config_gate(self):
        config.mcp = McpConfig(enable=False)
        resp = await self._status("key-a")
        self.assertEqual(resp.status, 404)

    async def test_banned_key_rejected(self):
        auth.set_user_key_banned("key-a", True)
        resp = await self._status("key-a")
        self.assertEqual(resp.status, 401)  # banned keys fail check_api_key

    # ---------------------------------------------------------------- protocol

    async def test_probe_lists_tools(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url(), "headers": {},
        })
        self.assertEqual(resp.status, 200, await resp.text())
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["serverInfo"]["name"], "mock-mcp")
        self.assertEqual(data["transport"], "http")
        self.assertEqual(data["tools"][0]["name"], "echo")
        self.assertEqual(self.mock.init_count, 1)

    async def test_session_cached(self):
        for _ in range(3):
            resp = await self._call("key-a")
            self.assertEqual(resp.status, 200, await resp.text())
            data = await resp.json()
            self.assertEqual(data["content"][0]["text"], "echo: hi")
        self.assertEqual(self.mock.init_count, 1)  # one initialize, reused

    async def test_per_key_session_isolation(self):
        r1 = await self._call("key-a")
        r2 = await self._call("key-b")
        self.assertEqual(r1.status, 200)
        self.assertEqual(r2.status, 200)
        self.assertEqual(self.mock.init_count, 2)  # distinct sessions per key

    async def test_is_error_passthrough(self):
        resp = await self._call("key-a", text="fail")
        data = await resp.json()
        self.assertTrue(data["isError"])
        self.assertEqual(data["content"][0]["text"], "echo: fail")

    async def test_jsonrpc_error_keeps_session(self):
        resp = await self._post("key-a", "/v1/web/mcp/call", {
            "url": self.mock.url(), "headers": {},
            "name": "nope", "arguments": {},
        })
        self.assertEqual(resp.status, 502)
        self.assertIn("Unknown tool", (await resp.json())["detail"])
        # Session must survive a protocol-level error.
        resp = await self._call("key-a")
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.mock.init_count, 1)

    async def test_session_expiry_reinit(self):
        resp = await self._call("key-a")
        self.assertEqual(resp.status, 200)
        self.mock.sessions.clear()  # server forgets the session
        resp = await self._call("key-a", text="again")
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual((await resp.json())["content"][0]["text"], "echo: again")
        self.assertEqual(self.mock.init_count, 2)  # transparent re-init

    async def test_sse_framed_responses(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url("/mcp-sse"), "headers": {},
        })
        self.assertEqual(resp.status, 200, await resp.text())
        data = await resp.json()
        self.assertEqual(data["tools"][0]["name"], "echo")
        resp = await self._call("key-a", url=self.mock.url("/mcp-sse"))
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual((await resp.json())["content"][0]["text"], "echo: hi")

    async def test_lf_framing_still_supported(self):
        self.mock.sep = b"\n"  # non-starlette servers may use plain LF
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url("/mcp-sse"), "headers": {},
        })
        self.assertEqual(resp.status, 200, await resp.text())
        resp = await self._call("key-a", url=self.mock.url("/mcp-sse"))
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual((await resp.json())["content"][0]["text"], "echo: hi")

    async def test_sse_parser_chunk_split_crlf(self):
        # Drive the parser directly with adversarial chunk boundaries: CRLF
        # pairs split across chunks, multi-line data, lone-CR endings, and a
        # final event whose terminator straddles the stream end.
        class FakeContent:
            def __init__(self, chunks):
                self.chunks = chunks

            async def iter_any(self):
                for c in self.chunks:
                    yield c

        class FakeResp:
            def __init__(self, chunks):
                self.content = FakeContent(chunks)

        msg = {"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}
        payload = json.dumps(msg).encode()
        chunks = [
            b"event: message\r", b"\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"n\"}\r\n\r",
            b"\nevent: message\r\ndata: ", payload[:10], payload[10:],
            b"\r\n\r\nevent: message\rdata: multi\rdata: line\r\r",
            b"event: message\r\ndata: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"ok\":true}}\r",
        ]
        events = [e async for e in mcp_client._sse_events(FakeResp(chunks))]
        datas = [d for _, d in events]
        self.assertIn(json.dumps(msg), datas)
        self.assertIn("multi\nline", datas)
        self.assertEqual(len(events), 4)  # notification + response + multiline + final

    async def test_legacy_sse_transport(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url("/sse"), "headers": {},
        })
        self.assertEqual(resp.status, 200, await resp.text())
        data = await resp.json()
        self.assertEqual(data["transport"], "sse")
        self.assertEqual(data["tools"][0]["name"], "echo")
        resp = await self._call("key-a", url=self.mock.url("/sse"))
        self.assertEqual(resp.status, 200, await resp.text())
        self.assertEqual((await resp.json())["content"][0]["text"], "echo: hi")

    async def test_header_forwarding(self):
        self.mock.auth_on = True
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url(), "headers": {},
        })
        self.assertEqual(resp.status, 401)  # no credentials forwarded
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url(),
            "headers": {"Authorization": f"Bearer {MOCK_KEY}"},
        })
        self.assertEqual(resp.status, 200, await resp.text())

    async def test_redirect_not_followed(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": self.mock.url("/redirect"), "headers": {},
        })
        self.assertIn(resp.status, (502, 400))

    async def test_unreachable_server(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": "http://127.0.0.1:1/mcp", "headers": {},
        })
        self.assertEqual(resp.status, 502)
        detail = (await resp.json())["detail"]
        self.assertIn("unreachable", detail)

    # ---------------------------------------------------------------- validation

    async def test_bad_scheme_rejected(self):
        for url in ("ftp://x/mcp", "file:///etc/passwd", "javascript:alert(1)", "not a url"):
            resp = await self._post("key-a", "/v1/web/mcp/test", {"url": url, "headers": {}})
            self.assertEqual(resp.status, 400, url)

    async def test_url_credentials_rejected(self):
        resp = await self._post("key-a", "/v1/web/mcp/test", {
            "url": "http://user:pass@127.0.0.1/mcp", "headers": {},
        })
        self.assertEqual(resp.status, 400)

    async def test_bad_arguments_rejected(self):
        resp = await self._post("key-a", "/v1/web/mcp/call", {
            "url": self.mock.url(), "headers": {}, "name": "echo",
            "arguments": "not an object",
        })
        self.assertIn(resp.status, (400, 422))  # pydantic rejects non-dict args

    # ---------------------------------------------------------------- limits

    async def test_rate_limit(self):
        codes = []
        for _ in range(4):
            resp = await self._status("rate-key")
            codes.append(resp.status)
        self.assertEqual(codes[:3], [200, 200, 200])
        self.assertEqual(codes[3], 429)


if __name__ == "__main__":
    unittest.main()