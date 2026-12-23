"""CPU-only tests for the built-in BeaverNet agent (common/beavernet.py).

Runs a mock BeaverNet WebSocket server (aiohttp) plus a stub ASGI app and
exercises the agent protocol end to end: handshake, request/response framing,
streaming, size limits, cancel, drain, close codes and model registration.
No GPU, no torch, no model load — safe to run while the rig is serving.

Run:  venv/bin/python -m unittest tests.test_beavernet_agent -v
"""

import asyncio
import json
import os
import tempfile
import unittest

import aiohttp
from aiohttp import web

import common.auth as auth
from common.beavernet import ALLOWED_PATHS, SUBPROTOCOL, BeaverNetAgent
from common.config_models import BeavernetConfig
from common.tabby_config import config

WELCOME = {
    "t": "welcome",
    "upstream": {"id": "up-1", "name": "Test Upstream", "label": None},
    "created": True,
    "features": [],
    "limits": {"max_in": 131072, "max_frame": 1048576, "max_inflight": 8},
    "latest_agent": "1.2.0",
}


# ---------------------------------------------------------------------------
# Stub ASGI app (stands in for the tabby FastAPI app)
# ---------------------------------------------------------------------------


async def send_json(send, obj, status=200):
    payload = json.dumps(obj).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class StubApp:
    def __init__(self):
        self.calls = []
        self.routes = {}
        self.events = {}

    def event(self, name):
        if name not in self.events:
            self.events[name] = asyncio.Event()
        return self.events[name]

    async def __call__(self, scope, receive, send):
        msg = await receive()
        body = msg.get("body", b"")
        headers = {k.decode(): v.decode() for k, v in scope["headers"]}
        self.calls.append(
            {"method": scope["method"], "path": scope["path"], "headers": headers, "body": body}
        )
        handler = self.routes.get(scope["path"], self.default)
        await handler(scope, body, receive, send)

    async def default(self, scope, body, receive, send):
        await send_json(send, {"echo": body.decode(errors="replace"), "path": scope["path"]})


# ---------------------------------------------------------------------------
# Mock BeaverNet server
# ---------------------------------------------------------------------------


async def send_request(ws, rid, method, path, body=b"", headers=None, frame_size=300 * 1024):
    await ws.send_str(
        json.dumps(
            {
                "t": "request",
                "id": rid,
                "method": method,
                "path": path,
                "headers": headers or {"content-type": "application/json"},
            }
        )
    )
    prefix = bytes([len(rid)]) + rid.encode()
    for i in range(0, len(body), frame_size):
        await ws.send_bytes(prefix + body[i : i + frame_size])
    await ws.send_str(json.dumps({"t": "body_end", "id": rid}))


async def collect_response(ws, rid, timeout=10):
    """Read frames until end/error for rid. Returns (head, body, error, frame_sizes)."""
    head = None
    error = None
    body = bytearray()
    frames = []
    while True:
        msg = await asyncio.wait_for(ws.receive(), timeout)
        if msg.type == aiohttp.WSMsgType.TEXT:
            data = json.loads(msg.data)
            if data.get("id") != rid:
                continue
            if data["t"] == "head":
                head = data
            elif data["t"] == "end":
                break
            elif data["t"] == "error":
                error = data
                break
        elif msg.type == aiohttp.WSMsgType.BINARY:
            length = msg.data[0]
            frame_id = msg.data[1 : 1 + length].decode()
            if frame_id == rid:
                body.extend(msg.data[1 + length :])
                frames.append(len(msg.data))
        elif msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.ERROR,
        ):
            break
    return head, bytes(body), error, frames


async def idle_scenario(ws, hello, request, index):
    async for _ in ws:
        pass


class MockBeaverNet:
    def __init__(self, scenario=None):
        self.scenario = scenario or idle_scenario
        self.hellos = []
        self.rest_calls = []
        self.upstreams_response = {"data": [{"id": "up-1", "models": []}]}
        self.connected = asyncio.Event()
        self.runner = None
        self.port = None

    @property
    def ws_url(self):
        return f"ws://127.0.0.1:{self.port}/v1/agent"

    async def start(self):
        app = web.Application()
        app.router.add_get("/v1/agent", self._ws_handler)
        app.router.add_get("/v1/upstreams", self._rest_upstreams)
        app.router.add_post("/v1/upstreams/{uid}/models", self._rest_select)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = self.runner.addresses[0][1]

    async def stop(self):
        if self.runner:
            await self.runner.cleanup()

    async def _rest_upstreams(self, request):
        self.rest_calls.append(("GET", "/v1/upstreams", None))
        return web.json_response(self.upstreams_response)

    async def _rest_select(self, request):
        payload = await request.json()
        self.rest_calls.append(("POST", request.path, payload))
        return web.json_response({"id": "model-1", "model": payload.get("model")}, status=201)

    async def _ws_handler(self, request):
        ws = web.WebSocketResponse(protocols=(SUBPROTOCOL,), compress=True)
        await ws.prepare(request)
        index = len(self.hellos)
        msg = await asyncio.wait_for(ws.receive(), 5)
        hello = json.loads(msg.data)
        self.hellos.append(hello)
        self.connected.set()
        await ws.send_str(json.dumps(WELCOME))
        try:
            await asyncio.wait_for(self.scenario(ws, hello, request, index), 30)
        except (asyncio.TimeoutError, ConnectionError):
            pass
        finally:
            if not ws.closed:
                try:
                    await ws.close()
                except (ConnectionError, RuntimeError):
                    pass
        return ws


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class BeaverNetAgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.stub = StubApp()
        self.server = MockBeaverNet()
        await self.server.start()
        config.beavernet = BeavernetConfig(
            enable=True,
            api_key="bn-test-key",
            url=self.server.ws_url,
            auto_register=False,
        )
        self.agent = BeaverNetAgent(self.stub, "127.0.0.1", 5000)
        self.task = None
        self._old_auth = (auth.AUTH_KEYS, auth.DISABLE_AUTH)

    async def asyncTearDown(self):
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        await self.server.stop()
        auth.AUTH_KEYS, auth.DISABLE_AUTH = self._old_auth
        config.beavernet = BeavernetConfig()
        config.network.disable_text_completion = False
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def start_agent(self):
        self.task = asyncio.create_task(self.agent.run())

    async def wait_connected(self, count=1, timeout=5):
        async def _wait():
            while len(self.server.hellos) < count:
                await asyncio.sleep(0.02)

        await asyncio.wait_for(_wait(), timeout)

    # -- handshake ----------------------------------------------------------

    async def test_handshake_hello_fields_and_state(self):
        self.start_agent()
        await self.wait_connected()
        hello = self.server.hellos[0]
        self.assertEqual(hello["t"], "hello")
        self.assertEqual(hello["key"], "bn-test-key")
        self.assertIsNone(hello["upstream"])
        self.assertFalse(hello["new"])
        self.assertRegex(hello["device"], r"^[0-9a-f]{64}$")
        self.assertEqual(hello["paths"], ALLOWED_PATHS)
        self.assertEqual(hello["max_inflight"], 8)
        self.assertEqual(hello["agent"]["name"], "tabbyAPI-Fork")
        # state file persists the upstream id from welcome
        await asyncio.sleep(0.1)
        with open("beavernet_state.json") as f:
            state = json.load(f)
        self.assertEqual(state["upstream_id"], "up-1")

    async def test_models_request_roundtrip(self):
        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "GET", "/v1/models")
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(error)
            self.assertEqual(head["status"], 200)
            self.assertEqual(head["headers"]["content-type"], "application/json")
            self.assertEqual(json.loads(body)["path"], "/v1/models")
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))
        self.assertEqual(self.stub.calls[0]["method"], "GET")

    # -- request/response bodies ---------------------------------------------

    async def test_non_stream_post_echo(self):
        payload = json.dumps({"model": "m", "prompt": "hello", "max_tokens": 8}).encode()

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "POST", "/v1/completions", payload)
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(error)
            self.assertEqual(head["status"], 200)
            self.assertEqual(json.loads(body)["echo"], payload.decode())
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))
        self.assertEqual(self.stub.calls[0]["body"], payload)

    async def test_streaming_chunks_arrive_incrementally(self):
        chunks = [f"data: {{\"n\": {i}}}\n\n".encode() for i in range(6)]

        async def sse_handler(scope, body, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            for chunk in chunks:
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await asyncio.sleep(0.03)
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

        self.stub.routes["/v1/chat/completions"] = sse_handler

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "POST", "/v1/chat/completions", b"{}")
            head, body, error, frames = await collect_response(ws, "r1")
            self.assertIsNone(error)
            self.assertEqual(head["headers"]["content-type"], "text/event-stream")
            self.assertEqual(body, b"".join(chunks) + b"data: [DONE]\n\n")
            # streamed, not buffered into one frame
            self.assertGreaterEqual(len(frames), 4)
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.6)
        self.assertTrue(getattr(self.server, "scenario_done", False))

    async def test_large_response_split_under_128kb(self):
        big = b"x" * (300 * 1024)

        async def big_handler(scope, body, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/octet-stream")],
                }
            )
            await send({"type": "http.response.body", "body": big})

        self.stub.routes["/v1/models"] = big_handler

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "GET", "/v1/models")
            head, body, error, frames = await collect_response(ws, "r1")
            self.assertIsNone(error)
            self.assertEqual(body, big)
            self.assertGreater(len(frames), 1)
            for size in frames:
                self.assertLessEqual(size, 64 * 1024 + 64)  # payload + id prefix
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.5)
        self.assertTrue(getattr(self.server, "scenario_done", False))

    async def test_large_request_reassembled(self):
        big = json.dumps({"prompt": "y" * (300 * 1024)}).encode()

        async def scenario(ws, hello, request, index):
            # 3 frames of ~100 KB each (server may send up to 1 MB per frame)
            await send_request(ws, "r1", "POST", "/v1/completions", big, frame_size=100 * 1024)
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(error)
            self.assertEqual(json.loads(body)["echo"], big.decode())
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.5)
        self.assertTrue(getattr(self.server, "scenario_done", False))
        self.assertEqual(self.stub.calls[0]["body"], big)

    # -- cancel / errors ------------------------------------------------------

    async def test_cancel_aborts_generation(self):
        async def slow_handler(scope, body, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            await send({"type": "http.response.body", "body": b"data: first\n\n", "more_body": True})
            try:
                while True:
                    msg = await receive()
                    if msg["type"] == "http.disconnect":
                        self.stub.event("disconnected").set()
                        return
                    await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                self.stub.event("disconnected").set()
                raise

        self.stub.routes["/v1/chat/completions"] = slow_handler

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "POST", "/v1/chat/completions", b"{}")
            # wait for the first body frame, then cancel
            while True:
                msg = await asyncio.wait_for(ws.receive(), 5)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    break
            await ws.send_str(json.dumps({"t": "cancel", "id": "r1"}))
            # nothing more may arrive for r1
            quiet = True
            try:
                while True:
                    msg = await asyncio.wait_for(ws.receive(), 0.3)
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("id") == "r1":
                            quiet = False
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        if msg.data[1 : 1 + msg.data[0]].decode() == "r1":
                            quiet = False
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                    ):
                        break
            except asyncio.TimeoutError:
                pass
            self.assertTrue(quiet)
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.wait_for(self.stub.event("disconnected").wait(), 5)
        await asyncio.sleep(0.6)
        self.assertTrue(getattr(self.server, "scenario_done", False))

    async def test_asgi_receive_signals_disconnect(self):
        """Direct check of the mechanism tabby's DisconnectHandler relies on."""
        seen = []

        async def app(scope, receive, send):
            await receive()  # request body
            await send({"type": "http.response.start", "status": 200, "headers": []})
            msg = await receive()
            seen.append(msg["type"])

        disconnect = asyncio.Event()
        heads = []

        async def on_head(status, ct):
            heads.append(status)

        async def on_body(chunk):
            pass

        async def on_end():
            pass

        self.agent.app = app
        task = asyncio.create_task(
            self.agent._call_asgi("GET", "/v1/models", {}, b"", disconnect, on_head, on_body, on_end)
        )
        await asyncio.sleep(0.05)
        disconnect.set()
        await asyncio.wait_for(task, 2)
        self.assertEqual(seen, ["http.disconnect"])
        self.assertEqual(heads, [200])

    async def test_call_asgi_marks_current_source(self):
        """model.py keys the BeaverNet reprocess cap off current_source,
        set only for the duration of an in-process ASGI call."""
        seen = []

        async def app(scope, receive, send):
            seen.append(auth.current_source.get())
            await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}", "more_body": False})

        async def on_head(status, ct):
            pass

        async def on_body(chunk):
            pass

        async def on_end():
            pass

        self.agent.app = app
        await self.agent._call_asgi(
            "GET", "/v1/models", {}, b"", asyncio.Event(), on_head, on_body, on_end)
        self.assertEqual(seen, ["beavernet"])
        self.assertIsNone(auth.current_source.get())

    async def test_refused_path(self):
        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "GET", "/v1/admin/nope")
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(head)
            self.assertEqual(error["kind"], "refused")
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))

    async def test_local_error_kind(self):
        async def broken_handler(scope, body, receive, send):
            raise RuntimeError("boom")

        self.stub.routes["/v1/models"] = broken_handler

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "GET", "/v1/models")
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(head)
            self.assertEqual(error["kind"], "local")
            self.assertIn("boom", error["message"])
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))

    # -- connection lifecycle ---------------------------------------------------

    async def test_close_4001_stops_agent(self):
        async def scenario(ws, hello, request, index):
            await ws.close(code=4001, message=b"bad key")

        self.server.scenario = scenario
        self.start_agent()
        await asyncio.wait_for(self.task, 5)  # run() returns -> task done
        self.assertTrue(self.task.done())

    async def test_close_4006_stops_agent(self):
        async def scenario(ws, hello, request, index):
            await ws.close(code=4006, message=b"other machine")

        self.server.scenario = scenario
        self.start_agent()
        await asyncio.wait_for(self.task, 5)
        self.assertTrue(self.task.done())

    async def test_reconnect_after_abrupt_close(self):
        async def scenario(ws, hello, request, index):
            if index == 0:
                request.transport.abort()  # no close frame
            else:
                self.stub.event("reconnected").set()
                async for _ in ws:
                    pass

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.wait_for(self.stub.event("reconnected").wait(), 6)
        # reattach uses the saved upstream id
        self.assertEqual(self.server.hellos[1]["upstream"], "up-1")
        # device id is stable across reconnects
        self.assertEqual(self.server.hellos[0]["device"], self.server.hellos[1]["device"])

    async def test_drain_finishes_inflight_then_reconnects(self):
        chunks = [f"data: {i}\n\n".encode() for i in range(8)]

        async def sse_handler(scope, body, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            for chunk in chunks:
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await asyncio.sleep(0.03)
            await send({"type": "http.response.body", "body": b""})

        self.stub.routes["/v1/chat/completions"] = sse_handler

        async def scenario(ws, hello, request, index):
            if index == 0:
                await send_request(ws, "r1", "POST", "/v1/chat/completions", b"{}")
                # first body frame, then drain mid-stream
                first = b""
                while True:
                    msg = await asyncio.wait_for(ws.receive(), 5)
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        length = msg.data[0]
                        first = msg.data[1 + length :]
                        break
                await ws.send_str(json.dumps({"t": "drain"}))
                head, body, error, _ = await collect_response(ws, "r1")
                self.assertIsNone(error)
                self.assertEqual(first + body, b"".join(chunks))
                # agent must close the old connection with 1001 after finishing
                async for msg in ws:
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                    ):
                        break
                self.assertEqual(ws.close_code, 1001)
                self.stub.event("drain_done").set()
            else:
                self.stub.event("new_conn").set()
                # ids restart at r1 on the new connection; wait until the old
                # connection's r1 has finished, then reuse the id — it must
                # still be served (regression: old-task cleanup polluting the
                # new connection's finished-id set)
                await asyncio.sleep(0.5)
                await send_request(ws, "r1", "GET", "/v1/models")
                head, body, error, _ = await collect_response(ws, "r1")
                self.assertIsNone(error)
                self.assertEqual(head["status"], 200)
                self.stub.event("new_id_served").set()
                async for _ in ws:
                    pass

        self.server.scenario = scenario
        self.start_agent()
        await asyncio.wait_for(self.stub.event("new_conn").wait(), 6)
        await asyncio.wait_for(self.stub.event("drain_done").wait(), 6)
        await asyncio.wait_for(self.stub.event("new_id_served").wait(), 6)
        self.assertEqual(len(self.server.hellos), 2)
        self.assertEqual(self.server.hellos[1]["upstream"], "up-1")

    # -- auth + registration ------------------------------------------------------

    async def test_local_api_key_injected(self):
        auth.AUTH_KEYS = auth.AuthKeys(api_key="local-api", admin_key="local-admin")
        auth.DISABLE_AUTH = False

        async def scenario(ws, hello, request, index):
            await send_request(ws, "r1", "GET", "/v1/models")
            await collect_response(ws, "r1")
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))
        self.assertEqual(self.stub.calls[0]["headers"].get("x-api-key"), "local-api")
        # origin marker for tabby's request summary log
        self.assertEqual(self.stub.calls[0]["headers"].get("x-tabby-source"), "beavernet")

    async def test_disable_text_completion_drops_path_and_refuses(self):
        config.network.disable_text_completion = True

        async def scenario(ws, hello, request, index):
            self.assertNotIn("POST /v1/completions", hello["paths"])
            self.assertIn("POST /v1/chat/completions", hello["paths"])
            # even if sent, the agent refuses it before touching the app
            await send_request(ws, "r1", "POST", "/v1/completions", b"{}")
            head, body, error, _ = await collect_response(ws, "r1")
            self.assertIsNone(head)
            self.assertEqual(error["kind"], "refused")
            self.server.scenario_done = True

        self.server.scenario = scenario
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.3)
        self.assertTrue(getattr(self.server, "scenario_done", False))
        self.assertEqual(self.stub.calls, [])

    async def test_auto_register_selects_loaded_model_unlisted(self):
        config.beavernet = BeavernetConfig(
            enable=True,
            api_key="bn-test-key",
            url=self.server.ws_url,
            auto_register=True,
            listed=False,
        )

        async def model_handler(scope, body, receive, send):
            await send_json(send, {"id": "test-model", "parameters": {"max_seq_len": 4096}})

        self.stub.routes["/v1/model"] = model_handler

        async def scenario(ws, hello, request, index):
            async for _ in ws:
                pass

        self.server.scenario = scenario
        self.agent = BeaverNetAgent(self.stub, "127.0.0.1", 5000)
        self.start_agent()
        await self.wait_connected()

        async def _registered():
            while not any(c[0] == "POST" for c in self.server.rest_calls):
                await asyncio.sleep(0.02)

        await asyncio.wait_for(_registered(), 5)
        post = next(c for c in self.server.rest_calls if c[0] == "POST")
        self.assertEqual(post[1], "/v1/upstreams/up-1/models")
        self.assertEqual(post[2], {"model": "test-model", "listed": False})

    async def test_auto_register_skips_already_selected(self):
        config.beavernet = BeavernetConfig(
            enable=True,
            api_key="bn-test-key",
            url=self.server.ws_url,
            auto_register=True,
        )
        self.server.upstreams_response = {
            "data": [{"id": "up-1", "models": [{"id": "m1", "model": "test-model", "listed": True}]}]
        }

        async def model_handler(scope, body, receive, send):
            await send_json(send, {"id": "test-model"})

        self.stub.routes["/v1/model"] = model_handler

        async def scenario(ws, hello, request, index):
            async for _ in ws:
                pass

        self.server.scenario = scenario
        self.agent = BeaverNetAgent(self.stub, "127.0.0.1", 5000)
        self.start_agent()
        await self.wait_connected()
        await asyncio.sleep(0.5)
        self.assertFalse(any(c[0] == "POST" for c in self.server.rest_calls))


if __name__ == "__main__":
    unittest.main()
