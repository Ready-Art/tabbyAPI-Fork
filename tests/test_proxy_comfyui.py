"""ComfyUI proxy (/v1/comfyui/*) — no GPU/server needed.

Runs a mock ComfyUI server (aiohttp) plus the real proxy router in a uvicorn
thread and verifies: per-key auth gates, per-key ownership isolation of
history/queue/view/uploads, admin exemption, blocked destructive endpoints,
rate limits, websocket event filtering, and that the internal upstream URL
never leaks.

Usage: cd tabbyAPI-Fork && python tests/test_proxy_comfyui.py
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
from common.auth import AuthKeys, UserKey
from common.config_models import ComfyuiProxyConfig
from common.networking import add_request_id
from common.tabby_config import config
from endpoints.proxy import comfyui
from endpoints.proxy.client import close_session
from endpoints.proxy.router import setup as proxy_setup


class MockComfy:
    """Mock ComfyUI server: global history/queue like the real one."""

    def __init__(self):
        self.history = {}
        self.queue_running = []
        self.queue_pending = []
        self.calls = []
        self.ws_clients = []
        self.app = web.Application()
        self.app.router.add_post("/prompt", self.prompt)
        self.app.router.add_get("/history", self.history_all)
        self.app.router.add_get("/history/{pid}", self.history_one)
        self.app.router.add_get("/queue", self.queue)
        self.app.router.add_get("/view", self.view)
        self.app.router.add_post("/upload/image", self.upload)
        self.app.router.add_get("/system_stats", self.system_stats)
        self.app.router.add_get("/object_info", self.object_info)
        self.app.router.add_get("/object_info/{node}", self.object_info)
        self.app.router.add_get("/models/{folder}", self.models)
        self.app.router.add_get("/userdata", self.userdata)
        self.app.router.add_post("/free", self.free)
        self.app.router.add_get("/ws", self.ws)
        self.runner = None
        self.port = None

    async def start(self):
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def stop(self):
        for ws in list(self.ws_clients):
            await ws.close()
        await self.runner.cleanup()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    async def prompt(self, request):
        body = await request.json()
        self.calls.append(("POST", "/prompt"))
        if body.get("prompt") == "bad":
            return web.json_response(
                {"error": f"invalid graph; docs at {self.url}/docs"}, status=400
            )
        if body.get("prompt") == "boom":
            return web.json_response(
                {"error": f"Traceback: internal {self.url} failed"}, status=500
            )
        pid = str(uuid.uuid4())
        self.history[pid] = {
            "prompt": [1, pid, body.get("prompt", {}), {}, []],
            "outputs": {
                "9": {
                    "images": [
                        {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                    ]
                }
            },
        }
        self.queue_pending.append([len(self.queue_pending) + 1, pid, body.get("prompt", {}), {}, []])
        return web.json_response({"prompt_id": pid, "number": 1})

    async def history_all(self, request):
        self.calls.append(("GET", "/history"))
        return web.json_response(self.history)

    async def history_one(self, request):
        pid = request.match_info["pid"]
        self.calls.append(("GET", f"/history/{pid}"))
        # Real ComfyUI wraps the entry by prompt_id.
        if pid in self.history:
            return web.json_response({pid: self.history[pid]})
        return web.json_response({})

    async def queue(self, request):
        self.calls.append(("GET", "/queue"))
        return web.json_response(
            {"queue_running": self.queue_running, "queue_pending": self.queue_pending}
        )

    async def view(self, request):
        self.calls.append(("GET", "/view", dict(request.query)))
        return web.Response(body=b"PNGBYTES", content_type="image/png")

    async def upload(self, request):
        self.calls.append(("POST", "/upload/image"))
        fields = await request.post()
        image = fields.get("image")
        name = getattr(image, "filename", "uploaded.png") or "uploaded.png"
        return web.json_response({"name": name, "subfolder": "", "type": "input"})

    async def system_stats(self, request):
        self.calls.append(("GET", "/system_stats"))
        return web.json_response({"system": {"python_version": "3.12"}})

    async def object_info(self, request):
        self.calls.append(("GET", request.path))
        return web.json_response({"KSampler": {"input": {}}})

    async def models(self, request):
        self.calls.append(("GET", request.path))
        return web.json_response(["model_a.safetensors"])

    async def userdata(self, request):
        self.calls.append(("GET", "/userdata"))
        return web.json_response(["secret.txt"])

    async def free(self, request):
        self.calls.append(("POST", "/free"))
        return web.json_response({"ok": True})

    async def ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws_clients.append(ws)
        await ws.send_str(json.dumps({"type": "status", "data": {"sid": request.query.get("clientId")}}))
        # Execution events for EVERY prompt — the proxy must filter per key.
        for pid in list(self.history):
            await ws.send_str(json.dumps({"type": "execution_start", "data": {"prompt_id": pid}}))
            await ws.send_str(
                json.dumps(
                    {
                        "type": "executed",
                        "data": {
                            "prompt_id": pid,
                            "node": "9",
                            "output": {"images": [{"filename": f"{pid}.png"}]},
                        },
                    }
                )
            )
        try:
            async for _ in ws:
                pass
        finally:
            self.ws_clients.remove(ws)
        return ws


class TestProxyComfyui(unittest.IsolatedAsyncioTestCase):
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
                UserKey(key="key-a", user="alice", allow_comfyui=True),
                UserKey(key="key-b", user="bob", allow_comfyui=True),
                UserKey(key="plain-key", user="plain"),
                UserKey(key="rate-key", user="rate", allow_comfyui=True, rate_per_min=2),
            ],
        )
        key_limits.reset_for_tests()
        comfyui.reset_for_tests()

        self.mock = MockComfy()
        await self.mock.start()

        self._old_comfyui = config.proxy.comfyui
        config.proxy.comfyui = ComfyuiProxyConfig(enable=True, base_url=self.mock.url)

        @asynccontextmanager
        async def lifespan(app):
            yield
            await close_session()

        app = FastAPI(dependencies=[Depends(add_request_id)], lifespan=lifespan)
        app.include_router(proxy_setup())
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
        config.proxy.comfyui = self._old_comfyui
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        key_limits.reset_for_tests()
        comfyui.reset_for_tests()
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _headers(self, key):
        return {"x-api-key": key} if key else {}

    async def _submit(self, key):
        resp = await self.client.post(
            f"{self.base}/v1/comfyui/prompt",
            json={"prompt": {"3": {"class_type": "KSampler", "inputs": {}}}},
            headers=self._headers(key),
        )
        self.assertEqual(resp.status, 200, await resp.text())
        return (await resp.json())["prompt_id"]

    async def _get(self, key, path):
        return await self.client.get(f"{self.base}{path}", headers=self._headers(key))

    # ------------------------------------------------------------------ auth

    async def test_no_key_rejected(self):
        resp = await self._get(None, "/v1/comfyui/queue")
        self.assertEqual(resp.status, 401)

    async def test_key_without_grant_rejected(self):
        resp = await self._get("plain-key", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 403)

    async def test_hot_grant_revoke(self):
        self.assertTrue(auth.set_user_key_comfyui("plain-key", True))
        resp = await self._get("plain-key", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 200)
        self.assertTrue(auth.reload_auth_keys())  # persisted
        resp = await self._get("plain-key", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 200)
        self.assertTrue(auth.set_user_key_comfyui("plain-key", False))
        resp = await self._get("plain-key", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 403)

    # ------------------------------------------------------------- ownership

    async def test_history_isolation(self):
        pid_a = await self._submit("key-a")
        pid_b = await self._submit("key-b")

        data = await (await self._get("key-a", "/v1/comfyui/history")).json()
        self.assertEqual(set(data), {pid_a})
        data = await (await self._get("key-b", "/v1/comfyui/history")).json()
        self.assertEqual(set(data), {pid_b})
        # Admin sees everything.
        data = await (await self._get("legacy-admin", "/v1/comfyui/history")).json()
        self.assertEqual(set(data), {pid_a, pid_b})

    async def test_history_one_isolation(self):
        pid_a = await self._submit("key-a")
        resp = await self._get("key-b", f"/v1/comfyui/history/{pid_a}")
        self.assertEqual(resp.status, 404)
        resp = await self._get("key-a", f"/v1/comfyui/history/{pid_a}")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertIn(pid_a, data)
        resp = await self._get("legacy-api", f"/v1/comfyui/history/{pid_a}")
        self.assertEqual(resp.status, 200)

    async def test_queue_isolation(self):
        pid_a = await self._submit("key-a")
        pid_b = await self._submit("key-b")
        data = await (await self._get("key-a", "/v1/comfyui/queue")).json()
        self.assertEqual([item[1] for item in data["queue_pending"]], [pid_a])
        data = await (await self._get("legacy-admin", "/v1/comfyui/queue")).json()
        self.assertEqual({item[1] for item in data["queue_pending"]}, {pid_a, pid_b})

    async def test_view_isolation(self):
        pid_a = await self._submit("key-a")
        pid_b = await self._submit("key-b")
        # Before fetching history, even own output is not yet registered.
        resp = await self._get("key-a", f"/v1/comfyui/view?filename={pid_a}.png")
        self.assertEqual(resp.status, 404)
        # Fetching own history registers the output file.
        await (await self._get("key-a", f"/v1/comfyui/history/{pid_a}")).json()
        resp = await self._get("key-a", f"/v1/comfyui/view?filename={pid_a}.png")
        self.assertEqual(resp.status, 200)
        self.assertEqual(await resp.read(), b"PNGBYTES")
        self.assertEqual(resp.headers["Content-Type"], "image/png")
        # Other key's file stays invisible; admin sees it.
        resp = await self._get("key-a", f"/v1/comfyui/view?filename={pid_b}.png")
        self.assertEqual(resp.status, 404)
        resp = await self._get("legacy-admin", f"/v1/comfyui/view?filename={pid_b}.png")
        self.assertEqual(resp.status, 200)
        await resp.read()

    async def test_upload_ownership(self):
        data = aiohttp.FormData()
        data.add_field("image", b"FAKEPNG", filename="mine.png", content_type="image/png")
        resp = await self.client.post(
            f"{self.base}/v1/comfyui/upload/image", data=data, headers=self._headers("key-a")
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["name"], "mine.png")
        resp = await self._get(
            "key-a", "/v1/comfyui/view?filename=mine.png&type=input"
        )
        self.assertEqual(resp.status, 200)
        await resp.read()
        resp = await self._get(
            "key-b", "/v1/comfyui/view?filename=mine.png&type=input"
        )
        self.assertEqual(resp.status, 404)

    # ------------------------------------------------- blocked / passthrough

    async def test_destructive_endpoints_not_proxied(self):
        for method, path in (
            ("POST", "/v1/comfyui/free"),
            ("POST", "/v1/comfyui/interrupt"),
            ("POST", "/v1/comfyui/queue"),
            ("POST", "/v1/comfyui/history"),
            ("GET", "/v1/comfyui/userdata"),
            ("GET", "/v1/comfyui/"),
        ):
            resp = await self.client.request(
                method, f"{self.base}{path}", headers=self._headers("legacy-admin"), json={}
            )
            self.assertIn(resp.status, (404, 405), f"{method} {path} -> {resp.status}")
            await resp.read()
        self.assertNotIn(("POST", "/free"), self.mock.calls)
        self.assertNotIn(("GET", "/userdata"), self.mock.calls)

    async def test_info_passthrough(self):
        for path in ("/v1/comfyui/system_stats", "/v1/comfyui/object_info", "/v1/comfyui/models/checkpoints"):
            resp = await self._get("key-a", path)
            self.assertEqual(resp.status, 200, path)
            await resp.read()

    async def test_path_params_cannot_escape(self):
        # Encoded traversal in a path param must never reach another endpoint
        # (either the router rejects it or it stays inside /models/{folder}).
        resp = await self._get("legacy-admin", "/v1/comfyui/models/..%2F..%2Fuserdata")
        self.assertIn(resp.status, (200, 404))
        await resp.read()
        self.assertNotIn(("GET", "/userdata"), self.mock.calls)

    async def test_prompt_requires_graph(self):
        resp = await self.client.post(
            f"{self.base}/v1/comfyui/prompt", json={"nope": 1}, headers=self._headers("key-a")
        )
        self.assertEqual(resp.status, 400)

    # ----------------------------------------------------------- rate limits

    async def test_rate_limit_429(self):
        for _ in range(2):
            resp = await self._get("rate-key", "/v1/comfyui/queue")
            self.assertEqual(resp.status, 200)
        resp = await self._get("rate-key", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 429)
        self.assertIn("Retry-After", resp.headers)

    # ------------------------------------------------------ URL secrecy / errors

    async def test_upstream_down_generic(self):
        await self.mock.stop()
        resp = await self._get("key-a", "/v1/comfyui/queue")
        self.assertEqual(resp.status, 502)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)

    async def test_upstream_error_redacted(self):
        resp = await self.client.post(
            f"{self.base}/v1/comfyui/prompt",
            json={"prompt": "bad"},
            headers=self._headers("key-a"),
        )
        self.assertEqual(resp.status, 400)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertIn("invalid graph", text)

    async def test_upstream_500_generic(self):
        resp = await self.client.post(
            f"{self.base}/v1/comfyui/prompt",
            json={"prompt": "boom"},
            headers=self._headers("key-a"),
        )
        self.assertEqual(resp.status, 502)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertNotIn("Traceback", text)

    # ------------------------------------------------------------- websocket

    async def test_ws_filters_other_keys_events(self):
        pid_a = await self._submit("key-a")
        pid_b = await self._submit("key-b")
        async with self.client.ws_connect(
            f"{self.base}/v1/comfyui/ws?api_key=key-a&clientId=c1"
        ) as ws:
            received = []
            try:
                while True:
                    msg = await asyncio.wait_for(ws.receive(), timeout=2)
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        received.append(json.loads(msg.data))
                        if len(received) >= 3:  # status + own start + own executed
                            break
            except asyncio.TimeoutError:
                pass
        types = [m["type"] for m in received]
        self.assertIn("status", types)
        pids = {
            m["data"]["prompt_id"]
            for m in received
            if isinstance(m.get("data"), dict) and "prompt_id" in m["data"]
        }
        self.assertEqual(pids, {pid_a})

    async def test_ws_admin_sees_all(self):
        pid_a = await self._submit("key-a")
        pid_b = await self._submit("key-b")
        async with self.client.ws_connect(
            f"{self.base}/v1/comfyui/ws?api_key=legacy-admin"
        ) as ws:
            received = []
            try:
                while True:
                    msg = await asyncio.wait_for(ws.receive(), timeout=2)
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        received.append(json.loads(msg.data))
                        if len(received) >= 5:
                            break
            except asyncio.TimeoutError:
                pass
        pids = {
            m["data"]["prompt_id"]
            for m in received
            if isinstance(m.get("data"), dict) and "prompt_id" in m["data"]
        }
        self.assertEqual(pids, {pid_a, pid_b})

    async def test_ws_bad_key_closed(self):
        ws = await self.client.ws_connect(f"{self.base}/v1/comfyui/ws?api_key=nope")
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(ws.close_code, 4401)
        await ws.close()

    async def test_ws_no_grant_closed(self):
        ws = await self.client.ws_connect(f"{self.base}/v1/comfyui/ws?api_key=plain-key")
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)
        self.assertEqual(ws.close_code, 4403)
        await ws.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)