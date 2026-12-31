"""TTS proxy (/v1/audio/speech, /v1/audio/voices) — no GPU/server needed.

Runs a mock faster-qwen3-tts upstream (aiohttp) plus the real proxy router in
a uvicorn thread and verifies: per-key auth gates, defaults (tts-1 / sohee),
voice passthrough, streaming audio, rate limits, input caps, and that the
internal upstream URL NEVER leaks (errors, redirects, headers).

Usage: cd tabbyAPI-Fork && python tests/test_proxy_tts.py
"""

import asyncio
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from contextlib import asynccontextmanager

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import aiohttp
import uvicorn
from aiohttp import web
from fastapi import Depends, FastAPI

import common.auth as auth
import common.key_limits as key_limits
from common.auth import AuthKeys, UserKey
from common.config_models import TtsProxyConfig
from common.networking import add_request_id
from common.tabby_config import config
from endpoints.proxy.client import close_session
from endpoints.proxy.router import setup as proxy_setup


class MockTts:
    """Mock faster-qwen3-tts OpenAI server."""

    def __init__(self):
        self.received = []
        self.received_auth = []
        self.require_key = None
        self.app = web.Application()
        self.app.router.add_post("/v1/audio/speech", self.speech)
        self.runner = None
        self.port = None

    async def start(self):
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def stop(self):
        await self.runner.cleanup()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    async def speech(self, request):
        body = await request.json()
        self.received.append(body)
        auth_header = request.headers.get("Authorization")
        self.received_auth.append(auth_header)
        if self.require_key is not None and auth_header != f"Bearer {self.require_key}":
            return web.json_response({"detail": "Invalid or missing API key"}, status=401)
        text = body.get("input", "")
        if text == "boom400":
            return web.json_response(
                {"detail": f"Voice 'x' not configured. See {self.url}/docs for help."},
                status=400,
            )
        if text == "boom500":
            return web.json_response(
                {"detail": f"Traceback: connect {self.url} failed"}, status=500
            )
        if text == "redirect":
            raise web.HTTPFound(f"{self.url}/elsewhere")
        if body.get("response_format") == "mp3":
            return web.Response(body=b"MP3COMPLETE", content_type="audio/mpeg")
        resp = web.StreamResponse(headers={"Content-Type": "audio/wav"})
        await resp.prepare(request)
        for chunk in (b"RIFF", b"AAAA", b"BBBB"):
            await resp.write(chunk)
            await asyncio.sleep(0.005)
        await resp.write_eof()
        return resp


class TestProxyTts(unittest.IsolatedAsyncioTestCase):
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
                UserKey(key="plain-key", user="plain"),
                UserKey(key="tts-key", user="ttsuser", allow_tts=True),
                UserKey(key="banned-key", user="banned", allow_tts=True, banned=True),
                UserKey(key="rate-key", user="rate", allow_tts=True, rate_per_min=2),
            ],
        )
        key_limits.reset_for_tests()

        self.mock = MockTts()
        await self.mock.start()

        self._old_tts = config.proxy.tts
        config.proxy.tts = TtsProxyConfig(enable=True, base_url=self.mock.url)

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
        config.proxy.tts = self._old_tts
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        key_limits.reset_for_tests()
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _headers(self, key):
        return {"x-api-key": key} if key else {}

    async def _speech(self, key, body):
        return await self.client.post(
            f"{self.base}/v1/audio/speech", json=body, headers=self._headers(key)
        )

    # ------------------------------------------------------------------ auth

    async def test_no_key_rejected(self):
        resp = await self._speech(None, {"input": "hello"})
        self.assertEqual(resp.status, 401)

    async def test_key_without_tts_grant_rejected(self):
        resp = await self._speech("plain-key", {"input": "hello"})
        self.assertEqual(resp.status, 403)

    async def test_banned_key_rejected(self):
        resp = await self._speech("banned-key", {"input": "hello"})
        self.assertEqual(resp.status, 401)

    async def test_granted_key_and_legacy_keys_work(self):
        for key in ("tts-key", "legacy-api", "legacy-admin"):
            resp = await self._speech(key, {"input": "hello"})
            self.assertEqual(resp.status, 200, key)
            await resp.read()

    async def test_hot_grant_revoke_persist(self):
        resp = await self._speech("plain-key", {"input": "hello"})
        self.assertEqual(resp.status, 403)
        self.assertTrue(auth.set_user_key_tts("plain-key", True))
        resp = await self._speech("plain-key", {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        # Persisted: a fresh reload keeps the grant.
        self.assertTrue(auth.reload_auth_keys())
        resp = await self._speech("plain-key", {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        self.assertTrue(auth.set_user_key_tts("plain-key", False))
        resp = await self._speech("plain-key", {"input": "hello"})
        self.assertEqual(resp.status, 403)
        self.assertFalse(auth.set_user_key_tts("missing-key", True))

    async def test_disable_auth_allows_all(self):
        auth.DISABLE_AUTH = True
        resp = await self._speech(None, {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()

    # -------------------------------------------------------------- defaults

    async def test_defaults_filled(self):
        resp = await self._speech("tts-key", {"input": "hello world"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        body = self.mock.received[-1]
        self.assertEqual(body["model"], "tts-1")
        self.assertEqual(body["voice"], "sohee")
        self.assertEqual(body["response_format"], "wav")
        self.assertEqual(body["input"], "hello world")

    async def test_explicit_voice_and_model_passthrough(self):
        resp = await self._speech(
            "tts-key",
            {"input": "hi", "voice": "serena", "model": "tts-1-hd", "response_format": "mp3"},
        )
        self.assertEqual(resp.status, 200)
        data = await resp.read()
        body = self.mock.received[-1]
        self.assertEqual(body["voice"], "serena")
        self.assertEqual(body["model"], "tts-1-hd")
        self.assertEqual(data, b"MP3COMPLETE")
        self.assertEqual(resp.headers["Content-Type"], "audio/mpeg")

    async def test_empty_voice_uses_default(self):
        resp = await self._speech("tts-key", {"input": "hi", "voice": "  "})
        self.assertEqual(resp.status, 200)
        await resp.read()
        self.assertEqual(self.mock.received[-1]["voice"], "sohee")

    async def test_streaming_wav_passthrough(self):
        resp = await self._speech("tts-key", {"input": "stream me"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers["Content-Type"], "audio/wav")
        chunks = [chunk async for chunk in resp.content.iter_chunked(4)]
        self.assertEqual(b"".join(chunks), b"RIFFAAAABBBB")
        self.assertGreater(len(chunks), 1)  # genuinely streamed, not buffered

    async def test_empty_input_rejected(self):
        resp = await self._speech("tts-key", {"input": "   "})
        self.assertEqual(resp.status, 400)
        self.assertEqual(len(self.mock.received), 0)

    async def test_max_input_chars(self):
        config.proxy.tts.max_input_chars = 10
        resp = await self._speech("tts-key", {"input": "x" * 11})
        self.assertEqual(resp.status, 400)
        self.assertEqual(len(self.mock.received), 0)
        resp = await self._speech("tts-key", {"input": "x" * 10})
        self.assertEqual(resp.status, 200)
        await resp.read()

    # ----------------------------------------------------------- rate limits

    async def test_rate_limit_429(self):
        for _ in range(2):
            resp = await self._speech("rate-key", {"input": "hi"})
            self.assertEqual(resp.status, 200)
            await resp.read()
        resp = await self._speech("rate-key", {"input": "hi"})
        self.assertEqual(resp.status, 429)
        self.assertIn("Retry-After", resp.headers)

    # ------------------------------------------------------ URL secrecy / errors

    async def test_upstream_400_detail_redacted(self):
        resp = await self._speech("tts-key", {"input": "boom400"})
        self.assertEqual(resp.status, 400)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertIn("Voice 'x' not configured", text)

    async def test_upstream_500_generic(self):
        resp = await self._speech("tts-key", {"input": "boom500"})
        self.assertEqual(resp.status, 502)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertNotIn("Traceback", text)

    async def test_redirect_not_followed_not_leaked(self):
        resp = await self._speech("tts-key", {"input": "redirect"})
        self.assertEqual(resp.status, 502)
        self.assertNotIn("Location", resp.headers)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertEqual(len(self.mock.received), 1)  # never chased the redirect

    async def test_upstream_down_generic(self):
        await self.mock.stop()
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 502)
        text = await resp.text()
        self.assertNotIn("127.0.0.1", text)
        self.assertNotIn("http://", text)
        self.assertIn("unavailable", text)

    # --------------------------------------------------------- upstream auth

    async def test_upstream_api_key_forwarded(self):
        config.proxy.tts.api_key = "sk-upstream"
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        self.assertEqual(self.mock.received_auth[-1], "Bearer sk-upstream")

    async def test_no_api_key_no_auth_header(self):
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        # No upstream key configured -> no auth header; client key NOT forwarded.
        self.assertIsNone(self.mock.received_auth[-1])

    async def test_upstream_requires_key_missing_401(self):
        self.mock.require_key = "sk-upstream"
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 401)
        text = await resp.text()
        self.assertIn("Invalid or missing API key", text)
        self.assertNotIn("127.0.0.1", text)

    async def test_upstream_requires_key_wrong_401(self):
        self.mock.require_key = "sk-upstream"
        config.proxy.tts.api_key = "sk-wrong"
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 401)
        await resp.read()

    async def test_upstream_requires_key_correct_works(self):
        self.mock.require_key = "sk-upstream"
        config.proxy.tts.api_key = "sk-upstream"
        resp = await self._speech("tts-key", {"input": "hello"})
        self.assertEqual(resp.status, 200)
        await resp.read()
        self.assertEqual(self.mock.received_auth[-1], "Bearer sk-upstream")

    # ---------------------------------------------------------------- voices

    async def test_voices_endpoint(self):
        resp = await self.client.get(
            f"{self.base}/v1/audio/voices", headers=self._headers("tts-key")
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["default_voice"], "sohee")
        self.assertEqual(data["default_model"], "tts-1")
        ids = [v["id"] for v in data["voices"]]
        self.assertEqual(
            set(ids),
            {"sohee", "serena", "vivian", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna"},
        )
        sohee = next(v for v in data["voices"] if v["id"] == "sohee")
        self.assertIn("Korean", sohee["description"])
        self.assertNotIn("127.0.0.1", await resp.text())

    async def test_voices_requires_gate(self):
        resp = await self.client.get(
            f"{self.base}/v1/audio/voices", headers=self._headers("plain-key")
        )
        self.assertEqual(resp.status, 403)

    async def test_custom_voice_list(self):
        config.proxy.tts.voices = ["myclone", "sohee"]
        resp = await self.client.get(
            f"{self.base}/v1/audio/voices", headers=self._headers("tts-key")
        )
        data = await resp.json()
        self.assertEqual([v["id"] for v in data["voices"]], ["myclone", "sohee"])


if __name__ == "__main__":
    unittest.main(verbosity=2)