"""Vision tower gating/limits/logging unit tests (no GPU/server).

Covers: concurrency caps (per-key + server), rolling-window image rate limits
(per-key + server, Retry-After), release on exception, anonymous bucket,
per-key allow_vision gating + hot grant, and the per-user vision stats kind.

Usage: cd tabbyAPI-Fork && python tests/test_vision.py
"""

import asyncio
import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

import common.auth as auth
import common.vision_limiter as lim
import common.embedding_stats as stats
from common.tabby_config import config


def run(coro):
    return asyncio.run(coro)


class TestVisionConcurrency(unittest.TestCase):
    def setUp(self):
        self._old = (config.vision.vision_max_concurrent,
                     config.vision.vision_max_concurrent_per_key,
                     config.vision.vision_rate_limit,
                     config.vision.vision_rate_limit_per_key)
        self._old_key = auth.current_api_key.get()
        config.vision.vision_max_concurrent = 0
        config.vision.vision_max_concurrent_per_key = 0
        config.vision.vision_rate_limit = 0
        config.vision.vision_rate_limit_per_key = 0
        lim._inflight_total = 0
        lim._inflight_per_key.clear()
        lim._rate_total.clear()
        lim._rate_per_key.clear()

    def tearDown(self):
        (config.vision.vision_max_concurrent,
         config.vision.vision_max_concurrent_per_key,
         config.vision.vision_rate_limit,
         config.vision.vision_rate_limit_per_key) = self._old
        auth.current_api_key.set(self._old_key)
        lim._inflight_total = 0
        lim._inflight_per_key.clear()
        lim._rate_total.clear()
        lim._rate_per_key.clear()

    def test_unlimited_default(self):
        async def go():
            async with lim.vision_slot(3):
                async with lim.vision_slot(2):
                    self.assertEqual(lim.vision_inflight()["total"], 2)
        run(go())
        self.assertEqual(lim.vision_inflight()["total"], 0)

    def test_per_key_concurrency_cap(self):
        config.vision.vision_max_concurrent_per_key = 1
        auth.current_api_key.set("key-a")

        async def go():
            async with lim.vision_slot(1):
                try:
                    async with lim.vision_slot(1):
                        self.fail("expected 429")
                except HTTPException as exc:
                    self.assertEqual(exc.status_code, 429)
                auth.current_api_key.set("key-b")
                async with lim.vision_slot(1):
                    self.assertEqual(lim.vision_inflight()["per_key"]["key-b"], 1)
        run(go())
        self.assertEqual(lim.vision_inflight()["total"], 0)

    def test_server_concurrency_cap(self):
        config.vision.vision_max_concurrent = 1

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.vision_slot(1):
                auth.current_api_key.set("key-b")
                try:
                    async with lim.vision_slot(1):
                        self.fail("expected 429")
                except HTTPException as exc:
                    self.assertEqual(exc.status_code, 429)
        run(go())

    def test_release_on_exception(self):
        config.vision.vision_max_concurrent_per_key = 1
        auth.current_api_key.set("key-a")

        async def go():
            try:
                async with lim.vision_slot(1):
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            async with lim.vision_slot(1):
                self.assertEqual(lim.vision_inflight()["total"], 1)
        run(go())
        self.assertEqual(lim.vision_inflight()["total"], 0)

    def test_rate_limit_server(self):
        config.vision.vision_rate_limit = 3
        config.vision.vision_rate_window = 60
        auth.current_api_key.set("key-a")

        async def go():
            async with lim.vision_slot(2):
                pass
            # 2 images used; 2 more would exceed 3 -> 429 with Retry-After
            try:
                async with lim.vision_slot(2):
                    self.fail("expected 429")
            except HTTPException as exc:
                self.assertEqual(exc.status_code, 429)
                self.assertTrue(int(exc.headers["Retry-After"]) >= 1)
            # 1 more fits (2+1=3)
            async with lim.vision_slot(1):
                pass
        run(go())

    def test_rate_limit_per_key(self):
        config.vision.vision_rate_limit_per_key = 2
        config.vision.vision_rate_window = 60

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.vision_slot(2):
                pass
            try:
                async with lim.vision_slot(1):
                    self.fail("expected 429")
            except HTTPException as exc:
                self.assertEqual(exc.status_code, 429)
            # different key has its own bucket
            auth.current_api_key.set("key-b")
            async with lim.vision_slot(2):
                pass
        run(go())

    def test_rate_window_expiry(self):
        config.vision.vision_rate_limit = 2
        config.vision.vision_rate_window = 60
        auth.current_api_key.set("key-a")
        # seed timestamps already outside the window -> pruned, admitted
        old = time.monotonic() - 120
        lim._rate_total.extend([old, old])

        async def go():
            async with lim.vision_slot(2):
                pass
        run(go())
        self.assertEqual(len(lim._rate_total), 2)  # old pruned, 2 new


class TestVisionAuth(unittest.TestCase):
    def setUp(self):
        # Isolate persistence: hot grant/revoke calls _persist_keys() which writes
        # api_tokens.yml in the CWD -- run in a temp dir so the real key file is
        # never touched (mirrors tests/test_multi_api_keys.py).
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_auth = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = auth.AuthKeys(
            api_key="legacy-api", admin_key="legacy-admin",
            user_keys=[auth.UserKey(key="uk1", user="alice", allow_vision=False)])

    def tearDown(self):
        auth.AUTH_KEYS = self._old_auth
        auth.DISABLE_AUTH = self._old_disable
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def test_legacy_keys_allowed(self):
        self.assertTrue(auth.vision_allowed_for_key("legacy-api"))
        self.assertTrue(auth.vision_allowed_for_key("legacy-admin"))

    def test_user_key_denied_by_default(self):
        self.assertFalse(auth.vision_allowed_for_key("uk1"))

    def test_hot_grant_and_revoke(self):
        self.assertTrue(auth.set_user_key_vision("uk1", True))
        self.assertTrue(auth.vision_allowed_for_key("uk1"))
        self.assertTrue(auth.set_user_key_vision("uk1", False))
        self.assertFalse(auth.vision_allowed_for_key("uk1"))

    def test_banned_key_denied(self):
        auth.set_user_key_vision("uk1", True)
        auth.AUTH_KEYS.user_keys[0].banned = True
        self.assertFalse(auth.vision_allowed_for_key("uk1"))

    def test_unknown_key_denied(self):
        self.assertFalse(auth.vision_allowed_for_key("nope"))

    def test_auth_disabled_allows_all(self):
        auth.DISABLE_AUTH = True
        self.assertTrue(auth.vision_allowed_for_key("anything"))


class TestVisionStats(unittest.TestCase):
    def setUp(self):
        self._old_interval = config.logging.log_embedding_summary_interval
        config.logging.log_embedding_summary_interval = 60
        stats._stats["vision"].clear()
        stats._window_start["vision"] = None

    def tearDown(self):
        config.logging.log_embedding_summary_interval = self._old_interval
        stats._stats["vision"].clear()
        stats._window_start["vision"] = None

    def test_record_and_flush(self):
        stats.record_vision_request("alice", 3, 840)
        stats.record_vision_request("alice", 1, 280)
        stats.record_vision_request(None, 2, 560)
        self.assertEqual(stats._stats["vision"]["alice"], [2, 4, 1120])
        self.assertEqual(stats._stats["vision"]["(anonymous)"], [1, 2, 560])
        self.assertTrue(stats.flush_embedding_stats())
        self.assertEqual(stats._stats["vision"], {})

    def test_disabled_interval_no_record(self):
        config.logging.log_embedding_summary_interval = 0
        stats.record_vision_request("alice", 1, 280)
        self.assertEqual(stats._stats["vision"], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)