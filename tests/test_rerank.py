"""Native reranker: config, per-key permissions, concurrency caps (no GPU/server).

Verifies: config defaults, allow_rerank default-deny + hot grant/revoke with
persistence/reload, legacy keys, banned keys, auth-disabled, independence from
allow_embeddings, server-wide + per-key 429 caps, and backend load validation.

Usage: cd tabbyAPI-Fork && python tests/test_rerank.py
"""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

import common.auth as auth
import common.rerank_limiter as lim
from common.auth import AuthKeys, UserKey
from common.tabby_config import config


def run(coro):
    return asyncio.run(coro)


class TestRerankConfig(unittest.TestCase):
    def test_defaults(self):
        from common.config_models import RerankConfig

        c = RerankConfig()
        self.assertIsNone(c.rerank_model_name)
        self.assertEqual(c.rerank_model_dir, "models")
        self.assertEqual(c.rerank_device, "cpu")
        self.assertEqual(c.rerank_gpu_layers, 0)
        self.assertFalse(c.rerank_int8)
        self.assertEqual(c.rerank_cpu_threads, 0)
        self.assertEqual(c.rerank_max_seq_len, 512)
        self.assertEqual(c.rerank_max_concurrent, 0)
        self.assertEqual(c.rerank_max_concurrent_per_key, 0)
        # root config exposes the section
        self.assertIsNotNone(config.rerank)


class TestRerankPermissions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)          # persist writes api_tokens.yml here
        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(api_key="legacy-api", admin_key="legacy-admin")

    def tearDown(self):
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def test_user_key_default_denied(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice")]
        self.assertFalse(auth.rerank_allowed_for_key("uk1"))

    def test_hot_grant_revoke_persist_reload(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice")]
        self.assertTrue(auth.set_user_key_rerank("uk1", True))
        self.assertTrue(auth.rerank_allowed_for_key("uk1"))
        # persisted; a fresh reload sees it
        self.assertTrue(auth.reload_auth_keys())
        self.assertTrue(auth.rerank_allowed_for_key("uk1"))
        self.assertTrue(auth.set_user_key_rerank("uk1", False))
        self.assertFalse(auth.rerank_allowed_for_key("uk1"))
        self.assertTrue(auth.reload_auth_keys())
        self.assertFalse(auth.rerank_allowed_for_key("uk1"))

    def test_set_unknown_key(self):
        self.assertFalse(auth.set_user_key_rerank("nope", True))

    def test_legacy_keys_always_allowed(self):
        self.assertTrue(auth.rerank_allowed_for_key("legacy-api"))
        self.assertTrue(auth.rerank_allowed_for_key("legacy-admin"))

    def test_banned_key_denied(self):
        auth.AUTH_KEYS.user_keys = [
            UserKey(key="uk1", user="alice", allow_rerank=True, banned=True)
        ]
        self.assertFalse(auth.rerank_allowed_for_key("uk1"))

    def test_unknown_key_denied(self):
        self.assertFalse(auth.rerank_allowed_for_key("nope"))
        self.assertFalse(auth.rerank_allowed_for_key(None))

    def test_auth_disabled_allows_everyone(self):
        auth.DISABLE_AUTH = True
        self.assertTrue(auth.rerank_allowed_for_key("anything"))

    def test_add_with_allow_rerank(self):
        uk = auth.add_user_key("bob", key="bob-key", allow_rerank=True)
        self.assertTrue(uk.allow_rerank)
        self.assertFalse(uk.allow_embeddings)
        self.assertTrue(auth.rerank_allowed_for_key("bob-key"))
        self.assertTrue(auth.reload_auth_keys())
        self.assertTrue(auth.rerank_allowed_for_key("bob-key"))

    def test_independent_from_embeddings(self):
        auth.AUTH_KEYS.user_keys = [
            UserKey(key="uk1", user="alice", allow_embeddings=True, allow_rerank=False)
        ]
        self.assertTrue(auth.embeddings_allowed_for_key("uk1"))
        self.assertFalse(auth.rerank_allowed_for_key("uk1"))
        auth.set_user_key_rerank("uk1", True)
        auth.set_user_key_embeddings("uk1", False)
        self.assertTrue(auth.rerank_allowed_for_key("uk1"))
        self.assertFalse(auth.embeddings_allowed_for_key("uk1"))

    def test_check_rerank_permission_403(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice")]
        auth.current_api_key.set("uk1")
        try:
            with self.assertRaises(HTTPException) as ctx:
                run(auth.check_rerank_permission())
            self.assertEqual(ctx.exception.status_code, 403)
            auth.set_user_key_rerank("uk1", True)
            run(auth.check_rerank_permission())  # no raise
        finally:
            auth.current_api_key.set(None)


class TestRerankConcurrency(unittest.TestCase):
    def setUp(self):
        self._old_total = config.rerank.rerank_max_concurrent
        self._old_key = config.rerank.rerank_max_concurrent_per_key
        self._old_api_key = auth.current_api_key.get()
        config.rerank.rerank_max_concurrent = 0
        config.rerank.rerank_max_concurrent_per_key = 0
        lim._inflight_total = 0
        lim._inflight_per_key.clear()

    def tearDown(self):
        config.rerank.rerank_max_concurrent = self._old_total
        config.rerank.rerank_max_concurrent_per_key = self._old_key
        auth.current_api_key.set(self._old_api_key)
        lim._inflight_total = 0
        lim._inflight_per_key.clear()

    def test_unlimited_by_default(self):
        async def go():
            async with lim.rerank_slot():
                async with lim.rerank_slot():
                    async with lim.rerank_slot():
                        self.assertEqual(lim.rerank_inflight()["total"], 3)
        run(go())
        self.assertEqual(lim.rerank_inflight()["total"], 0)

    def test_per_key_cap(self):
        config.rerank.rerank_max_concurrent_per_key = 2
        auth.current_api_key.set("key-a")

        async def go():
            async with lim.rerank_slot():
                async with lim.rerank_slot():
                    try:
                        async with lim.rerank_slot():
                            self.fail("expected 429")
                    except HTTPException as exc:
                        self.assertEqual(exc.status_code, 429)
                        self.assertEqual(exc.headers.get("Retry-After"), "1")
                    auth.current_api_key.set("key-b")
                    async with lim.rerank_slot():
                        self.assertEqual(lim.rerank_inflight()["per_key"]["key-b"], 1)
        run(go())
        self.assertEqual(lim.rerank_inflight()["total"], 0)
        self.assertEqual(lim.rerank_inflight()["per_key"], {})

    def test_server_cap(self):
        config.rerank.rerank_max_concurrent = 2

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.rerank_slot():
                auth.current_api_key.set("key-b")
                async with lim.rerank_slot():
                    auth.current_api_key.set("key-c")
                    try:
                        async with lim.rerank_slot():
                            self.fail("expected 429")
                    except HTTPException as exc:
                        self.assertEqual(exc.status_code, 429)
        run(go())
        self.assertEqual(lim.rerank_inflight()["total"], 0)

    def test_release_on_exception(self):
        config.rerank.rerank_max_concurrent_per_key = 1
        auth.current_api_key.set("key-a")

        async def go():
            try:
                async with lim.rerank_slot():
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            async with lim.rerank_slot():
                self.assertEqual(lim.rerank_inflight()["total"], 1)
        run(go())
        self.assertEqual(lim.rerank_inflight()["total"], 0)

    def test_anonymous_bucket(self):
        config.rerank.rerank_max_concurrent_per_key = 1
        auth.current_api_key.set(None)

        async def go():
            async with lim.rerank_slot():
                try:
                    async with lim.rerank_slot():
                        self.fail("expected 429")
                except HTTPException as exc:
                    self.assertEqual(exc.status_code, 429)
        run(go())

    def test_caps_compose(self):
        config.rerank.rerank_max_concurrent_per_key = 2
        config.rerank.rerank_max_concurrent = 3

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.rerank_slot():
                async with lim.rerank_slot():
                    auth.current_api_key.set("key-b")
                    async with lim.rerank_slot():
                        try:
                            async with lim.rerank_slot():
                                self.fail("expected 429 (server cap)")
                        except HTTPException as exc:
                            self.assertEqual(exc.status_code, 429)
        run(go())
        self.assertEqual(lim.rerank_inflight()["total"], 0)

    def test_independent_from_embedding_limiter(self):
        import common.embedding_limiter as elim

        config.rerank.rerank_max_concurrent = 1
        elim._inflight_total = 0

        async def go():
            async with elim.embedding_slot():
                # embedding in-flight does not consume the rerank cap
                async with lim.rerank_slot():
                    self.assertEqual(lim.rerank_inflight()["total"], 1)
        run(go())
        elim._inflight_total = 0


class TestRerankLoadValidation(unittest.TestCase):
    def _write_cfg(self, d, **extra):
        cfg = {"model_type": "deberta-v2", "hidden_size": 384, "num_hidden_layers": 2,
               "num_attention_heads": 6, "intermediate_size": 1536, "vocab_size": 100}
        cfg.update(extra)
        (pathlib.Path(d) / "config.json").write_text(json.dumps(cfg))

    def test_wrong_model_type(self):
        from backends.rerank.model import RerankContainer

        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "config.json").write_text(json.dumps({"model_type": "bert"}))
            with self.assertRaises(ValueError):
                RerankContainer(pathlib.Path(d))._load_sync({})

    def test_position_biased_input_unsupported(self):
        from backends.rerank.model import RerankContainer

        with tempfile.TemporaryDirectory() as d:
            self._write_cfg(d, position_biased_input=True)
            with self.assertRaises(ValueError):
                RerankContainer(pathlib.Path(d))._load_sync({})

    def test_separate_pos_proj_unsupported(self):
        from backends.rerank.model import RerankContainer

        with tempfile.TemporaryDirectory() as d:
            self._write_cfg(d, relative_attention=True, share_att_key=False,
                            pos_att_type=["c2p", "p2c"])
            with self.assertRaises(ValueError):
                RerankContainer(pathlib.Path(d))._load_sync({})


if __name__ == "__main__":
    unittest.main(verbosity=2)
