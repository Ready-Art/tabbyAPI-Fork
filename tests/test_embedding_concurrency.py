"""Embedding concurrency limits (per-key + server-wide), no GPU/server.

Verifies: per-key cap, server-wide cap, independent buckets, release on
exception, unlimited defaults, anonymous bucket when auth is disabled,
429 + Retry-After semantics.

Usage: cd tabbyAPI-Fork && python tests/test_embedding_concurrency.py
"""

import asyncio
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

import common.auth as auth
import common.embedding_limiter as lim
from common.tabby_config import config


def run(coro):
    return asyncio.run(coro)


class TestEmbeddingConcurrency(unittest.TestCase):
    def setUp(self):
        self._old_total = config.embeddings.embeddings_max_concurrent
        self._old_key = config.embeddings.embeddings_max_concurrent_per_key
        self._old_api_key = auth.current_api_key.get()
        config.embeddings.embeddings_max_concurrent = 0
        config.embeddings.embeddings_max_concurrent_per_key = 0
        lim._inflight_total = 0
        lim._inflight_per_key.clear()

    def tearDown(self):
        config.embeddings.embeddings_max_concurrent = self._old_total
        config.embeddings.embeddings_max_concurrent_per_key = self._old_key
        auth.current_api_key.set(self._old_api_key)
        lim._inflight_total = 0
        lim._inflight_per_key.clear()

    def test_unlimited_by_default(self):
        async def go():
            async with lim.embedding_slot():
                async with lim.embedding_slot():
                    async with lim.embedding_slot():
                        self.assertEqual(lim.embedding_inflight()["total"], 3)
        run(go())
        self.assertEqual(lim.embedding_inflight()["total"], 0)

    def test_per_key_cap(self):
        config.embeddings.embeddings_max_concurrent_per_key = 2
        auth.current_api_key.set("key-a")

        async def go():
            async with lim.embedding_slot():
                async with lim.embedding_slot():
                    # third request for the same key -> 429
                    try:
                        async with lim.embedding_slot():
                            self.fail("expected 429")
                    except HTTPException as exc:
                        self.assertEqual(exc.status_code, 429)
                        self.assertEqual(exc.headers.get("Retry-After"), "1")
                    # a different key still has its own bucket
                    auth.current_api_key.set("key-b")
                    async with lim.embedding_slot():
                        self.assertEqual(lim.embedding_inflight()["per_key"]["key-b"], 1)
        run(go())
        self.assertEqual(lim.embedding_inflight()["total"], 0)
        self.assertEqual(lim.embedding_inflight()["per_key"], {})

    def test_server_cap(self):
        config.embeddings.embeddings_max_concurrent = 2

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.embedding_slot():
                auth.current_api_key.set("key-b")
                async with lim.embedding_slot():
                    auth.current_api_key.set("key-c")
                    try:
                        async with lim.embedding_slot():
                            self.fail("expected 429")
                    except HTTPException as exc:
                        self.assertEqual(exc.status_code, 429)
        run(go())
        self.assertEqual(lim.embedding_inflight()["total"], 0)

    def test_release_on_exception(self):
        config.embeddings.embeddings_max_concurrent_per_key = 1
        auth.current_api_key.set("key-a")

        async def go():
            try:
                async with lim.embedding_slot():
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            # slot freed -> next request admitted
            async with lim.embedding_slot():
                self.assertEqual(lim.embedding_inflight()["total"], 1)
        run(go())
        self.assertEqual(lim.embedding_inflight()["total"], 0)

    def test_anonymous_bucket(self):
        config.embeddings.embeddings_max_concurrent_per_key = 1
        auth.current_api_key.set(None)  # auth disabled

        async def go():
            async with lim.embedding_slot():
                try:
                    async with lim.embedding_slot():
                        self.fail("expected 429")
                except HTTPException as exc:
                    self.assertEqual(exc.status_code, 429)
        run(go())

    def test_caps_compose(self):
        # per-key 2, server 3: two keys can hold 2+1 but not 2+2
        config.embeddings.embeddings_max_concurrent_per_key = 2
        config.embeddings.embeddings_max_concurrent = 3

        async def go():
            auth.current_api_key.set("key-a")
            async with lim.embedding_slot():
                async with lim.embedding_slot():
                    auth.current_api_key.set("key-b")
                    async with lim.embedding_slot():
                        try:
                            async with lim.embedding_slot():
                                self.fail("expected 429 (server cap)")
                        except HTTPException as exc:
                            self.assertEqual(exc.status_code, 429)
        run(go())
        self.assertEqual(lim.embedding_inflight()["total"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
