"""Default cache-salt derivation from the authenticated API key (no GPU/server).

Verifies effective_cache_salt: explicit cache_salt wins; otherwise the hashed
authenticated key (per-key isolation, raw secret never used); no key -> "".
Also verifies the request-scoped contextvar propagates across asyncio.create_task
(the OAI utils spawn the generation collector in a new task).

Usage: cd tabbyAPI-Fork && python tests/test_cache_salt_auth.py
"""

import asyncio
import hashlib
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common.auth import current_api_key, effective_cache_salt


class TestEffectiveCacheSalt(unittest.TestCase):
    def setUp(self):
        self._tok = current_api_key.set(None)

    def tearDown(self):
        current_api_key.reset(self._tok)

    def test_explicit_wins_over_key(self):
        current_api_key.set("secret-key-123")
        self.assertEqual(effective_cache_salt("tenantA"), "tenantA")

    def test_key_hash_fallback(self):
        current_api_key.set("secret-key-123")
        expect = hashlib.sha256(b"secret-key-123").hexdigest()[:32]
        self.assertEqual(effective_cache_salt(None), expect)
        self.assertEqual(effective_cache_salt(""), expect)

    def test_no_key_shared_default(self):
        current_api_key.set(None)
        self.assertEqual(effective_cache_salt(None), "")
        self.assertEqual(effective_cache_salt(""), "")

    def test_raw_key_never_used_as_salt(self):
        current_api_key.set("secret-key-123")
        salt = effective_cache_salt(None)
        self.assertNotEqual(salt, "secret-key-123")
        self.assertNotIn("secret-key-123", salt)

    def test_per_key_isolation(self):
        current_api_key.set("key-A")
        a = effective_cache_salt(None)
        current_api_key.set("key-B")
        b = effective_cache_salt(None)
        self.assertNotEqual(a, b)
        current_api_key.set("key-A")
        self.assertEqual(effective_cache_salt(None), a)  # stable per key

    def test_explicit_salt_overrides_shared_key(self):
        # Two users sharing one key isolate via distinct explicit salts.
        current_api_key.set("shared-key")
        self.assertNotEqual(effective_cache_salt("user1"), effective_cache_salt("user2"))

    def test_contextvar_propagates_across_create_task(self):
        # The OAI utils run the generation collector in asyncio.create_task, which
        # copies the current context -- the auth-set key must survive into it.
        current_api_key.set("task-key-xyz")
        expect = hashlib.sha256(b"task-key-xyz").hexdigest()[:32]

        async def collector():
            return effective_cache_salt(None)

        async def main():
            t = asyncio.create_task(collector())
            return await t

        self.assertEqual(asyncio.run(main()), expect)


if __name__ == "__main__":
    unittest.main(verbosity=2)