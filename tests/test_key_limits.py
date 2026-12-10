"""Per-key abuse limits: rate windows, uncached-token budgets, prompt/max_tokens
caps, config defaults, exemptions, persistence, IP immutability (no GPU/server).

Usage: cd tabbyAPI-Fork && python tests/test_key_limits.py
"""

import os
import pathlib
import sys
import tempfile
import time
import unittest

from fastapi import HTTPException

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.auth as auth
import common.key_limits as kl
from common.auth import AuthKeys, current_api_key
from common.tabby_config import config


class TestKeyLimits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(api_key="legacy-api", admin_key="legacy-admin")
        kl.reset_for_tests()
        self._old_defaults = {f: getattr(config.limits, "default_" + f) for f in kl._LIMIT_FIELDS}
        for f in kl._LIMIT_FIELDS:
            setattr(config.limits, "default_" + f, 0)
        self._tok = current_api_key.set(None)

    def tearDown(self):
        current_api_key.reset(self._tok)
        for f, v in self._old_defaults.items():
            setattr(config.limits, "default_" + f, v)
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        kl.reset_for_tests()
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _key(self, user="alice", limits=None, ip=None):
        uk = auth.add_user_key(user, limits=limits, ip=ip)
        return uk.key

    def test_owner_keys_exempt(self):
        for key in ("legacy-api", "legacy-admin"):
            for _ in range(50):
                kl.check_request(key)  # never raises
            kl.charge_tokens(key, 10**9)
            self.assertEqual(kl.limits_for_key(key)["rate_per_sec"], 0)

    def test_rate_per_sec(self):
        key = self._key(limits={"rate_per_sec": 2})
        kl.check_request(key)
        kl.check_request(key)
        with self.assertRaises(HTTPException) as ctx:
            kl.check_request(key)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("Retry-After", ctx.exception.headers)

    def test_rate_per_min_and_hour(self):
        key = self._key(limits={"rate_per_min": 3})
        for _ in range(3):
            kl.check_request(key)
        with self.assertRaises(HTTPException):
            kl.check_request(key)
        key2 = self._key(user="bob", limits={"rate_per_hour": 1})
        kl.check_request(key2)
        with self.assertRaises(HTTPException):
            kl.check_request(key2)

    def test_token_budget_uncached_only(self):
        key = self._key(limits={"token_budget_per_min": 150})
        kl.check_request(key)
        kl.charge_tokens(key, 100)
        kl.check_request(key)  # 100 < 150 -> ok
        kl.charge_tokens(key, 60)  # cached tokens are never charged
        with self.assertRaises(HTTPException) as ctx:
            kl.check_request(key)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("input-token budget", ctx.exception.detail)
        # Zero/negative charges are no-ops.
        kl.charge_tokens(key, 0)
        self.assertEqual(kl.usage_snapshot(key)["tok_min"], 160)

    def test_token_budget_per_hour(self):
        key = self._key(limits={"token_budget_per_hour": 100})
        kl.charge_tokens(key, 100)
        with self.assertRaises(HTTPException):
            kl.check_request(key)

    def test_prompt_size_cap(self):
        from common.errors import KeyLimitExceededError

        key = self._key(limits={"max_prompt_tokens": 100})
        current_api_key.set(key)
        kl.check_prompt_size(100)  # ok
        with self.assertRaises(KeyLimitExceededError):
            kl.check_prompt_size(101)
        # Owner key exempt.
        current_api_key.set("legacy-api")
        kl.check_prompt_size(10**9)

    def test_max_tokens_cap(self):
        from common.errors import KeyLimitExceededError

        key = self._key(limits={"max_tokens": 100})
        current_api_key.set(key)
        self.assertEqual(kl.apply_max_tokens_cap(50, 50), 50)
        # Auto-filled length clamped.
        self.assertEqual(kl.apply_max_tokens_cap(5000, None), 100)
        # Explicit above cap rejected.
        with self.assertRaises(KeyLimitExceededError):
            kl.apply_max_tokens_cap(200, 200)
        current_api_key.set("legacy-admin")
        self.assertEqual(kl.apply_max_tokens_cap(5000, 5000), 5000)

    def test_config_defaults_and_per_key_override(self):
        config.limits.default_rate_per_min = 1
        key_default = self._key(user="default-user")
        kl.check_request(key_default)
        with self.assertRaises(HTTPException):
            kl.check_request(key_default)
        # Per-key override wins (higher).
        key_override = self._key(user="vip", limits={"rate_per_min": 10})
        for _ in range(5):
            kl.check_request(key_override)
        # Per-key 0 means unlimited even with a config default.
        key_unlimited = self._key(user="unlimited", limits={"rate_per_min": 0})
        for _ in range(5):
            kl.check_request(key_unlimited)

    def test_limits_hot_update_and_ip_immutable(self):
        key = self._key(limits={"max_tokens": 100}, ip="198.51.100.9")
        self.assertTrue(auth.set_user_key_limits(key, {"max_tokens": 50, "rate_per_sec": 1}))
        self.assertEqual(kl.limits_for_key(key)["max_tokens"], 50)
        uk = next(u for u in auth.AUTH_KEYS.user_keys if u.key == key)
        self.assertEqual(uk.ip, "198.51.100.9")
        # Clearing a field falls back to the config default.
        auth.set_user_key_limits(key, {"max_tokens": None})
        self.assertEqual(kl.limits_for_key(key)["max_tokens"], 0)
        # Reload from disk keeps limits + IP.
        auth.reload_auth_keys()
        uk = next(u for u in auth.AUTH_KEYS.user_keys if u.key == key)
        self.assertEqual(uk.ip, "198.51.100.9")
        self.assertEqual(uk.rate_per_sec, 1)

    def test_negative_limits_rejected(self):
        key = self._key()
        with self.assertRaises(ValueError):
            auth.set_user_key_limits(key, {"max_tokens": -5})

    def test_persistence_roundtrip(self):
        key = self._key(limits={"rate_per_min": 100})
        kl.check_request(key)
        kl.charge_tokens(key, 42)
        kl.flush()
        self.assertTrue(os.path.exists("key_limits.yml"))
        kl._state.clear()
        kl._loaded = False
        kl.load()
        snap = kl.usage_snapshot(key)
        self.assertEqual(snap["req_min"], 1)
        self.assertEqual(snap["tok_min"], 42)

    def test_window_expiry(self):
        key = self._key(limits={"rate_per_sec": 1})
        kl.check_request(key)
        # Age the hit out of the 1 s window.
        b = kl._state[kl._key_id(key)]
        b["req"][0] = time.time() - 2
        kl.check_request(key)  # ok again


if __name__ == "__main__":
    unittest.main(verbosity=2)
