"""Timestamped key usage + unused-key auto-removal (no GPU/server).

Usage: cd tabbyAPI-Fork && python tests/test_key_usage.py
"""

import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.auth as auth
import common.key_usage as ku
from common.auth import AuthKeys


class TestKeyUsage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(api_key="legacy-api", admin_key="legacy-admin")
        ku._usage.clear()
        ku._loaded = True
        ku._dirty = False

    def tearDown(self):
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        ku._usage.clear()
        ku._dirty = False
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def test_record_and_flush_load_roundtrip(self):
        ku.record("key-a")
        ku.record("key-a")
        ku.record("key-b")
        u = ku.usage_for_key("key-a")
        self.assertEqual(u["count"], 2)
        self.assertGreater(u["last"], 0)
        ku.flush()
        self.assertTrue(os.path.exists("key_usage.yml"))
        # The raw key is never written to the usage file.
        with open("key_usage.yml") as f:
            content = f.read()
        self.assertNotIn("key-a", content)
        # Fresh load sees the same counters.
        ku._usage.clear()
        ku._loaded = False
        ku.load()
        self.assertEqual(ku.usage_for_key("key-a")["count"], 2)
        self.assertEqual(ku.usage_for_key("key-b")["count"], 1)

    def test_record_none_is_noop(self):
        ku.record(None)
        self.assertEqual(len(ku._usage), 0)

    def test_sweep_removes_idle_user_keys_only(self):
        auth.add_user_key("idle-user", key="idle-key")
        auth.add_user_key("active-user", key="active-key")
        ku.record("idle-key")
        ku.record("active-key")
        # Age the idle key past 14 days.
        ku._usage[ku.key_id("idle-key")]["last"] = time.time() - 15 * 86400
        removed = ku.sweep_expired(14)
        self.assertEqual(removed, ["idle-user"])
        self.assertFalse(auth.AUTH_KEYS.verify_key("idle-key", "api_key"))
        self.assertTrue(auth.AUTH_KEYS.verify_key("active-key", "api_key"))
        # Legacy keys are never touched.
        self.assertTrue(auth.AUTH_KEYS.verify_key("legacy-api", "api_key"))
        self.assertTrue(auth.AUTH_KEYS.verify_key("legacy-admin", "api_key"))

    def test_sweep_disabled_at_zero(self):
        auth.add_user_key("idle-user", key="idle-key")
        ku.record("idle-key")
        ku._usage[ku.key_id("idle-key")]["last"] = time.time() - 100 * 86400
        self.assertEqual(ku.sweep_expired(0), [])
        self.assertTrue(auth.AUTH_KEYS.verify_key("idle-key", "api_key"))

    def test_unseen_keys_get_grace_period(self):
        auth.add_user_key("new-user", key="new-key")
        # No usage record at all: the sweep baselines it to NOW, not epoch.
        removed = ku.sweep_expired(14)
        self.assertEqual(removed, [])
        self.assertTrue(auth.AUTH_KEYS.verify_key("new-key", "api_key"))
        self.assertIsNotNone(ku.usage_for_key("new-key"))

    def test_auth_hook_records_usage(self):
        auth.add_user_key("alice", key="alice-key")
        auth._set_request_key("alice-key")
        self.assertEqual(ku.usage_for_key("alice-key")["count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
