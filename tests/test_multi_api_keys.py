"""Multi-user API key management (no GPU/server).

Verifies: user keys accepted for API calls, banned keys rejected, legacy
api/admin keys still work, user_for_key identifiers, hot add/remove/ban with
persistence + reload round-trip, duplicate rejection, request contextvars.

Usage: cd tabbyAPI-Fork && python tests/test_multi_api_keys.py
"""

import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.auth as auth
from common.auth import AuthKeys, UserKey


class TestMultiApiKeys(unittest.TestCase):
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

    def test_user_key_accepted(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice")]
        self.assertTrue(auth.AUTH_KEYS.verify_key("uk1", "api_key"))
        self.assertFalse(auth.AUTH_KEYS.verify_key("uk1", "admin_key"))

    def test_banned_key_rejected(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice", banned=True)]
        self.assertFalse(auth.AUTH_KEYS.verify_key("uk1", "api_key"))

    def test_legacy_keys_still_work(self):
        self.assertTrue(auth.AUTH_KEYS.verify_key("legacy-api", "api_key"))
        self.assertTrue(auth.AUTH_KEYS.verify_key("legacy-admin", "api_key"))
        self.assertTrue(auth.AUTH_KEYS.verify_key("legacy-admin", "admin_key"))
        self.assertFalse(auth.AUTH_KEYS.verify_key("legacy-api", "admin_key"))

    def test_unknown_key_rejected(self):
        self.assertFalse(auth.AUTH_KEYS.verify_key("nope", "api_key"))

    def test_user_for_key(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice@x.com")]
        self.assertEqual(auth.AUTH_KEYS.user_for_key("uk1"), "alice@x.com")
        self.assertEqual(auth.AUTH_KEYS.user_for_key("legacy-admin"), "admin")
        self.assertEqual(auth.AUTH_KEYS.user_for_key("legacy-api"), "api")
        self.assertIsNone(auth.AUTH_KEYS.user_for_key("nope"))

    def test_add_persist_reload(self):
        uk = auth.add_user_key("bob", key="bob-key")
        self.assertEqual(uk.user, "bob")
        self.assertTrue(auth.AUTH_KEYS.verify_key("bob-key", "api_key"))
        # Persisted to disk; a fresh reload sees it.
        self.assertTrue(os.path.exists("api_tokens.yml"))
        self.assertTrue(auth.reload_auth_keys())
        self.assertTrue(auth.AUTH_KEYS.verify_key("bob-key", "api_key"))
        self.assertEqual(auth.AUTH_KEYS.user_for_key("bob-key"), "bob")

    def test_add_generates_key(self):
        uk = auth.add_user_key("carol")
        self.assertTrue(uk.key)
        self.assertTrue(auth.AUTH_KEYS.verify_key(uk.key, "api_key"))

    def test_add_duplicate_rejected(self):
        auth.add_user_key("bob", key="dup")
        with self.assertRaises(ValueError):
            auth.add_user_key("bob2", key="dup")
        with self.assertRaises(ValueError):
            auth.add_user_key("bob3", key="legacy-api")

    def test_remove(self):
        auth.add_user_key("bob", key="rm-key")
        self.assertTrue(auth.remove_user_key("rm-key"))
        self.assertFalse(auth.AUTH_KEYS.verify_key("rm-key", "api_key"))
        self.assertFalse(auth.remove_user_key("rm-key"))  # already gone
        auth.reload_auth_keys()
        self.assertFalse(auth.AUTH_KEYS.verify_key("rm-key", "api_key"))

    def test_ban_unban_hot(self):
        auth.add_user_key("bob", key="ban-key")
        self.assertTrue(auth.set_user_key_banned("ban-key", True))
        self.assertFalse(auth.AUTH_KEYS.verify_key("ban-key", "api_key"))
        self.assertTrue(auth.set_user_key_banned("ban-key", False))
        self.assertTrue(auth.AUTH_KEYS.verify_key("ban-key", "api_key"))
        self.assertFalse(auth.set_user_key_banned("missing", True))
        auth.reload_auth_keys()
        self.assertTrue(auth.AUTH_KEYS.verify_key("ban-key", "api_key"))

    def test_set_request_key_contextvars(self):
        auth.AUTH_KEYS.user_keys = [UserKey(key="uk1", user="alice")]
        tok_k = auth.current_api_key.set(None)
        tok_u = auth.current_user_id.set(None)
        try:
            auth._set_request_key("uk1")
            self.assertEqual(auth.current_api_key.get(), "uk1")
            self.assertEqual(auth.current_user_id.get(), "alice")
        finally:
            auth.current_api_key.reset(tok_k)
            auth.current_user_id.reset(tok_u)

    def test_backward_compat_yaml_without_user_keys(self):
        # An old api_tokens.yml (no user_keys) still loads.
        with open("api_tokens.yml", "w") as f:
            f.write("api_key: old-api\nadmin_key: old-admin\n")
        self.assertTrue(auth.reload_auth_keys())
        self.assertEqual(auth.AUTH_KEYS.user_keys, [])
        self.assertTrue(auth.AUTH_KEYS.verify_key("old-api", "api_key"))


if __name__ == "__main__":
    unittest.main(verbosity=2)