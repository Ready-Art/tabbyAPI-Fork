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

# The core router pulls the full backend stack (torch); probe once so the
# endpoint-level tests run on the rig and skip on GPU-free dev boxes.
try:
    import common.model  # noqa: F401  (import order resolves a backend cycle)
    from endpoints.core import router as core_router
    _HAVE_CORE_ROUTER = True
except Exception:
    _HAVE_CORE_ROUTER = False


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

    # ---------------------------------------------------------------- MCP URL narrowing

    def test_mcp_urls_set_clear_persist(self):
        auth.add_user_key("bob", key="mcp-key", allow_mcp=True)
        self.assertIsNone(auth.mcp_urls_for_key("mcp-key"))
        self.assertTrue(auth.set_user_key_mcp("mcp-key", True, urls=["http://10.0.0.50:8001/mcp"]))
        self.assertEqual(auth.mcp_urls_for_key("mcp-key"), ["http://10.0.0.50:8001/mcp"])
        # A bool-only call leaves the list untouched (backward compat).
        self.assertTrue(auth.set_user_key_mcp("mcp-key", False))
        self.assertEqual(auth.mcp_urls_for_key("mcp-key"), ["http://10.0.0.50:8001/mcp"])
        # Persistence round-trip through api_tokens.yml.
        self.assertTrue(auth.reload_auth_keys())
        self.assertEqual(auth.mcp_urls_for_key("mcp-key"), ["http://10.0.0.50:8001/mcp"])
        # [] clears the narrowing.
        self.assertTrue(auth.set_user_key_mcp("mcp-key", True, urls=[]))
        self.assertIsNone(auth.mcp_urls_for_key("mcp-key"))
        self.assertTrue(auth.reload_auth_keys())
        self.assertIsNone(auth.mcp_urls_for_key("mcp-key"))

    def test_mcp_urls_legacy_unknown_disabled(self):
        self.assertIsNone(auth.mcp_urls_for_key("legacy-api"))
        self.assertIsNone(auth.mcp_urls_for_key("legacy-admin"))
        self.assertIsNone(auth.mcp_urls_for_key("nope"))
        self.assertIsNone(auth.mcp_urls_for_key(None))
        auth.DISABLE_AUTH = True
        self.assertIsNone(auth.mcp_urls_for_key("legacy-api"))

    def test_add_with_mcp_urls(self):
        uk = auth.add_user_key("dan", key="dan-key", allow_mcp=True,
                               mcp_allowed_urls=["10.0.0.0/24"])
        self.assertEqual(uk.mcp_allowed_urls, ["10.0.0.0/24"])
        self.assertEqual(auth.mcp_urls_for_key("dan-key"), ["10.0.0.0/24"])
        # KeyInfo exposes the field (GET /v1/auth/keys shape).
        from endpoints.core.types.keys import KeyInfo
        info = KeyInfo(**uk.model_dump())
        self.assertEqual(info.mcp_allowed_urls, ["10.0.0.0/24"])

    @unittest.skipUnless(_HAVE_CORE_ROUTER, "core router needs the full backend stack")
    def test_keys_mcp_endpoint_urls(self):
        import asyncio
        from fastapi import HTTPException
        from endpoints.core.types.keys import KeyMcpRequest, KeyAddRequest

        auth.add_user_key("bob", key="ep-key", allow_mcp=True)
        # Malformed entry -> 400, list untouched.
        with self.assertRaises(HTTPException) as cm:
            asyncio.run(core_router.keys_mcp(
                KeyMcpRequest(key="ep-key", allowed=True, allowed_urls=["ftp://x"])))
        self.assertEqual(cm.exception.status_code, 400)
        self.assertIsNone(auth.mcp_urls_for_key("ep-key"))
        # Valid list -> set; absent -> unchanged; [] -> cleared.
        r = asyncio.run(core_router.keys_mcp(
            KeyMcpRequest(key="ep-key", allowed=True, allowed_urls=["10.0.0.0/24"])))
        self.assertTrue(r.success)
        self.assertEqual(auth.mcp_urls_for_key("ep-key"), ["10.0.0.0/24"])
        r = asyncio.run(core_router.keys_mcp(KeyMcpRequest(key="ep-key", allowed=False)))
        self.assertTrue(r.success)
        self.assertEqual(auth.mcp_urls_for_key("ep-key"), ["10.0.0.0/24"])
        r = asyncio.run(core_router.keys_mcp(
            KeyMcpRequest(key="ep-key", allowed=True, allowed_urls=[])))
        self.assertTrue(r.success)
        self.assertIsNone(auth.mcp_urls_for_key("ep-key"))

    @unittest.skipUnless(_HAVE_CORE_ROUTER, "core router needs the full backend stack")
    def test_keys_add_endpoint_urls(self):
        import asyncio
        from fastapi import HTTPException
        from endpoints.core.types.keys import KeyAddRequest

        with self.assertRaises(HTTPException) as cm:
            asyncio.run(core_router.keys_add(
                KeyAddRequest(user="x", mcp_allowed_urls=["bad entry!"])))
        self.assertEqual(cm.exception.status_code, 400)
        r = asyncio.run(core_router.keys_add(
            KeyAddRequest(user="x", key="add-url-key", allow_mcp=True,
                          mcp_allowed_urls=["mcp.example.com"])))
        self.assertEqual(r.key, "add-url-key")
        self.assertEqual(auth.mcp_urls_for_key("add-url-key"), ["mcp.example.com"])


if __name__ == "__main__":
    unittest.main(verbosity=2)