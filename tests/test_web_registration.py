"""Web API-key registration: PoW anti-bot, caps, one-time claim, admin approval,
immutable registrant IP + append-only audit (no GPU/server).

Usage: cd tabbyAPI-Fork && python tests/test_web_registration.py
"""

import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.auth as auth
import common.key_registration as reg
from common.auth import AuthKeys
from common.tabby_config import config


def solve_pow(seed, bits):
    nonce = 0
    while True:
        d = hashlib.sha256(f"{seed}:{nonce}".encode()).digest()
        zeros = 0
        for byte in d:
            if byte == 0:
                zeros += 8
                if zeros >= bits:
                    break
                continue
            zeros += 8 - byte.bit_length()
            break
        if zeros >= bits:
            return str(nonce)
        nonce += 1


class TestWebRegistration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(api_key="legacy-api", admin_key="legacy-admin")
        reg.reset_for_tests()
        self._old_web = {f: getattr(config.web, f) for f in (
            "registration_enable", "pow_bits", "min_fill_ms",
            "registrations_per_ip_per_day", "max_pending_registrations",
        )}
        config.web.registration_enable = True
        config.web.pow_bits = 8
        config.web.min_fill_ms = 3000
        config.web.registrations_per_ip_per_day = 3
        config.web.max_pending_registrations = 25

    def tearDown(self):
        for f, v in self._old_web.items():
            setattr(config.web, f, v)
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        reg.reset_for_tests()
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _submit(self, ip="1.2.3.4", user="alice", contact="alice#1234",
                fill=5000, honeypot=""):
        ch = reg.issue_challenge(ip)
        nonce = solve_pow(ch["seed"], ch["bits"])
        return reg.submit_registration(ip, user, contact, nonce, ch["challenge_id"],
                                       honeypot, fill)

    def test_submit_and_status(self):
        res = self._submit()
        self.assertTrue(res["id"])
        self.assertTrue(res["claim_token"])
        st = reg.registration_status(res["id"])
        self.assertEqual(st["status"], "pending")
        self.assertEqual(st["user"], "alice")
        # Public status never leaks IP/contact/claim material.
        self.assertNotIn("ip", st)
        self.assertNotIn("contact", st)

    def test_honeypot_rejected(self):
        with self.assertRaises(reg.RegistrationError):
            self._submit(honeypot="http://spam.example")

    def test_fast_fill_rejected(self):
        with self.assertRaises(reg.RegistrationError):
            self._submit(fill=100)

    def test_bad_username_rejected(self):
        for name in ("x", "<script>", "a" * 33, "bad/name"):
            with self.assertRaises(reg.RegistrationError):
                self._submit(user=name)

    def test_wrong_pow_rejected(self):
        ch = reg.issue_challenge("1.2.3.4")
        bad = "0"
        while reg._pow_ok(ch["seed"], bad, ch["bits"]):
            bad += "x"
        with self.assertRaises(reg.RegistrationError):
            reg.submit_registration("1.2.3.4", "alice", "", bad, ch["challenge_id"], "", 5000)

    def test_challenge_replay_rejected(self):
        ch = reg.issue_challenge("1.2.3.4")
        nonce = solve_pow(ch["seed"], ch["bits"])
        reg.submit_registration("1.2.3.4", "alice", "", nonce, ch["challenge_id"], "", 5000)
        with self.assertRaises(reg.RegistrationError):
            reg.submit_registration("1.2.3.4", "bob", "", nonce, ch["challenge_id"], "", 5000)

    def test_challenge_ip_binding(self):
        ch = reg.issue_challenge("1.2.3.4")
        nonce = solve_pow(ch["seed"], ch["bits"])
        with self.assertRaises(reg.RegistrationError):
            reg.submit_registration("9.9.9.9", "alice", "", nonce, ch["challenge_id"], "", 5000)

    def test_per_ip_daily_cap(self):
        config.web.registrations_per_ip_per_day = 2
        self._submit(user="alice")
        self._submit(user="bob")
        with self.assertRaises(reg.RegistrationError) as ctx:
            self._submit(user="carol")
        self.assertEqual(ctx.exception.status, 429)
        # A different IP is unaffected.
        self._submit(ip="5.6.7.8", user="dave")

    def test_global_pending_cap(self):
        config.web.max_pending_registrations = 1
        self._submit(user="alice")
        with self.assertRaises(reg.RegistrationError) as ctx:
            self._submit(user="bob")
        self.assertEqual(ctx.exception.status, 429)

    def test_duplicate_username_rejected(self):
        self._submit(user="alice")
        with self.assertRaises(reg.RegistrationError):
            self._submit(user="Alice")

    def test_claim_flow_and_text_only_key(self):
        res = self._submit()
        # Before approval: 409.
        with self.assertRaises(reg.RegistrationError) as ctx:
            reg.claim_key(res["id"], res["claim_token"], "1.2.3.4")
        self.assertEqual(ctx.exception.status, 409)
        reg.approve(res["id"])
        # Wrong token: 403.
        with self.assertRaises(reg.RegistrationError) as ctx:
            reg.claim_key(res["id"], "wrong-token", "1.2.3.4")
        self.assertEqual(ctx.exception.status, 403)
        # Correct token: key revealed once, text-only.
        out = reg.claim_key(res["id"], res["claim_token"], "1.2.3.4")
        key = out["key"]
        self.assertTrue(auth.AUTH_KEYS.verify_key(key, "api_key"))
        uk = next(u for u in auth.AUTH_KEYS.user_keys if u.key == key)
        self.assertFalse(uk.allow_embeddings)
        self.assertFalse(uk.allow_rerank)
        self.assertFalse(uk.allow_vision)
        # Second claim: gone.
        with self.assertRaises(reg.RegistrationError) as ctx:
            reg.claim_key(res["id"], res["claim_token"], "1.2.3.4")
        self.assertEqual(ctx.exception.status, 410)
        self.assertEqual(reg.registration_status(res["id"])["status"], "claimed")

    def test_claimed_name_reusable_after_key_removal(self):
        res = self._submit(user="alice")
        reg.approve(res["id"])
        out = reg.claim_key(res["id"], res["claim_token"], "1.2.3.4")
        # While the key lives, the name is blocked.
        with self.assertRaises(reg.RegistrationError):
            self._submit(user="alice")
        auth.remove_user_key(out["key"])
        # Key gone (e.g. unused-expiry): re-registration with the name works.
        res2 = self._submit(user="alice")
        self.assertEqual(reg.registration_status(res2["id"])["status"], "pending")

    def test_deny_blocks_claim(self):
        res = self._submit()
        reg.deny(res["id"], "spam")
        with self.assertRaises(reg.RegistrationError) as ctx:
            reg.claim_key(res["id"], res["claim_token"], "1.2.3.4")
        self.assertEqual(ctx.exception.status, 403)

    def test_admin_list_has_no_secrets(self):
        self._submit()
        for r in reg.list_registrations():
            self.assertNotIn("claim_hash", r)
            self.assertNotIn("key", r)

    def test_ip_saved_to_key_immutable_and_audited(self):
        res = self._submit(ip="203.0.113.7")
        reg.approve(res["id"])
        uk = next(u for u in auth.AUTH_KEYS.user_keys if u.user == "alice")
        self.assertEqual(uk.ip, "203.0.113.7")
        # Mutations never touch the IP.
        auth.set_user_key_banned(uk.key, True)
        auth.set_user_key_embeddings(uk.key, True)
        auth.set_user_key_limits(uk.key, {"max_tokens": 100})
        auth.reload_auth_keys()
        uk = next(u for u in auth.AUTH_KEYS.user_keys if u.user == "alice")
        self.assertEqual(uk.ip, "203.0.113.7")
        # Append-only audit survives key removal.
        self.assertTrue(os.path.exists("key_ip_audit.jsonl"))
        with open("key_ip_audit.jsonl") as f:
            lines = [json.loads(x) for x in f]
        self.assertEqual(lines[0]["ip"], "203.0.113.7")
        auth.remove_user_key(uk.key)
        with open("key_ip_audit.jsonl") as f:
            self.assertIn("203.0.113.7", f.read())

    def test_persistence_roundtrip(self):
        res = self._submit()
        # Simulate a fresh process: drop memory state, reload from disk.
        reg._registrations.clear()
        reg._loaded = False
        self.assertEqual(reg.registration_status(res["id"])["status"], "pending")

    def test_disabled_registration(self):
        config.web.registration_enable = False
        with self.assertRaises(reg.RegistrationError) as ctx:
            self._submit()
        self.assertEqual(ctx.exception.status, 403)

    def test_challenge_rate_limit(self):
        for _ in range(10):
            reg.issue_challenge("1.2.3.4")
        with self.assertRaises(reg.RegistrationError) as ctx:
            reg.issue_challenge("1.2.3.4")
        self.assertEqual(ctx.exception.status, 429)


if __name__ == "__main__":
    unittest.main(verbosity=2)
