"""Admin extras: registration entry removal + per-key login IP history.

CPU-only, no model/GPU. Persists into a temp CWD so the rig's real
web_registrations.yml / key_usage.yml / api_tokens.yml are never touched
(mirrors tests/test_multi_api_keys.py isolation).

Usage: cd tabbyAPI-Fork && python tests/test_admin_extras.py
"""

import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.key_usage as ku
import common.key_registration as kr


def _seed_regs():
    kr.reset_for_tests()
    kr._registrations.extend([
        {"id": "r1", "user": "alice", "status": "pending", "created": 1},
        {"id": "r2", "user": "bob", "status": "approved", "created": 2, "reviewed": 2},
        {"id": "r3", "user": "carol", "status": "denied", "created": 3, "reviewed": 3},
        {"id": "r4", "user": "dan", "status": "claimed", "created": 4, "reviewed": 4},
    ])


class TestRegistrationRemoval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self.tmp.name)
        _seed_regs()

    def tearDown(self):
        os.chdir(self._old)
        self.tmp.cleanup()

    def test_remove_single(self):
        r = kr.remove("r3")
        self.assertTrue(r["removed"])
        self.assertEqual(len(kr._registrations), 3)
        self.assertFalse(any(x["id"] == "r3" for x in kr._registrations))

    def test_remove_pending_allowed(self):
        kr.remove("r1")
        self.assertFalse(any(x["id"] == "r1" for x in kr._registrations))

    def test_remove_unknown_404(self):
        with self.assertRaises(kr.RegistrationError):
            kr.remove("nope")

    def test_clear_processed_keeps_pending(self):
        r = kr.clear_processed()
        self.assertEqual(r["removed"], 3)
        self.assertEqual([x["id"] for x in kr._registrations], ["r1"])

    def test_clear_processed_idempotent(self):
        kr.clear_processed()
        self.assertEqual(kr.clear_processed()["removed"], 0)

    def test_remove_persists(self):
        kr.remove("r2")
        kr._loaded = False
        kr._registrations.clear()
        kr._load()
        self.assertFalse(any(x["id"] == "r2" for x in kr._registrations))
        self.assertEqual(len(kr._registrations), 3)


class TestIpHistory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self.tmp.name)
        ku._usage.clear()
        ku._dirty = False
        ku._loaded = True

    def tearDown(self):
        ku._usage.clear()
        os.chdir(self._old)
        self.tmp.cleanup()

    def test_timestamps_and_counts(self):
        ku.record("k1", "1.1.1.1")
        ku.record("k1", "2.2.2.2")
        ku.record("k1", "1.1.1.1")
        ips = ku.ips_for_key("k1")
        self.assertEqual(len(ips), 2)
        a = next(x for x in ips if x["ip"] == "1.1.1.1")
        self.assertEqual(a["count"], 2)
        self.assertGreater(a["first"], 0)
        self.assertGreaterEqual(a["last"], a["first"])
        # most-recent first
        self.assertGreaterEqual(ips[0]["last"], ips[1]["last"])

    def test_unknown_ip_skipped(self):
        ku.record("k3", None)
        ku.record("k3", "unknown")
        ku.record("k3", "")
        self.assertEqual(ku.ips_for_key("k3"), [])

    def test_cap(self):
        for i in range(ku._MAX_IPS + 5):
            ku.record("k2", f"10.0.0.{i}")
        self.assertEqual(len(ku.ips_for_key("k2")), ku._MAX_IPS)

    def test_usage_count_still_tracks(self):
        ku.record("k1", "1.1.1.1")
        ku.record("k1", "1.1.1.1")
        self.assertEqual(ku.usage_for_key("k1")["count"], 2)

    def test_persistence_roundtrip(self):
        ku.record("k1", "1.1.1.1")
        ku.record("k1", "9.9.9.9")
        ku.flush(force=True)
        ku._usage.clear()
        ku._loaded = False
        ku.load()
        ips = ku.ips_for_key("k1")
        self.assertEqual({x["ip"] for x in ips}, {"1.1.1.1", "9.9.9.9"})
        self.assertTrue(all(x["first"] > 0 and x["last"] > 0 for x in ips))

    def test_no_key_no_record(self):
        ku.record(None, "1.1.1.1")
        self.assertEqual(ku._usage, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
