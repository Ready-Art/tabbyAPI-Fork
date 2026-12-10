"""Persistent disk prompt-cache tier: index restore across restarts, fingerprint
invalidation, shutdown flush semantics (no GPU/model — fake process group).

Usage: cd tabbyAPI-Fork && python tests/test_prompt_disk_persist.py
"""

import os
import pathlib
import sys
import tempfile
import time
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from backends.exllamav2.fork_generator import _ColdPromptStore  # noqa: E402


class FakePG:
    """In-memory stand-in for the TP process group's disk/bundle plumbing.
    'Shards' are tiny real files so index validation exercises real paths."""

    def __init__(self):
        self.bundles_dropped = []

    def disk_save_bundle(self, bundle, directory):
        eid = bundle["entry_id"]
        for rank in (0, 1):
            p = os.path.join(directory, f"{eid}.r{rank}.pt")
            with open(p, "wb") as f:
                f.write(b"shard" + bytes([rank]) * 32)
        p = os.path.join(directory, f"{eid}.m.pt")
        with open(p, "wb") as f:
            f.write(b"master" * 16)
        return True

    def disk_load_bundle(self, eid, directory, rec):
        return {"entry_id": eid, "bytes": rec["bytes"], "master_flat": None}

    def disk_delete_files(self, eid, directory):
        import glob
        for p in glob.glob(os.path.join(directory, f"{eid}.*")):
            os.remove(p)

    def drop_offload_bundle(self, bundle):
        self.bundles_dropped.append(bundle.get("entry_id"))


def make_bundle(eid, size=4096):
    return {"entry_id": eid, "bytes": size, "pos": 4096, "wb": 0,
            "lora_id": 0, "salt": "", "master_flat": None}


class TestPromptDiskPersist(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.pg = FakePG()

    def tearDown(self):
        self.tmp.cleanup()

    def _store(self, persist=True, fp="fp1", model_key="m1", cap_mb=100):
        return _ColdPromptStore(self.pg, 0, self.dir, cap_mb,
                                model_key=model_key, persist=persist,
                                fingerprint=fp)

    def _put_disk(self, store, eid, ids=None, pos=4096):
        ids = ids if ids is not None else torch.arange(pos, dtype=torch.int64).reshape(1, -1)
        b = make_bundle(eid, size=4096)
        b["pos"] = pos
        rec = store.put(b, ids, pos, 0, 0, force_disk=True)
        self.assertIsNotNone(rec)
        return rec

    def test_index_restored_across_restart(self):
        s1 = self._store()
        ids = torch.arange(4096, dtype=torch.int64).reshape(1, -1)
        self._put_disk(s1, "aaa", ids=ids)
        s1.release(keep_disk=True)
        # "Restart": new store, same model + fingerprint.
        s2 = self._store()
        self.assertIn("aaa", s2.entries)
        rec = s2.entries["aaa"]
        self.assertEqual(rec["tier"], "disk")
        self.assertIsNone(rec["bundle"])
        self.assertTrue(torch.equal(rec["ids"], ids))
        self.assertEqual(rec["pos"], 4096)
        self.assertEqual(s2.disk_total, 4096)
        # Restorable through the normal materialize path.
        self.assertIsNotNone(s2.materialize(rec))

    def test_fingerprint_change_invalidates(self):
        s1 = self._store(fp="fp1")
        self._put_disk(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store(fp="fp2")
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_model_change_invalidates(self):
        s1 = self._store(model_key="m1")
        self._put_disk(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store(model_key="m2")
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_ephemeral_mode_still_wipes(self):
        s1 = self._store()
        self._put_disk(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store(persist=False)
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_corrupt_or_missing_shard_dropped(self):
        s1 = self._store()
        self._put_disk(s1, "aaa")
        # Distinct lineage (different pos/ids) -- identical ones are deduped.
        self._put_disk(s1, "bbb", pos=5000)
        s1.release(keep_disk=True)
        os.remove(os.path.join(self.dir, "aaa.r1.pt"))
        s2 = self._store()
        self.assertNotIn("aaa", s2.entries)
        self.assertIn("bbb", s2.entries)
        self.assertFalse(any(n.startswith("aaa.") for n in os.listdir(self.dir)))

    def test_orphan_files_cleaned(self):
        s1 = self._store()
        self._put_disk(s1, "aaa")
        s1.release(keep_disk=True)
        with open(os.path.join(self.dir, "zzz.r0.pt"), "wb") as f:
            f.write(b"orphan")
        with open(os.path.join(self.dir, "stale.tmp"), "wb") as f:
            f.write(b"tmp")
        s2 = self._store()
        names = os.listdir(self.dir)
        self.assertFalse(any(n.startswith("zzz.") for n in names))
        self.assertNotIn("stale.tmp", names)

    def test_cap_enforced_on_restore(self):
        s1 = self._store(cap_mb=1)  # 1 MB cap
        # Two ~600 KB lineages fit together at write time? 600k*2 > 1MB -> the
        # second write evicts the first. Use sizes that fit at write but exceed
        # the cap after a cap SHRINK on restart.
        b = make_bundle("aaa", size=600_000)
        rec = s1.put(b, torch.arange(4096, dtype=torch.int64).reshape(1, -1),
                     4096, 0, 0, force_disk=True)
        self.assertIsNotNone(rec)
        s1.release(keep_disk=True)
        s2 = self._store(cap_mb=1)
        s2.disk_cap = 500_000  # simulate a smaller configured cap
        s2._load_disk_index()
        self.assertEqual(len(s2.entries), 0)

    def test_tier_all_to_disk_hottest_first(self):
        s = self._store(cap_mb=100)
        # Two RAM entries (RAM cap 0 in _store -> put with force_disk=False goes
        # to disk; build RAM entries manually via a RAM-cap store).
        s_ram = _ColdPromptStore(self.pg, 100, self.dir, 100,
                                 model_key="m1", persist=True, fingerprint="fp1")
        ids = torch.arange(4096, dtype=torch.int64).reshape(1, -1)
        ids2 = torch.arange(5000, dtype=torch.int64).reshape(1, -1)
        r1 = s_ram.put(make_bundle("cold", 4096), ids, 4096, 0, 0)
        r2 = s_ram.put(make_bundle("hot", 4096), ids2, 5000, 0, 0)
        self.assertEqual(r1["tier"], "ram")
        self.assertIsNotNone(r2)
        r1["last_used"] = time.monotonic() - 100
        r2["last_used"] = time.monotonic()
        # Shrink disk cap so only ONE fits: the HOT one must survive.
        s_ram.disk_cap = 5000
        s_ram.tier_all_to_disk()
        tiers = {eid: r["tier"] for eid, r in s_ram.entries.items()}
        self.assertEqual(tiers.get("hot"), "disk")
        self.assertNotIn("cold", s_ram.entries)

    def test_release_keeps_disk_files(self):
        s = self._store()
        self._put_disk(s, "aaa")
        s.release(keep_disk=True)
        self.assertTrue(any(n.startswith("aaa.") for n in os.listdir(self.dir)))
        s2 = self._store()
        self.assertIn("aaa", s2.entries)

    def test_match_works_on_restored_entries(self):
        s1 = self._store()
        ids = torch.arange(4096, dtype=torch.int64).reshape(1, -1)
        self._put_disk(s1, "aaa", ids=ids)
        s1.release(keep_disk=True)
        s2 = self._store()
        # A continuation prompt sharing the full cached prefix matches.
        prompt = torch.arange(5000, dtype=torch.int64).reshape(1, -1)
        m = s2.match(prompt, 512)
        self.assertIsNotNone(m)
        rec, match_len, p = m
        self.assertEqual(rec["id"], "aaa")
        self.assertEqual(match_len, 4096)


if __name__ == "__main__":
    unittest.main(verbosity=2)
