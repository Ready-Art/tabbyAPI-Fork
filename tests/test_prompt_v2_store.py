"""V2 split prompt-cache store (_SplitPromptStore): SSD metadata + HDD data,
no RAM tier, reboot-durable index, model/setting-change invalidation, LRU cap,
duplicate suppression (no GPU/model — fake process group, real files).

Usage: cd tabbyAPI-Fork && python tests/test_prompt_v2_store.py
"""

import json
import os
import pathlib
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from backends.exllamav2.fork_generator import _SplitPromptStore  # noqa: E402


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


def ids_for(pos):
    return torch.arange(pos, dtype=torch.int64).reshape(1, -1)


class TestPromptV2Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.meta = os.path.join(self.tmp.name, "ssd-meta")
        self.data = os.path.join(self.tmp.name, "hdd-data")
        os.makedirs(self.meta)
        os.makedirs(self.data)
        self.pg = FakePG()

    def tearDown(self):
        self.tmp.cleanup()

    def _store(self, fp="fp1", model_key="m1", cap_mb=100):
        return _SplitPromptStore(self.pg, self.meta, self.data, cap_mb,
                                 model_key=model_key, fingerprint=fp)

    def _put(self, store, eid, pos=4096, size=4096, force_disk=False):
        b = make_bundle(eid, size=size)
        b["pos"] = pos
        rec = store.put(b, ids_for(pos), pos, 0, 0, force_disk=force_disk)
        self.assertIsNotNone(rec)
        return rec

    def test_no_ram_tier_bundle_freed(self):
        s = self._store()
        rec = self._put(s, "aaa")  # force_disk=False must STILL go to disk
        self.assertEqual(rec["tier"], "disk")
        self.assertIsNone(rec["bundle"])
        self.assertEqual(s.total, 0)
        self.assertEqual(s.cap, 0)
        self.assertIn("aaa", self.pg.bundles_dropped)
        self.assertEqual(s.disk_total, 4096)

    def test_paths_split_meta_on_ssd_data_on_hdd(self):
        s = self._store()
        self._put(s, "aaa")
        meta_names = set(os.listdir(self.meta))
        data_names = set(os.listdir(self.data))
        self.assertEqual(meta_names, {"index.json", "aaa.ids"})
        self.assertEqual(data_names, {"aaa.r0.pt", "aaa.r1.pt", "aaa.m.pt"})
        with open(os.path.join(self.meta, "index.json")) as f:
            idx = json.load(f)
        self.assertEqual(idx["model_key"], "m1")
        self.assertEqual(idx["fp"], "fp1")
        self.assertIn("aaa", idx["entries"])
        self.assertEqual(idx["entries"]["aaa"]["pos"], 4096)

    def test_index_restored_across_restart(self):
        s1 = self._store()
        self._put(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store()  # "restart": same model + fingerprint
        self.assertIn("aaa", s2.entries)
        rec = s2.entries["aaa"]
        self.assertEqual(rec["tier"], "disk")
        self.assertIsNone(rec["bundle"])
        self.assertTrue(torch.equal(rec["ids"], ids_for(4096)))
        self.assertEqual(rec["pos"], 4096)
        self.assertEqual(s2.disk_total, 4096)
        self.assertIsNotNone(s2.materialize(rec))

    def test_model_change_wipes_both_paths(self):
        s1 = self._store(model_key="m1")
        self._put(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store(model_key="m2")
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.data), [])
        self.assertEqual(os.listdir(self.meta), ["index.json"])

    def test_fingerprint_change_wipes_both_paths(self):
        s1 = self._store(fp="fp1")
        self._put(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store(fp="fp2")
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.data), [])
        self.assertEqual(os.listdir(self.meta), ["index.json"])

    def test_missing_shard_dropped_on_restore(self):
        s1 = self._store()
        self._put(s1, "aaa")
        self._put(s1, "bbb", pos=5000)  # distinct lineage (dedup otherwise)
        s1.release(keep_disk=True)
        os.remove(os.path.join(self.data, "aaa.r1.pt"))
        s2 = self._store()
        self.assertNotIn("aaa", s2.entries)
        self.assertIn("bbb", s2.entries)
        self.assertFalse(any(n.startswith("aaa.") for n in os.listdir(self.data)))
        self.assertFalse(os.path.exists(os.path.join(self.meta, "aaa.ids")))
        with open(os.path.join(self.meta, "index.json")) as f:
            self.assertNotIn("aaa", json.load(f)["entries"])

    def test_orphan_files_cleaned_both_paths(self):
        s1 = self._store()
        self._put(s1, "aaa")
        s1.release(keep_disk=True)
        with open(os.path.join(self.data, "zzz.r0.pt"), "wb") as f:
            f.write(b"orphan")
        with open(os.path.join(self.data, "stale.tmp"), "wb") as f:
            f.write(b"tmp")
        with open(os.path.join(self.meta, "zzz.ids"), "wb") as f:
            f.write(b"orphan")
        with open(os.path.join(self.meta, "stale.tmp"), "wb") as f:
            f.write(b"tmp")
        s2 = self._store()
        self.assertIn("aaa", s2.entries)
        self.assertFalse(any(n.startswith("zzz.") for n in os.listdir(self.data)))
        self.assertFalse(any(n.startswith("zzz.") for n in os.listdir(self.meta)))
        self.assertNotIn("stale.tmp", os.listdir(self.data))
        self.assertNotIn("stale.tmp", os.listdir(self.meta))

    def test_cap_eviction_lru_removes_meta_and_data(self):
        s = self._store(cap_mb=1)  # 1 MB cap
        r1 = self._put(s, "aaa", size=600_000)
        r1["last_used"] -= 100  # make it the coldest
        self._put(s, "bbb", pos=5000, size=600_000)
        self.assertNotIn("aaa", s.entries)
        self.assertIn("bbb", s.entries)
        self.assertFalse(any(n.startswith("aaa.") for n in os.listdir(self.data)))
        self.assertFalse(os.path.exists(os.path.join(self.meta, "aaa.ids")))
        with open(os.path.join(self.meta, "index.json")) as f:
            entries = json.load(f)["entries"]
        self.assertNotIn("aaa", entries)
        self.assertIn("bbb", entries)

    def test_cap_enforced_on_index_restore(self):
        s1 = self._store(cap_mb=1)
        self._put(s1, "aaa", size=600_000)
        s1.release(keep_disk=True)
        s2 = self._store(cap_mb=1)
        s2.disk_cap = 500_000  # simulate a smaller configured cap
        s2._load_disk_index()
        self.assertEqual(len(s2.entries), 0)
        self.assertEqual(os.listdir(self.data), [])

    def test_consume_removes_both_paths(self):
        s = self._store()
        self._put(s, "aaa")
        rec = s.entries["aaa"]
        self.assertIsNotNone(s.materialize(rec))
        s.consume("aaa")
        self.assertEqual(len(s.entries), 0)
        self.assertEqual(os.listdir(self.data), [])
        self.assertEqual(os.listdir(self.meta), ["index.json"])

    def test_duplicate_suppression(self):
        s = self._store()
        self._put(s, "aaa")
        b = make_bundle("bbb", size=4096)
        rec = s.put(b, ids_for(4096), 4096, 0, 0)
        self.assertIsNone(rec)
        self.assertEqual(s.n_dup, 1)
        self.assertIn("bbb", self.pg.bundles_dropped)
        self.assertEqual(len(s.entries), 1)
        self.assertFalse(any(n.startswith("bbb.") for n in os.listdir(self.data)))

    def test_match_on_restored_entries(self):
        s1 = self._store()
        self._put(s1, "aaa")
        s1.release(keep_disk=True)
        s2 = self._store()
        prompt = ids_for(5000)  # continuation sharing the full cached prefix
        m = s2.match(prompt, 512)
        self.assertIsNotNone(m)
        rec, match_len, p = m
        self.assertEqual(rec["id"], "aaa")
        self.assertEqual(match_len, 4096)
        self.assertEqual(p, 4096)

    def test_shutdown_flush_force_disk(self):
        s = self._store()
        rec = self._put(s, "aaa", force_disk=True)
        self.assertEqual(rec["tier"], "disk")
        self.assertIsNone(rec["bundle"])
        s.tier_all_to_disk()  # no RAM entries: no-op, must not raise
        s.release(keep_disk=True)
        s2 = self._store()
        self.assertIn("aaa", s2.entries)

    def test_release_keep_disk_false_wipes_meta(self):
        s = self._store()
        self._put(s, "aaa")
        s.release(keep_disk=False)
        self.assertEqual(os.listdir(self.data), [])
        self.assertEqual(os.listdir(self.meta), [])

    def test_salt_and_lora_isolation_in_match(self):
        s = self._store()
        b = make_bundle("aaa", size=4096)
        b["salt"] = "tenantA"
        rec = s.put(b, ids_for(4096), 4096, 0, 0)
        self.assertIsNotNone(rec)
        self.assertIsNone(s.match(ids_for(5000), 512, salt="tenantB"))
        self.assertIsNotNone(s.match(ids_for(5000), 512, salt="tenantA"))
        self.assertIsNone(s.match(ids_for(5000), 512, salt="tenantA", lora_id=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)