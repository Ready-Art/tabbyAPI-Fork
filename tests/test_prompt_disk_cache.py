"""Prompt-cache DISK tier unit test (no GPU / no server).

Exercises _ColdPromptStore's two-tier logic with the REAL TPProcessGroup
serialization methods (disk_save_bundle / disk_load_bundle / drop_offload_bundle)
on a bare instance with workers={} -- so only the master shard file is written,
which is exactly the master-side code path. Worker shard handlers are covered by
the live probe (tests/test_disk_cache_live.py).

Covers: VRAM+DISK and VRAM+RAM+DISK modes, LRU eviction at both tiers, RAM->DISK
tiering, hard caps, identification via the index (no payload reads), materialize
round-trip byte equality, consume/drop file cleanup, init reset (restart/model
change), oversize skip, failure-soft corrupt-file handling, duplicate-lineage
suppression (identical tokens+adapter+state never stored twice).

Usage: cd tabbyAPI-Fork && python tests/test_prompt_disk_cache.py
(needs exllamav2 + torch importable -- run in the deployment venv).
"""

import pathlib
import sys
import tempfile
import time
import unittest
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from backends.exllamav2.fork_generator import _ColdPromptStore
from exllamav2.tp_mp import TPProcessGroup


def fake_pg():
    pg = TPProcessGroup.__new__(TPProcessGroup)
    pg.workers = {}
    return pg


def make_bundle(nbytes=600 * 1024, pos=800, wb=0):
    flat = torch.arange(nbytes, dtype=torch.int64).remainder(251).to(torch.uint8)
    return {
        "entry_id": uuid.uuid4().hex,
        "ranks": {},
        "master_flat": flat,
        "master_meta": (pos, wb, [(0, pos, 2, 4, "h")]),
        "pos": pos, "wb": wb, "lora_id": 0,
        "local_snap": None, "local_gdn": None,
        "shadow": None, "builtin": None,
        "bytes": nbytes,
    }


def make_ids(n=800, head=0):
    ids = torch.arange(n, dtype=torch.long) + 1000
    ids[0] = head          # distinct first token per lineage
    return ids.unsqueeze(0)


class TestDiskTier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.pg = fake_pg()

    def tearDown(self):
        self.tmp.cleanup()

    def store(self, ram_mb=0, disk_mb=3):
        return _ColdPromptStore(self.pg, ram_mb, self.dir, disk_mb,
                                model_key="unit-test")

    def files(self):
        return sorted(p.name for p in pathlib.Path(self.dir).iterdir())

    # ---- VRAM + DISK (no RAM tier) ----

    def test_direct_disk_put_match_materialize_consume(self):
        s = self.store(ram_mb=0, disk_mb=3)
        b = make_bundle()
        ids = make_ids(head=1)
        rec = s.put(b, ids, b["pos"], b["wb"], b["pos"])
        self.assertIsNotNone(rec)
        self.assertEqual(rec["tier"], "disk")
        self.assertIsNone(rec["bundle"])          # host copies freed
        self.assertIsNone(b["master_flat"])
        self.assertEqual(s.total, 0)
        self.assertEqual(s.disk_total, b["bytes"])
        self.assertTrue(any(f.endswith(".m.pt") for f in self.files()))
        self.assertTrue(any(f.endswith(".meta.json") for f in self.files()))
        self.assertTrue(any(f.endswith(".ids") for f in self.files()))
        # Identification uses the index only.
        hit = s.match(make_ids(head=1), 512)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0]["id"], rec["id"])
        # Materialize round-trips the payload bytes exactly.
        got = s.materialize(rec)
        self.assertIsNotNone(got)
        self.assertTrue(torch.equal(
            got["master_flat"],
            torch.arange(b["bytes"], dtype=torch.int64).remainder(251).to(torch.uint8)))
        s.consume(rec["id"])
        self.assertEqual(s.disk_total, 0)
        self.assertEqual(self.files(), [])        # files deleted on consume

    # ---- VRAM + RAM + DISK ----

    def test_ram_eviction_tiers_to_disk(self):
        s = self.store(ram_mb=1, disk_mb=3)       # 1 MB RAM: one 600 KB entry
        b1, b2 = make_bundle(), make_bundle()
        r1 = s.put(b1, make_ids(head=1), b1["pos"], 0, b1["pos"])
        self.assertEqual(r1["tier"], "ram")
        r2 = s.put(b2, make_ids(head=2), b2["pos"], 0, b2["pos"])
        self.assertEqual(r2["tier"], "ram")
        self.assertEqual(r1["tier"], "disk")      # evicted RAM -> DISK, not dropped
        self.assertEqual(s.total, b2["bytes"])
        self.assertEqual(s.disk_total, b1["bytes"])
        got = s.materialize(r1)
        self.assertIsNotNone(got)
        self.assertEqual(got["pos"], b1["pos"])

    def test_match_prefers_ram_on_tie(self):
        s = self.store(ram_mb=3, disk_mb=3)
        b1, b2 = make_bundle(), make_bundle()
        ids = make_ids(head=7)
        # Distinct lineages (dedup keeps both) with an EQUAL 799-token match
        # against the query -- identical lineages can no longer exist twice.
        ids_a = ids.clone(); ids_a[0, -1] += 1
        ids_b = ids.clone(); ids_b[0, -1] += 2
        r1 = s.put(b1, ids_a, b1["pos"], 0, b1["pos"])
        s._persist_to_disk(r1)                    # force one lineage to disk
        s.total -= r1["bytes"]; s.disk_total += r1["bytes"]
        r2 = s.put(b2, ids_b, b2["pos"], 0, b2["pos"])
        self.assertEqual(r2["tier"], "ram")
        hit = s.match(ids, 512)
        self.assertEqual(hit[0]["tier"], "ram")   # cheaper tier wins ties

    # ---- caps + LRU ----

    def test_disk_cap_lru_deletes_oldest(self):
        s = self.store(ram_mb=0, disk_mb=1)       # 1 MB: one 600 KB entry
        b1, b2 = make_bundle(), make_bundle()
        r1 = s.put(b1, make_ids(head=1), b1["pos"], 0, b1["pos"])
        time.sleep(0.01)
        r2 = s.put(b2, make_ids(head=2), b2["pos"], 0, b2["pos"])
        self.assertNotIn(r1["id"], s.entries)     # oldest deleted
        self.assertIn(r2["id"], s.entries)
        self.assertLessEqual(s.disk_total, s.disk_cap)
        self.assertFalse(any(r1["id"] in f for f in self.files()))

    def test_touch_refreshes_lru(self):
        s = self.store(ram_mb=0, disk_mb=1)       # two 400 KB entries fit, three don't
        b1, b2, b3 = (make_bundle(nbytes=400 * 1024) for _ in range(3))
        r1 = s.put(b1, make_ids(head=1), b1["pos"], 0, b1["pos"])
        r2 = s.put(b2, make_ids(head=2), b2["pos"], 0, b2["pos"])
        s.touch(r1)                               # r1 now youngest
        r3 = s.put(b3, make_ids(head=3), b3["pos"], 0, b3["pos"])
        self.assertIn(r1["id"], s.entries)
        self.assertNotIn(r2["id"], s.entries)     # coldest evicted

    def test_oversize_skipped(self):
        s = self.store(ram_mb=1, disk_mb=1)
        b = make_bundle(nbytes=2 * 1024 * 1024)
        rec = s.put(b, make_ids(), b["pos"], 0, b["pos"])
        self.assertIsNone(rec)
        self.assertIsNone(b["master_flat"])       # dropped, not leaked
        self.assertEqual(s.entries, {})

    # ---- reset on restart / model change ----

    def test_init_wipes_previous_session(self):
        s1 = self.store(ram_mb=0, disk_mb=3)
        b = make_bundle()
        s1.put(b, make_ids(), b["pos"], 0, b["pos"])
        self.assertTrue(self.files())
        s2 = self.store(ram_mb=0, disk_mb=3)      # "restart"
        self.assertEqual(s2.entries, {})
        self.assertEqual(s2.disk_total, 0)
        self.assertEqual(self.files(), [])        # stale files wiped

    def test_reset_spares_foreign_files(self):
        foreign = pathlib.Path(self.dir) / "user_data.txt"
        foreign.write_text("keep me")
        self.store(ram_mb=0, disk_mb=3)
        self.assertTrue(foreign.exists())

    # ---- failure-soft ----

    def test_corrupt_shard_materialize_fails_soft(self):
        s = self.store(ram_mb=0, disk_mb=3)
        b = make_bundle()
        rec = s.put(b, make_ids(), b["pos"], 0, b["pos"])
        mfile = pathlib.Path(self.dir) / f"{rec['id']}.m.pt"
        mfile.write_bytes(b"garbage")
        self.assertIsNone(s.materialize(rec))     # no raise
        s.drop(rec["id"], "restore failed")
        self.assertEqual(self.files(), [])

    def test_clear_removes_entries_and_files(self):
        s = self.store(ram_mb=0, disk_mb=3)
        b = make_bundle()
        s.put(b, make_ids(), b["pos"], 0, b["pos"])
        s.clear()
        self.assertEqual(s.entries, {})
        self.assertEqual(self.files(), [])


class TestDuplicateSuppression(unittest.TestCase):
    """Identical cached lineages (same tokens + adapter + cache state) must never
    be stored twice; same prompt with a different generation is a distinct
    lineage and must be kept."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.pg = fake_pg()

    def tearDown(self):
        self.tmp.cleanup()

    def store(self, ram_mb=3, disk_mb=0):
        return _ColdPromptStore(self.pg, ram_mb, self.dir, disk_mb,
                                model_key="unit-test")

    def files(self):
        return sorted(p.name for p in pathlib.Path(self.dir).iterdir())

    def test_duplicate_ram_put_skipped(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        b1 = make_bundle()
        rec1 = s.put(b1, ids, 800, 0, 600)
        self.assertIsNotNone(rec1)
        total_before = s.total
        b2 = make_bundle()  # fresh entry_id, identical content/state
        rec2 = s.put(b2, ids.clone(), 800, 0, 600)
        self.assertIsNone(rec2)
        self.assertEqual(len(s.entries), 1)
        self.assertEqual(s.total, total_before)
        self.assertEqual(s.n_dup, 1)
        self.assertEqual(s.n_offload, 1)
        self.assertEqual(rec1["hits"], 1)  # duplicate refreshes the existing entry

    def test_duplicate_disk_put_writes_no_files(self):
        s = self.store(ram_mb=0, disk_mb=3)
        ids = make_ids(head=1)
        rec1 = s.put(make_bundle(), ids, 800, 0, 600)
        self.assertIsNotNone(rec1)
        files_before = self.files()
        total_before = s.disk_total
        rec2 = s.put(make_bundle(), ids.clone(), 800, 0, 600)
        self.assertIsNone(rec2)
        self.assertEqual(self.files(), files_before)
        self.assertEqual(s.disk_total, total_before)
        self.assertEqual(s.n_dup, 1)

    def test_duplicate_check_is_shape_agnostic(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        s.put(make_bundle(), ids, 800, 0, 600)
        self.assertIsNone(s.put(make_bundle(), ids.reshape(-1), 800, 0, 600))
        self.assertEqual(len(s.entries), 1)

    def test_different_generation_kept(self):
        s = self.store(ram_mb=3)
        ids1 = make_ids(head=1)
        ids2 = make_ids(head=1)
        ids2[0, -1] += 1  # same prompt prefix, different last generated token
        self.assertIsNotNone(s.put(make_bundle(), ids1, 800, 0, 600))
        self.assertIsNotNone(s.put(make_bundle(), ids2, 800, 0, 600))
        self.assertEqual(len(s.entries), 2)
        self.assertEqual(s.n_dup, 0)

    def test_different_lora_kept(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        s.put(make_bundle(), ids, 800, 0, 600)
        b2 = make_bundle()
        b2["lora_id"] = 1
        self.assertIsNotNone(s.put(b2, ids.clone(), 800, 0, 600))
        self.assertEqual(len(s.entries), 2)

    def test_different_pos_kept(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        s.put(make_bundle(), ids, 800, 0, 600)
        self.assertIsNotNone(s.put(make_bundle(), ids.clone(), 799, 0, 600))
        self.assertEqual(len(s.entries), 2)

    def test_different_prompt_boundary_kept(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        s.put(make_bundle(), ids, 800, 0, 600)
        self.assertIsNotNone(s.put(make_bundle(), ids.clone(), 800, 0, 700))
        self.assertEqual(len(s.entries), 2)

    def test_different_snapshot_kept(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        s.put(make_bundle(), ids, 800, 0, 600)
        b2 = make_bundle()
        b2["local_snap"] = (None, 0)  # snap_wb 0 != None
        self.assertIsNotNone(s.put(b2, ids.clone(), 800, 0, 600))
        self.assertEqual(len(s.entries), 2)

    def test_duplicate_never_evicts(self):
        s = self.store(ram_mb=1, disk_mb=0)  # cap fits ONE 600 KB bundle
        ids1 = make_ids(head=1)
        ids2 = make_ids(head=2)
        s.put(make_bundle(), ids1, 800, 0, 600)
        s.put(make_bundle(), ids2, 800, 0, 600)  # evicts ids1
        self.assertEqual(len(s.entries), 1)
        evicts_before = s.n_evict
        self.assertIsNone(s.put(make_bundle(), ids2.clone(), 800, 0, 600))
        self.assertEqual(s.n_evict, evicts_before)  # duplicate displaced nothing
        self.assertEqual(len(s.entries), 1)

    def test_store_again_after_consume(self):
        s = self.store(ram_mb=3)
        ids = make_ids(head=1)
        rec1 = s.put(make_bundle(), ids, 800, 0, 600)
        s.consume(rec1["id"])
        rec2 = s.put(make_bundle(), ids.clone(), 800, 0, 600)
        self.assertIsNotNone(rec2)
        self.assertEqual(s.n_dup, 0)
        self.assertEqual(len(s.entries), 1)


class TestTenantSalt(unittest.TestCase):
    """Per-tenant prefix-cache isolation: lineages share ONLY within the same
    cache_salt. Cross-tenant requests must never match (no TTFT probing leak),
    and dedup must not merge distinct tenants. Empty salt = default namespace
    (backward compatible)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.pg = fake_pg()

    def tearDown(self):
        self.tmp.cleanup()

    def store(self, ram_mb=3, disk_mb=0):
        return _ColdPromptStore(self.pg, ram_mb, self.dir, disk_mb,
                                model_key="unit-test")

    def test_same_salt_matches(self):
        s = self.store()
        b = make_bundle(); b["salt"] = "tenantA"
        rec = s.put(b, make_ids(head=1), 800, 0, 600)
        self.assertIsNotNone(rec)
        hit = s.match(make_ids(head=1), 512, salt="tenantA")
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0]["id"], rec["id"])

    def test_cross_salt_isolated(self):
        s = self.store()
        b = make_bundle(); b["salt"] = "tenantA"
        s.put(b, make_ids(head=1), 800, 0, 600)
        # Different tenant, and the default namespace, must NOT hit tenantA's lineage.
        self.assertIsNone(s.match(make_ids(head=1), 512, salt="tenantB"))
        self.assertIsNone(s.match(make_ids(head=1), 512, salt=""))
        self.assertIsNone(s.match(make_ids(head=1), 512))  # default salt=""

    def test_default_salt_backward_compat(self):
        s = self.store()
        b = make_bundle()  # no "salt" key -> ""
        rec = s.put(b, make_ids(head=1), 800, 0, 600)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["salt"], "")
        self.assertIsNotNone(s.match(make_ids(head=1), 512))  # default matches

    def test_dedup_respects_salt(self):
        s = self.store()
        ids = make_ids(head=1)
        b1 = make_bundle(); b1["salt"] = "tenantA"
        b2 = make_bundle(); b2["salt"] = "tenantB"
        self.assertIsNotNone(s.put(b1, ids, 800, 0, 600))
        # Identical tokens+state but DIFFERENT tenant -> distinct lineage, kept.
        self.assertIsNotNone(s.put(b2, ids.clone(), 800, 0, 600))
        self.assertEqual(len(s.entries), 2)
        self.assertEqual(s.n_dup, 0)
        # Same tenant again -> duplicate suppressed.
        b3 = make_bundle(); b3["salt"] = "tenantA"
        self.assertIsNone(s.put(b3, ids.clone(), 800, 0, 600))
        self.assertEqual(s.n_dup, 1)
        self.assertEqual(len(s.entries), 2)

    def test_lora_and_salt_combined(self):
        s = self.store()
        b1 = make_bundle(); b1["salt"] = "tenantA"; b1["lora_id"] = 0
        b2 = make_bundle(); b2["salt"] = "tenantA"; b2["lora_id"] = 1
        s.put(b1, make_ids(head=1), 800, 0, 600)
        s.put(b2, make_ids(head=1), 800, 0, 600)
        self.assertEqual(len(s.entries), 2)
        self.assertIsNotNone(s.match(make_ids(head=1), 512, lora_id=0, salt="tenantA"))
        self.assertIsNotNone(s.match(make_ids(head=1), 512, lora_id=1, salt="tenantA"))
        self.assertIsNone(s.match(make_ids(head=1), 512, lora_id=0, salt="tenantB"))
        self.assertIsNone(s.match(make_ids(head=1), 512, lora_id=1, salt=""))

    def test_disk_meta_carries_salt(self):
        import json
        s = self.store(ram_mb=0, disk_mb=3)
        b = make_bundle(); b["salt"] = "tenantA"
        rec = s.put(b, make_ids(head=1), 800, 0, 600)
        self.assertEqual(rec["tier"], "disk")
        meta = json.loads(pathlib.Path(self.dir, f"{rec['id']}.meta.json").read_text())
        self.assertEqual(meta["salt"], "tenantA")
        # Disk-tier match still isolates by salt.
        self.assertIsNotNone(s.match(make_ids(head=1), 512, salt="tenantA"))
        self.assertIsNone(s.match(make_ids(head=1), 512, salt="tenantB"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
