"""Cold-store match() must only accept lineages the restore path can actually
use: generating at a shared prefix t needs the SWA window
[max(0, t - sw), t] present in the ring that will serve it (final live ring
or prompt-boundary snapshot ring). Accepting on `p > wb` / `match >= snap_wb`
alone wasted a disk read + H2D restore and then re-prefilled everything
(server.log 2026-12-23 05:34: restored 14125 tok, prefilling 12555 new).

Also: make_room() must not spin forever when host RAM headroom is short and
there is no RAM-tier entry to evict (the V2 split store is disk-only).

No GPU/model -- fake process group, real files. Usage:
  cd tabbyAPI-Fork && python tests/test_prompt_cache_match_window.py
"""

import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import backends.exllamav2.fork_generator as fg  # noqa: E402
from backends.exllamav2.fork_generator import _SplitPromptStore  # noqa: E402


class _Cfg:
    sliding_window = 2048


class _Model:
    config = _Cfg()


class FakePG:
    def __init__(self):
        self.model = _Model()
        self.bundles_dropped = []

    def disk_save_bundle(self, bundle, directory):
        eid = bundle["entry_id"]
        for rank in (0, 1):
            with open(os.path.join(directory, f"{eid}.r{rank}.pt"), "wb") as f:
                f.write(b"shard" + bytes([rank]) * 32)
        with open(os.path.join(directory, f"{eid}.m.pt"), "wb") as f:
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


def _ids(n, diverge_at=None, diverge_token=999999):
    ids = torch.arange(n, dtype=torch.int64).reshape(1, -1)
    if diverge_at is not None:
        ids[0, diverge_at] = diverge_token
    return ids


class TestMatchWindow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.meta = os.path.join(self.tmp.name, "ssd-meta")
        self.data = os.path.join(self.tmp.name, "hdd-data")
        os.makedirs(self.meta)
        os.makedirs(self.data)
        self.pg = FakePG()

    def tearDown(self):
        self.tmp.cleanup()

    def _store(self):
        return _SplitPromptStore(self.pg, self.meta, self.data, 100,
                                 model_key="m1", fingerprint="fp1")

    def _put(self, store, eid, ids_len, pos, wb, boundary, snap_wb):
        b = {"entry_id": eid, "bytes": 4096, "pos": pos, "wb": wb,
             "lora_id": 0, "salt": "", "master_flat": None,
             "local_snap": (None, snap_wb, None) if snap_wb is not None else None}
        rec = store.put(b, _ids(ids_len), pos, wb, boundary)
        self.assertIsNotNone(rec)
        return rec

    def test_log_case_divergence_below_snapshot_window_rejected(self):
        # 2026-12-23 05:34: pos=14125, boundary=12563, snap_wb=10259,
        # divergence at 10459 (window [8411, 10459] not in the snapshot ring).
        s = self._store()
        self._put(s, "aaa", 12563, 14125, 11821, 12563, 10259)
        incoming = _ids(12555, diverge_at=10459)
        self.assertIsNone(s.match(incoming, 512))

    def test_boundary_continuation_accepted(self):
        s = self._store()
        self._put(s, "aaa", 12563, 14125, 11821, 12563, 10259)
        incoming = _ids(12564)  # full prompt prefix + 1 new token
        m = s.match(incoming, 512)
        self.assertIsNotNone(m)
        self.assertEqual(m[0]["id"], "aaa")
        self.assertEqual(m[1], 12563)

    def test_final_ring_window_rejected_when_generation_shifted_ring(self):
        s = self._store()
        # Final ring origin 3696; shared prefix 5000 needs window [2952, 5000].
        self._put(s, "aaa", 5500, 6000, 3696, 0, None)
        self.assertIsNone(s.match(_ids(6000, diverge_at=5000), 512))

    def test_final_ring_window_accepted_inside_ring(self):
        s = self._store()
        self._put(s, "aaa", 5950, 6000, 3696, 0, None)
        m = s.match(_ids(6000, diverge_at=5900), 512)
        self.assertIsNotNone(m)
        self.assertEqual(m[1], 5900)

    def test_make_room_returns_false_instead_of_spinning(self):
        s = self._store()
        self._put(s, "aaa", 4096, 4096, 0, 0, None)
        # Host RAM headroom permanently short, entries are disk-only:
        # _evict_coldest can never free host RAM -> must bail out, not hang.
        with mock.patch.object(fg, "_mem_available_bytes", return_value=0), \
             mock.patch.dict(os.environ, {"EXL2_OFFLOAD_RAM_MARGIN_MB": "0"}):
            self.assertFalse(s.make_room(1024))


if __name__ == "__main__":
    unittest.main(verbosity=2)
