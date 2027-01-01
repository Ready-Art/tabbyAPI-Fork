"""BeaverNet-only inflight admission cap unit test (no GPU / no server).

Covers try_reserve(is_beavernet=...):
  * BeaverNet requests capped at min(max_inflight, max_batch-1) concurrent, so
    at least one batch slot is ALWAYS free for local traffic.
  * Local requests use the full batch capacity, unaffected by the BeaverNet cap
    (a busy BeaverNet job never starves a local request).
  * cap 0 (off) => BeaverNet shares the generic gate exactly as before.

Usage: cd tabbyAPI-Fork && python tests/test_beavernet_inflight_cap.py
(Imports fork_generator, which needs exllamav2 + torch -- run in the deploy venv.)
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


class TestBeaverNetInflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backends.exllamav2 import fork_generator as fg
        cls.fg = fg

    def _gen(self, max_batch, max_inflight, busy=0, bn_busy=0):
        g = self.fg.ExLlamaV2ForkGeneratorAsync.__new__(
            self.fg.ExLlamaV2ForkGeneratorAsync)
        g._closed = False
        g.max_batch = max_batch
        g._bn_max_inflight = max(0, int(max_inflight))
        g._bn_cap = (min(g._bn_max_inflight, max_batch - 1)
                     if g._bn_max_inflight > 0 else 0)
        g._admission_reservations = {}
        g._bn_reservations = {}
        g._busy_count = lambda: busy
        g._bn_busy_count = lambda: bn_busy
        return g

    def test_beavernet_capped_at_inflight(self):
        g = self._gen(max_batch=4, max_inflight=1)
        self.assertTrue(g.try_reserve("b1", is_beavernet=True))   # 1st BN ok
        self.assertFalse(g.try_reserve("b2", is_beavernet=True))  # 2nd BN over cap

    def test_local_not_starved_by_beavernet(self):
        # 1 BN job busy in a 2-slot batch: a local request still gets the free slot.
        g = self._gen(max_batch=2, max_inflight=1, busy=1, bn_busy=1)
        self.assertTrue(g.try_reserve("local1", is_beavernet=False))
        # BN cannot take the last slot (cap 1 already busy).
        self.assertFalse(g.try_reserve("bn2", is_beavernet=True))

    def test_local_uses_full_capacity(self):
        g = self._gen(max_batch=2, max_inflight=1, busy=0, bn_busy=0)
        self.assertTrue(g.try_reserve("l1", is_beavernet=False))
        self.assertTrue(g.try_reserve("l2", is_beavernet=False))
        self.assertFalse(g.try_reserve("l3", is_beavernet=False))  # batch full

    def test_cap_bounded_by_batch_minus_one(self):
        # max_inflight larger than batch-1 is clamped so local keeps a slot.
        g = self._gen(max_batch=2, max_inflight=8)
        self.assertEqual(g._bn_cap, 1)
        self.assertTrue(g.try_reserve("b1", is_beavernet=True))
        self.assertFalse(g.try_reserve("b2", is_beavernet=True))

    def test_single_batch_beavernet_cannot_share(self):
        # batch=1 -> bn_cap 0: BN cannot share the only slot (needs batch>=2).
        g = self._gen(max_batch=1, max_inflight=1)
        self.assertEqual(g._bn_cap, 0)
        self.assertFalse(g.try_reserve("b1", is_beavernet=True))
        self.assertTrue(g.try_reserve("l1", is_beavernet=False))

    def test_cap_off_shares_generic_gate(self):
        g = self._gen(max_batch=2, max_inflight=0, busy=0, bn_busy=0)
        self.assertTrue(g.try_reserve("b1", is_beavernet=True))
        self.assertTrue(g.try_reserve("b2", is_beavernet=True))
        self.assertFalse(g.try_reserve("b3", is_beavernet=True))  # generic batch full

    def test_release_frees_beavernet_capacity(self):
        g = self._gen(max_batch=4, max_inflight=1)
        self.assertTrue(g.try_reserve("b1", is_beavernet=True))
        self.assertFalse(g.try_reserve("b2", is_beavernet=True))
        g.release_reservation("b1")
        self.assertTrue(g.try_reserve("b2", is_beavernet=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
