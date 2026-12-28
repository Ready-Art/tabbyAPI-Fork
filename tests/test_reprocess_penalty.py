"""Reprocess-abuse penalty fingerprint regression test (no GPU / no server).

Covers the 2026-12-10 fix: the prompt fingerprint used to include a 1024-token
length bucket, so a growing conversation (the real abuse pattern — a client
re-sends the whole history each turn and fully re-prefills every reply) minted a
fresh fingerprint each reply, reset the strike history, and was NEVER tagged as
an abuser. The 300s reprocess penalty therefore never limited real refills.

The fingerprint is now the 256-token prefix hash ONLY, so strikes accumulate
across turns of the same conversation regardless of length growth, and once the
strike threshold is reached every repeat inside the window is held + deprioritized.

These tests exercise _pq_tag / _pq_key / _pq_held on a bare instance (no GPU init)
and simulate the admission-side strike append that _admit_job performs.

Usage: cd tabbyAPI-Fork && python tests/test_reprocess_penalty.py
(imports fork_generator, which needs exllamav2 + torch — run inside the
deployment venv, e.g. westfox35 ~/exl2work/venv.)
"""

import pathlib
import sys
import time
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch


def _job(n, head_val=7):
    """A job whose first 256 tokens are a fixed prefix (head_val) and whose total
    length is n. Different n with the same head_val = the same conversation grown."""
    head = torch.full((256,), head_val, dtype=torch.long)
    tail = torch.zeros(max(0, n - 256), dtype=torch.long)
    ids = torch.cat([head, tail]).unsqueeze(0)
    return types.SimpleNamespace(input_ids=ids, cancelled=False)


class TestReprocessPenalty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backends.exllamav2 import fork_generator as fg
        cls.fg = fg

    def _gen(self):
        g = self.fg.ExLlamaV2ForkGeneratorAsync.__new__(
            self.fg.ExLlamaV2ForkGeneratorAsync)
        g.reprocess_min_tokens = 1024
        g.reprocess_strikes = 2
        g.reprocess_window_s = 300
        g.reprocess_hold_ms = 5000
        g.reprocess_max_wait_ms = 120000
        g.priority_max_wait_ms = 30000
        g._reprocess_hits = {}
        return g

    def _strike(self, g, fp, t=None):
        """Simulate the admission-side strike append (_admit_job)."""
        hist = g._reprocess_hits.setdefault(fp, [])
        hist.append(time.monotonic() if t is None else t)

    def test_growing_conversation_accumulates_strikes(self):
        g = self._gen()
        # Turn 1: 18000 tok (old bucket 17). Full re-prefill -> strike 1.
        j1 = _job(18000)
        g._pq_tag(j1)
        self.assertIsNotNone(j1._pq_fp)
        self.assertFalse(j1._pq_abuser)
        self._strike(g, j1._pq_fp)
        # Turn 2: 18600 tok (old bucket 18 — a DIFFERENT fingerprint under the bug).
        j2 = _job(18600)
        g._pq_tag(j2)
        self.assertEqual(j2._pq_fp, j1._pq_fp)  # same conversation, same fingerprint
        self.assertFalse(j2._pq_abuser)  # 1 strike < 2
        self._strike(g, j2._pq_fp)
        # Turn 3: 19300 tok (old bucket 18). Threshold reached -> abuser.
        j3 = _job(19300)
        g._pq_tag(j3)
        self.assertEqual(j3._pq_fp, j1._pq_fp)
        self.assertTrue(j3._pq_abuser)

    def test_abuser_held_and_deprioritized(self):
        g = self._gen()
        j = _job(20000)
        g._pq_tag(j)
        self._strike(g, j._pq_fp)
        self._strike(g, j._pq_fp)
        abuser = _job(20500)
        g._pq_tag(abuser)
        self.assertTrue(abuser._pq_abuser)
        # Held briefly right after arrival.
        self.assertTrue(g._pq_held(abuser))
        # Ranks behind well-behaved traffic (cls 2 vs 1).
        normal = _job(500)
        g._pq_tag(normal)
        self.assertFalse(normal._pq_abuser)
        self.assertEqual(g._pq_key(abuser)[0], 2)
        self.assertEqual(g._pq_key(normal)[0], 1)
        self.assertGreater(g._pq_key(abuser), g._pq_key(normal))

    def test_different_prefix_not_penalized(self):
        g = self._gen()
        a = _job(18000, head_val=7)
        g._pq_tag(a)
        self._strike(g, a._pq_fp)
        self._strike(g, a._pq_fp)
        # A genuinely new document (different prefix) is not an abuser.
        b = _job(18000, head_val=9)
        g._pq_tag(b)
        self.assertNotEqual(b._pq_fp, a._pq_fp)
        self.assertFalse(b._pq_abuser)
        self.assertFalse(g._pq_held(b))

    def test_window_expiry_clears_abuser(self):
        g = self._gen()
        j = _job(18000)
        g._pq_tag(j)
        old = time.monotonic() - (g.reprocess_window_s + 10)
        self._strike(g, j._pq_fp, t=old)
        self._strike(g, j._pq_fp, t=old)
        later = _job(18500)
        g._pq_tag(later)
        self.assertFalse(later._pq_abuser)  # strikes older than the window trimmed

    def test_short_prompt_no_fingerprint(self):
        g = self._gen()
        j = _job(512)  # below reprocess_min_tokens
        g._pq_tag(j)
        self.assertIsNone(j._pq_fp)
        self.assertFalse(j._pq_abuser)
        self.assertFalse(g._pq_held(j))

    def test_aux_pass_exempt_from_penalty(self):
        # Best-effort auxiliary one-shot passes (/chat reputation/choices
        # bookkeeping) re-render a bounded transcript window every turn: long
        # enough to fingerprint, but a short stable-prefix re-render is NOT
        # cache-dodging abuse. They must never strike, flag, hold, or deprioritize
        # — otherwise a few turns of bookkeeping penalize the whole chat (the
        # 2026-12-27 "slow after 5-10 replies" report).
        g = self._gen()
        aux = _job(1200)
        aux.aux_pass = True
        g._pq_tag(aux)
        self.assertIsNone(aux._pq_fp)
        self.assertFalse(aux._pq_abuser)
        self.assertFalse(g._pq_held(aux))
        self.assertEqual(g._pq_key(aux)[0], 1)  # normal priority, not cls 2
        # Real abuse traffic sharing the SAME prefix is still penalized.
        normal = _job(1200)  # same head_val=7 prefix as aux
        g._pq_tag(normal)
        self.assertIsNotNone(normal._pq_fp)
        self._strike(g, normal._pq_fp)
        self._strike(g, normal._pq_fp)
        normal2 = _job(1250)  # same prefix, tagged AFTER the strikes landed
        g._pq_tag(normal2)
        self.assertTrue(normal2._pq_abuser)
        self.assertEqual(g._pq_key(normal2)[0], 2)
        # An aux pass arriving after those strikes is still exempt.
        aux2 = _job(1250)
        aux2.aux_pass = True
        g._pq_tag(aux2)
        self.assertIsNone(aux2._pq_fp)
        self.assertFalse(aux2._pq_abuser)
        self.assertFalse(g._pq_held(aux2))
        self.assertEqual(g._pq_key(aux2)[0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
