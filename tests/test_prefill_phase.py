"""Consolidated prefill phase unit test (no GPU / no server).

Covers the 2026-12-03 scheduler change (user order: stop interleaving prefill
chunks into active decode rounds; batch prefills together):
  * _batch_scheduler admits queued jobs back-to-back as ONE prefill phase, and
    jobs arriving DURING the phase join it -- no decode round runs between
    admissions; decode resumes only after the phase.
  * A job arriving during decode starts a fresh phase after the current round.
  * _admit_job default (EXL2_PREFILL_DECODE_INTERLEAVE=0): full chunk_size
    steps, NO decode rounds mid-prefill even with other slots active.
  * Legacy opt-in (>0): capped steps + a decode round after each step.

Usage: cd tabbyAPI-Fork && python tests/test_prefill_phase.py
(Imports fork_generator / exllamav2 -- run inside the deployment venv,
e.g. westfox35 ~/exl2work/venv.)
"""

import os
import pathlib
import queue
import sys
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from backends.exllamav2 import fork_generator as fg


class FakeSlot:
    def __init__(self):
        self.active = False
        self.job = None
        self.cache_valid = False
        self.cached_ids = None
        self.cached_pos = 0
        self.cached_lora = 0
        self.hits = 0
        self.last_used = 0.0
        self.cached_tokens = 0
        self.prompt_boundary = 0
        self.state = None


def make_job(n, name):
    return types.SimpleNamespace(
        input_ids=torch.ones((1, n), dtype=torch.long),
        cancelled=False,
        abort_event=threading.Event(),
        identifier=name,
        request_id=name,
        lora_id=0,
        queue=queue.Queue(),
        gen_settings=None,
        min_new_tokens=0,
        max_new_tokens=16,
    )


class TestConsolidatedPhase(unittest.TestCase):
    def _generator(self, events):
        g = fg.ExLlamaV2ForkGeneratorAsync.__new__(
            fg.ExLlamaV2ForkGeneratorAsync)
        g._bq = queue.Queue()
        g._batch_slots = [FakeSlot() for _ in range(4)]
        g.max_batch = 4
        g.priority_queue = True
        g.batch_window_ms = 20
        g.priority_preempt = False
        g.mtp_window = 3
        g.tp_group = object()
        g.mtp_drafter = None
        g.tokenizer = None
        g._loop = types.SimpleNamespace(
            call_soon_threadsafe=lambda fn, *a: fn(*a))
        g._mp_mtp_eligible = lambda j: True
        g._pq_tag = lambda j: None
        g._pq_held = lambda j: False
        g._pq_key = lambda j: j.input_ids.shape[-1]
        g._choose_slot = lambda slots, free, j: free[0]
        g._vram_admit_ok = lambda slots: True
        g._finish_slot = mock.Mock()

        def fake_admit(job, slot, r, driver, slots, pending=None):
            events.append(("admit", job.identifier))
            slot.job = job
            slot.active = True
            if job.identifier == "A":
                # B and C arrive WHILE A's prefill runs -> must join the phase.
                g._bq.put(make_job(200, "B"))
                g._bq.put(make_job(300, "C"))

        def fake_round(slots, driver):
            events.append(("round", sum(1 for s in slots if s.active)))
            if sum(1 for e in events if e[0] == "round") == 1:
                # D arrives during decode -> next round, then a fresh phase.
                g._bq.put(make_job(150, "D"))
            else:
                g._bq.put(None)  # shut down after the second round

        g._admit_job = fake_admit
        g._batch_decode_round_safe = fake_round
        return g

    def test_phase_batches_arrivals_and_decode_waits(self):
        events = []
        g = self._generator(events)
        with mock.patch("exllamav2.mtp_mp.MTPMPBatchDriver",
                        lambda *a, **k: types.SimpleNamespace()):
            g._bq.put(make_job(100, "A"))
            g._batch_scheduler()

        admits = [e[1] for e in events if e[0] == "admit"]
        # A, then mid-phase arrivals B (200) and C (300) shortest-first, all
        # BEFORE any decode round; D (arriving during decode) gets its own phase.
        self.assertEqual(admits, ["A", "B", "C", "D"])
        kinds = [e[0] for e in events]
        self.assertEqual(kinds, ["admit", "admit", "admit", "round",
                                 "admit", "round"])
        self.assertEqual(events[3][1], 3)  # first round decodes all three
        self.assertEqual(events[5][1], 4)  # second round decodes all four


class TestNoInterleaveDefault(unittest.TestCase):
    def _setup(self, n=5000, chunk=2048):
        g = fg.ExLlamaV2ForkGeneratorAsync.__new__(
            fg.ExLlamaV2ForkGeneratorAsync)
        g.max_reprocess_tokens = 0
        g.offload_enabled = False
        g._hybrid = False
        g.priority_queue = False
        g.mtp_window = 3
        g.tokenizer = None
        g._vram_watch = mock.Mock()
        g._batch_decode_round_safe = mock.Mock()
        pg = types.SimpleNamespace(
            cache=types.SimpleNamespace(
                seq_lens=[0] * 4, max_seq_len=100000, window_begs=[0] * 4),
            config=types.SimpleNamespace(max_input_len=chunk),
            model=types.SimpleNamespace(
                config=types.SimpleNamespace(sliding_window=0)),
            prefill_staging_begin=mock.Mock(),
            prefill_staging_end=mock.Mock(),
            forward_row=mock.Mock(),
            forward_state_row=mock.Mock(
                return_value=(torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))),
            abort_flag=types.SimpleNamespace(clear=mock.Mock()),
            mtp_reset_row=mock.Mock(),
            set_row_lora=mock.Mock(),
            snapshot_prompt_ring_row=mock.Mock(),
        )
        g.tp_group = pg
        driver = types.SimpleNamespace(
            drafter=types.SimpleNamespace(), begin_row=mock.Mock())
        slots = [FakeSlot() for _ in range(4)]
        slots[1].active = True  # another slot is decoding
        slots[1].job = make_job(10, "other")
        job = make_job(n, "P")
        return g, pg, driver, slots, job

    def _run(self, env_extra):
        env = {k: v for k, v in os.environ.items()
               if k != "EXL2_PREFILL_DECODE_INTERLEAVE"}
        env["EXL2_BATCH_KV_CLONE"] = "0"
        env.update(env_extra)
        g, pg, driver, slots, job = self._setup()
        fake_state = lambda j, t0, t1: types.SimpleNamespace(
            stop_tokens=[], seq_ids=torch.zeros((1, 0), dtype=torch.long))
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(fg, "_BatchJobState", fake_state):
            g._admit_job(job, slots[0], 0, driver, slots)
        return g, pg, driver, slots

    def test_default_full_chunks_no_decode_rounds(self):
        g, pg, driver, slots = self._run({})
        g._batch_decode_round_safe.assert_not_called()
        widths = [c.args[1].shape[-1] for c in pg.forward_row.call_args_list]
        self.assertEqual(widths, [2048, 2048])
        last = pg.forward_state_row.call_args.args[1].shape[-1]
        self.assertEqual(last, 5000 - 4096)
        self.assertTrue(slots[0].active)
        driver.begin_row.assert_called_once()

    def test_optin_interleave_preserved(self):
        g, pg, driver, slots = self._run(
            {"EXL2_PREFILL_DECODE_INTERLEAVE": "512"})
        widths = [c.args[1].shape[-1] for c in pg.forward_row.call_args_list]
        self.assertEqual(widths, [512] * 9)
        last = pg.forward_state_row.call_args.args[1].shape[-1]
        self.assertEqual(last, 5000 - 9 * 512)
        # A decode round after every step (10 steps), other slot active.
        self.assertEqual(g._batch_decode_round_safe.call_count, 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
