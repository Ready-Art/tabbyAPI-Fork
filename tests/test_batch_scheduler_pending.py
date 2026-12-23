"""
GPU-free regression tests for the MP batch scheduler's pending-list handling.

Bug (2026-12-23, web chat):
    ValueError: list.remove(x): x not in list
    ... fork_generator.py, _batch_scheduler, `pending.remove(j)` (serial
    fallthrough after the batched-prefill attempt)

The batched-prefill attempt removes each candidate from ``pending`` before
calling ``_admit_job``. When ``_admit_job`` admitted serially (DFlash) it
appended no batched plan, and when it raised the job was already removed --
either way ``plans`` stayed empty and the serial fallthrough tried to remove
``eligible[0]`` a second time, aborting the whole chat completion via
``close() -> stop_scheduler()``.

These tests stub the exllamav2 / common modules, drive the real
``_batch_scheduler`` with fake slots/jobs, and assert the scheduler now
rebuilds its candidate list instead of raising or double-admitting.

Run:  python3 -m pytest tests/test_batch_scheduler_pending.py -v
"""

import importlib.util
import os
import queue
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

_HERE = Path(__file__).resolve()
_MODULE_PATH = _HERE.parent.parent / "backends" / "exllamav2" / "fork_generator.py"


def _install_stubs():
    """Stub every non-torch import of fork_generator.py."""
    if "fork_generator_under_test" in sys.modules:
        return

    class _Logger:
        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

        def error(self, *a, **k):
            pass

    class _Settings:
        pass

    class _Sampler:
        Settings = _Settings

    class _Driver:
        """Stand-in for MTPMPBatchDriver: remembers its drafter (the real
        driver exposes ``.drafter``; the scheduler checks it for the
        built-in-MTP ``prefill_target_row`` marker)."""

        def __init__(self, tp_group, drafter, window=None, heal=True):
            self.tp_group = tp_group
            self.drafter = drafter
            self.window = window
            self.heal = heal

    def _mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    _mod("common")
    _mod("common.errors", FullReprocessExceededError=type(
        "FullReprocessExceededError", (Exception,), {}))
    _mod("common.logger", xlogger=_Logger())

    _mod("exllamav2", ExLlamaV2Tokenizer=type("ExLlamaV2Tokenizer", (), {}))
    _mod("exllamav2.ext", exllamav2_ext=SimpleNamespace())
    _mod("exllamav2.generator",
         ExLlamaV2Sampler=_Sampler,
         ExLlamaV2StreamingGenerator=type("ExLlamaV2StreamingGenerator", (), {}))
    _mod("exllamav2.generator.filters",
         ExLlamaV2Filter=type("ExLlamaV2Filter", (), {}))
    _mod("exllamav2.mtp_mp", MTPMPBatchDriver=_Driver)


def _load_module():
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        "fork_generator_under_test", _MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fork_generator_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


def _make_job(name, n_tokens=10):
    j = SimpleNamespace()
    j.request_id = name
    j.identifier = name
    j.input_ids = torch.zeros((1, n_tokens), dtype=torch.long)
    j.cancelled = False
    j.banned_strings = None
    j.queue = SimpleNamespace(put_nowait=lambda *a, **k: None)
    return j


def _make_slot():
    return SimpleNamespace(active=False, job=None, cache_valid=False)


def _make_fake_self(jobs, admit_job, batched_prefill=None):
    """A minimal stand-in for ExLlamaV2ForkGeneratorAsync for _batch_scheduler.

    The queue is preloaded with the jobs followed by the None shutdown
    sentinel, exactly as the async worker enqueues them.
    """
    bq = queue.Queue()
    for j in jobs:
        bq.put(j)
    # No None sentinel preloaded: the real worker only enqueues None on
    # close(), after jobs have been admitted. Preloading it here would make
    # the scheduler's initial drain see shutdown before any admission.

    fake = SimpleNamespace()
    fake.tp_group = SimpleNamespace()
    fake.mtp_drafter = SimpleNamespace(drafter=SimpleNamespace(), is_dflash=False)
    fake.mtp_window = 0
    # Three slots for two jobs: after a serial admission the fallthrough
    # still sees a free slot, so the old code reached pending.remove()
    # instead of bailing out on "no free slot" first.
    fake._batch_slots = [_make_slot(), _make_slot(), _make_slot()]
    fake._bq = bq
    fake.priority_queue = True
    fake.batch_window_ms = 0
    fake.max_batch = 4
    fake.reprocess_hold_ms = 0
    fake.priority_max_wait_ms = 0
    fake.reprocess_max_wait_ms = 0
    fake.reprocess_min_tokens = 10 ** 9
    fake.reprocess_strikes = 99
    fake.reprocess_window_s = 300
    fake._reprocess_hits = {}
    fake.put_calls = []
    fake.finished = []
    fake._shutdown_queued = False
    fake._loop = SimpleNamespace(call_soon_threadsafe=lambda *a, **k: None)

    def _enqueue_shutdown_once():
        # Simulate close() arriving once the jobs have been handled.
        if not fake._shutdown_queued:
            fake._shutdown_queued = True
            bq.put(None)

    def _put(job, exc):
        fake.put_calls.append((job, exc))
        _enqueue_shutdown_once()

    fake._put = _put
    fake._vram_admit_ok = lambda slots: True
    fake._choose_slot = lambda slots, free, job: free[0]
    fake._mp_mtp_eligible = lambda job: True
    fake._pq_held = lambda job: False

    def _pq_tag(j):
        if not hasattr(j, "_pq_arrival"):
            j._pq_arrival = 0.0
            j._pq_len = int(j.input_ids.shape[-1])
            j._pq_fp = None
            j._pq_abuser = False

    def _pq_key(j, now=None):
        return (0, getattr(j, "_pq_len", 1 << 30), getattr(j, "_pq_arrival", 0.0))

    fake._pq_tag = _pq_tag
    fake._pq_key = _pq_key
    fake._admit_job = admit_job

    def _decode_round_safe(slots, driver):
        # Finish every active slot in one round, like a completed decode.
        for s in slots:
            if s.active:
                fake.finished.append(s.job)
                s.active = False
                s.job = None
        _enqueue_shutdown_once()
        return 1

    fake._batch_decode_round_safe = _decode_round_safe
    fake._finish_slot = lambda slots, i, driver, reason, **k: fake.finished.append(
        slots[i].job)
    fake._batched_prefill = batched_prefill or (
        lambda plans, slots, driver: None)
    return fake


class PendingDiscardTests(unittest.TestCase):
    def test_absent_job_returns_false_instead_of_raising(self):
        pending = [_make_job("a"), _make_job("b")]
        self.assertFalse(mod._pending_discard(pending, _make_job("c")))
        self.assertEqual(len(pending), 2)

    def test_present_job_removed_by_identity(self):
        a, b = _make_job("a"), _make_job("b")
        pending = [a, b]
        self.assertTrue(mod._pending_discard(pending, a))
        self.assertEqual(pending, [b])

    def test_identity_not_equality(self):
        # Two distinct objects that compare equal: only the exact object
        # passed in may be removed (list.remove would take the first).
        class AlwaysEqual:
            def __eq__(self, other):
                return True

            __hash__ = object.__hash__

        first, second = AlwaysEqual(), AlwaysEqual()
        pending = [first, second]
        self.assertTrue(mod._pending_discard(pending, second))
        self.assertEqual(pending, [first])


class BatchSchedulerPendingTests(unittest.TestCase):
    def test_batched_admissions_all_raise_no_valueerror(self):
        """Batched attempt removes both jobs, both admissions raise, plans
        stays empty: the serial fallthrough must not re-remove eligible[0]."""
        j1, j2 = _make_job("j1"), _make_job("j2")
        admit_calls = []

        def admit_job(job, slot, r, driver, slots, pending=None, batch_ctx=None):
            admit_calls.append(job)
            raise RuntimeError("admission boom")

        fake = _make_fake_self([j1, j2], admit_job)
        # Must return normally (shutdown via the None sentinel), not raise.
        mod.ExLlamaV2ForkGeneratorAsync._batch_scheduler(fake)
        # Each job attempted exactly once, in the batched attempt only.
        self.assertEqual(admit_calls, [j1, j2])
        self.assertEqual([j for j, _ in fake.put_calls], [j1, j2])

    def test_serial_admission_inside_batched_attempt_not_double_admitted(self):
        """DFlash-style: _admit_job with batch_ctx admits serially (sets the
        slot active, appends no plan). plans stays empty, so the fallthrough
        must rebuild instead of re-admitting eligible[0]."""
        j1, j2 = _make_job("j1"), _make_job("j2")
        admit_calls = []

        def admit_job(job, slot, r, driver, slots, pending=None, batch_ctx=None):
            admit_calls.append(job)
            slot.job = job
            slot.active = True

        fake = _make_fake_self([j1, j2], admit_job)
        mod.ExLlamaV2ForkGeneratorAsync._batch_scheduler(fake)
        self.assertEqual(admit_calls, [j1, j2])
        self.assertEqual(fake.put_calls, [])
        # Both jobs ran to decode and finished exactly once.
        self.assertEqual(sorted(fake.finished, key=lambda j: j.request_id),
                         sorted([j1, j2], key=lambda j: j.request_id))

    def test_batched_plan_path_still_works(self):
        """Sanity: a normal batched plan is handed to _batched_prefill and
        armed there; the serial fallthrough is not entered."""
        j1, j2 = _make_job("j1"), _make_job("j2")
        plans_seen = []

        def admit_job(job, slot, r, driver, slots, pending=None, batch_ctx=None):
            if batch_ctx is not None:
                slot.job = job
                batch_ctx.append({"job": job, "slot": slot, "r": r,
                                  "n_prompt": int(job.input_ids.shape[-1])})
                return
            raise AssertionError("serial path should not be entered")

        def batched_prefill(plans, slots, driver):
            plans_seen.extend(plans)
            for p in plans:
                p["slot"].active = True

        fake = _make_fake_self([j1, j2], admit_job, batched_prefill)
        mod.ExLlamaV2ForkGeneratorAsync._batch_scheduler(fake)
        self.assertEqual(len(plans_seen), 2)
        self.assertEqual(fake.put_calls, [])


class VramGatePerfTests(unittest.TestCase):
    def test_no_flush_skips_redundant_second_query(self):
        fake = SimpleNamespace()
        calls = []

        def effective(free_count):
            calls.append(free_count)
            return 100.0  # below the 1500 MiB headroom

        fake._effective_free_vram_mib = effective
        fake._min_free_vram_mib = lambda: 100.0
        fake._offload_slot = lambda s, i: None
        os.environ["EXL2_ADMIT_VRAM_HEADROOM_MB"] = "1500"
        try:
            slots = [_make_slot()]  # no cache_valid lineage -> nothing flushed
            result = mod.ExLlamaV2ForkGeneratorAsync._vram_admit_ok(fake, slots)
        finally:
            os.environ.pop("EXL2_ADMIT_VRAM_HEADROOM_MB", None)
        # Idle device: admit anyway (old behaviour), but only one query.
        self.assertTrue(result)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
