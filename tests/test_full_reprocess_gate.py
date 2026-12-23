"""Full-reprocess cap unit test (no GPU / no server).

Covers the max_reprocess_tokens gate (MP+MTP prompt-cache paths):
  * FullReprocessExceededError -> OpenAI error shape, code full_reprocess_disabled,
    HTTP 400 handler.
  * SSE streams (chat + completion) terminate with [DONE] after the error and
    carry the message (not the generic "aborted" text).
  * The _reprocess_gate helper: off by default, fires only above the cap,
    message carries cap + prompt length + reason.
  * _record_cache_state skip flag: a gated job preserves the existing snapshot
    (a corrected retry must still reuse the lineage).
  * generate_gen: a gated job's FullReprocessExceededError propagates to the
    endpoint WITHOUT recreating the generator (recreation cancels every
    unrelated job and wipes all slot lineages + the cold store -- the
    2026-12-02 cascade where one legit 400 blocked a naturally-grown 29k
    conversation). A genuine generation fault still recreates.

Usage: cd tabbyAPI-Fork && python tests/test_full_reprocess_gate.py
(The gate-helper tests import fork_generator, which needs exllamav2 + torch --
run inside the deployment venv, e.g. westfox35 ~/exl2work/venv.)
"""

import asyncio
import json
import pathlib
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import model as model_module
from common.errors import (
    FullReprocessExceededError,
    FullReprocessHTTPException,
    full_reprocess_error_content,
    full_reprocess_exception_handler,
)
from endpoints.OAI.utils import chat_completion as cc
from endpoints.OAI.utils import completion as cp


class FakeDisconnectHandler:
    async def cleanup(self):
        pass


def fake_container(exc=None):
    class FakeContainer:
        reasoning = False
        reasoning_start_token = ""
        reasoning_end_token = ""
        reasoning_suppress_header = ""
        tool_format = None
        generator = None

        async def stream_generate(self, *a, **k):
            raise exc
            yield  # pragma: no cover

    return FakeContainer()


def chat_request():
    return cc.ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], stream=True, max_tokens=16)


def completion_request():
    return cp.CompletionRequest(prompt="hi", stream=True, max_tokens=16)


REQUEST = types.SimpleNamespace(state=types.SimpleNamespace(id="unittestid"))
MODEL_PATH = pathlib.Path("/tmp/fake-model")


async def collect(agen):
    return [chunk async for chunk in agen]


class TestErrorShape(unittest.TestCase):
    def test_content(self):
        body = full_reprocess_error_content("nope")
        self.assertEqual(body["error"]["code"], "full_reprocess_disabled")
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertEqual(body["error"]["message"], "nope")

    def test_handler_400(self):
        exc = FullReprocessHTTPException("nope")
        resp = asyncio.run(full_reprocess_exception_handler(REQUEST, exc))
        self.assertEqual(resp.status_code, 400)
        body = json.loads(resp.body)
        self.assertEqual(body["error"]["code"], "full_reprocess_disabled")


class TestSSE(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_chat_stream_error_terminated(self):
        fake = fake_container(FullReprocessExceededError("cap 25000, prompt 30000"))
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cc.stream_generate_chat_completion(
                "hi", None, chat_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        err = json.loads(out[-2])
        self.assertEqual(err["error"]["code"], "full_reprocess_disabled")
        self.assertIn("30000", err["error"]["message"])

    def test_completion_stream_error_terminated(self):
        fake = fake_container(FullReprocessExceededError("cap 25000, prompt 30000"))
        with mock.patch.object(model_module, "container", fake):
            out = self._run(collect(cp.stream_generate_completion(
                "hi", completion_request(), REQUEST, MODEL_PATH,
                FakeDisconnectHandler())))
        self.assertEqual(out[-1], "[DONE]")
        err = json.loads(out[-2])
        self.assertEqual(err["error"]["code"], "full_reprocess_disabled")


class TestGateHelper(unittest.TestCase):
    """_reprocess_gate + _record_cache_state on a bare instance (no GPU init)."""

    @classmethod
    def setUpClass(cls):
        from backends.exllamav2 import fork_generator as fg
        cls.fg = fg

    def _gen(self, cap):
        g = self.fg.ExLlamaV2ForkGeneratorAsync.__new__(
            self.fg.ExLlamaV2ForkGeneratorAsync)
        g.max_reprocess_tokens = cap
        return g

    def test_off_by_default(self):
        g = self._gen(0)
        self.assertIsNone(g._reprocess_gate(10_000_000))

    def test_under_cap_passes(self):
        g = self._gen(25000)
        self.assertIsNone(g._reprocess_gate(25000))
        self.assertIsNone(g._reprocess_gate(1))
        # A passing gate must NOT set the skip flag (the job-end snapshot
        # recording has to run normally for under-cap jobs).
        self.assertFalse(getattr(g, "_skip_cache_record", False))

    def test_over_cap_raises(self):
        g = self._gen(25000)
        with self.assertRaises(FullReprocessExceededError) as raised:
            g._reprocess_gate(30000, "history diverges at token 12")
        msg = str(raised.exception)
        self.assertIn("25000", msg)
        self.assertIn("30000", msg)
        self.assertIn("history diverges at token 12", msg)
        # The gate itself marks the scalar job-end recording to be skipped.
        self.assertTrue(g._skip_cache_record)

    def test_per_job_cap_overrides_global(self):
        # Global 128k, BeaverNet-style per-job 64k: the job cap wins.
        g = self._gen(131072)
        job = types.SimpleNamespace(max_reprocess_tokens=65536)
        self.assertIsNone(g._reprocess_gate(65536, job=job))
        with self.assertRaises(FullReprocessExceededError):
            g._reprocess_gate(65537, job=job)
        # No job cap: global 128k applies.
        self.assertIsNone(g._reprocess_gate(100000))
        with self.assertRaises(FullReprocessExceededError):
            g._reprocess_gate(131073)
        # Job cap 0 falls back to the global cap.
        self.assertIsNone(g._reprocess_gate(
            100000, job=types.SimpleNamespace(max_reprocess_tokens=0)))

    def test_job_stores_reprocess_cap(self):
        import torch

        class FakeGenerator:
            def enqueue(self, job):
                pass

        job = self.fg.ExLlamaV2ForkJobAsync(
            FakeGenerator(), torch.ones((1, 8), dtype=torch.long),
            max_reprocess_tokens=65536)
        self.assertEqual(job.max_reprocess_tokens, 65536)
        job2 = self.fg.ExLlamaV2ForkJobAsync(
            FakeGenerator(), torch.ones((1, 8), dtype=torch.long))
        self.assertEqual(job2.max_reprocess_tokens, 0)

    def test_gated_job_preserves_snapshot(self):
        g = self._gen(25000)
        g.tp_group = None
        g._cache_valid = True
        g._cached_ids = "sentinel"
        g._cached_pos = 123
        g._skip_cache_record = True
        g._job_prompt_ids = "ids"
        g._job_all_ids = None
        g._record_cache_state(job=None)
        self.assertTrue(g._cache_valid)
        self.assertEqual(g._cached_ids, "sentinel")
        self.assertEqual(g._cached_pos, 123)
        self.assertFalse(g._skip_cache_record)
        self.assertIsNone(g._job_prompt_ids)

    def test_normal_failed_job_invalidates(self):
        g = self._gen(0)
        g.tp_group = None
        g._cache_valid = True
        g._job_prompt_ids = None
        g._job_all_ids = None
        g._record_cache_state(job=None)
        self.assertFalse(g._cache_valid)


class TestGenerateGenNoRecreate(unittest.TestCase):
    """generate_gen must NOT recreate the generator on a gate error.

    Recreation cancels every unrelated job and wipes all slot lineages + the
    cold store, so one legit 400 used to turn other conversations' natural
    continuations into blocked from-scratch prefills (2026-12-02 cascade).
    A genuine generation fault must still recreate (control test).
    """

    @classmethod
    def setUpClass(cls):
        import torch
        from backends.exllamav2 import model as bm
        from common.sampling import BaseSamplerRequest
        cls.bm = bm
        cls.torch = torch
        cls.params_cls = BaseSamplerRequest

    def _container(self, job_exc):
        bm = self.bm
        torch = self.torch

        class FakeJob:
            def __init__(self, generator, **kwargs):
                self.cancelled = False
                self.identifier = kwargs.get("identifier")

            async def __aiter__(self):
                raise job_exc
                yield  # pragma: no cover

            async def cancel(self):
                self.cancelled = True

        class FakeDisconnect:
            async def add_cleanup_task(self, *a):
                pass

            async def poll(self):
                pass

            async def finish(self, *a):
                pass

            async def cleanup(self):
                pass

        c = bm.ExllamaV2Container.__new__(bm.ExllamaV2Container)
        c.fork_mode = True
        c.paged = False
        c.is_gemma4 = False
        c.cache_size = 4096
        c.active_job_ids = {}
        c.config = types.SimpleNamespace(max_seq_len=4096)
        c.hf_model = types.SimpleNamespace(
            add_bos_token=lambda: False, eos_tokens=lambda: [])
        c.tokenizer = types.SimpleNamespace(
            encode=lambda *a, **k: torch.ones((1, 8), dtype=torch.long),
            eos_token_id=0, bos_token="", bos_token_id=0,
            single_id=lambda s: -1)
        c.generator = types.SimpleNamespace(
            generator=types.SimpleNamespace(mp=False))
        c.assign_gen_params = mock.Mock()
        c.create_generator = mock.AsyncMock()
        return c, FakeJob, FakeDisconnect()

    def _run(self, job_exc):
        bm = self.bm
        c, fake_job, dh = self._container(job_exc)
        params = self.params_cls(max_tokens=16)

        async def drive():
            with mock.patch.object(bm, "ExLlamaV2ForkJobAsync", fake_job), \
                    mock.patch.object(bm, "ExLlamaV2Grammar",
                                      lambda: types.SimpleNamespace(filters=[])), \
                    mock.patch.object(bm, "log_prompt", mock.Mock()), \
                    mock.patch.object(bm, "log_generation_params", mock.Mock()), \
                    mock.patch.object(bm.HealthManager, "add_unhealthy_event",
                                      new=mock.AsyncMock()) as unhealthy:
                try:
                    async for _ in c.generate_gen(
                            request_id="unittestid", prompt="hi", params=params,
                            disconnect_handler=dh):
                        pass
                except Exception as ex:
                    await asyncio.sleep(0)  # let ensure_future(create_generator) run
                    return ex, unhealthy
                return None, unhealthy

        return asyncio.run(drive()) + (c,)

    def test_gate_error_no_recreate(self):
        exc, unhealthy, c = self._run(
            FullReprocessExceededError("cap 24768, prompt 29199"))
        self.assertIsInstance(exc, FullReprocessExceededError)
        c.create_generator.assert_not_called()
        unhealthy.assert_not_called()

    def test_real_fault_still_recreates(self):
        exc, unhealthy, c = self._run(RuntimeError("worker died"))
        self.assertIsInstance(exc, RuntimeError)
        c.create_generator.assert_called_once()
        unhealthy.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
