"""BeaverNet separate context limit unit test (no GPU / no server).

Covers the per-job max_context_tokens cap (unified paged pool only):
  * _job_depth: full cache depth by default; tightened by the job cap when set;
    never exceeds the cache depth; cap 0 / unset = full depth.
  * ExLlamaV2ForkJobAsync captures max_context_tokens from kwargs (default 0).
  * BeavernetConfig.max_seq_len defaults to 0 (off = main limit).

Usage: cd tabbyAPI-Fork && python tests/test_beavernet_context_cap.py
(Imports fork_generator, which needs exllamav2 + torch -- run inside the
deployment venv, e.g. westfox35 ~/exl2work/venv.)
"""

import pathlib
import sys
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


class TestJobDepth(unittest.TestCase):
    """_job_depth on a bare generator instance (no GPU init)."""

    @classmethod
    def setUpClass(cls):
        from backends.exllamav2 import fork_generator as fg
        cls.fg = fg

    def _gen(self, depth):
        g = self.fg.ExLlamaV2ForkGeneratorAsync.__new__(
            self.fg.ExLlamaV2ForkGeneratorAsync)
        g.tp_group = types.SimpleNamespace(
            cache=types.SimpleNamespace(max_seq_len=depth))
        return g

    def test_no_cap_full_depth(self):
        g = self._gen(49152)
        self.assertEqual(g._job_depth(types.SimpleNamespace(max_context_tokens=0)), 49152)
        self.assertEqual(g._job_depth(types.SimpleNamespace()), 49152)

    def test_cap_tightens(self):
        g = self._gen(49152)
        self.assertEqual(g._job_depth(types.SimpleNamespace(max_context_tokens=16384)), 16384)

    def test_cap_never_exceeds_cache(self):
        g = self._gen(16384)
        self.assertEqual(g._job_depth(types.SimpleNamespace(max_context_tokens=49152)), 16384)

    def test_generation_cap_bounds_prompt_plus_gen(self):
        # prompt 16000 + cap 16384 -> at most 384 new tokens (minus verify headroom).
        g = self._gen(49152)
        g.mtp_window = 0
        job = types.SimpleNamespace(max_context_tokens=16384, max_new_tokens=4096,
                                    input_ids=__import__("torch").zeros((1, 16000), dtype=__import__("torch").long))
        depth = g._job_depth(job)
        cap = max(0, depth - job.input_ids.shape[-1] - g.mtp_window)
        self.assertEqual(cap, 384)


class TestJobCapture(unittest.TestCase):
    def test_kwargs_capture(self):
        import torch
        from backends.exllamav2 import fork_generator as fg

        class FakeGen:
            def enqueue(self, job):
                pass

        job = fg.ExLlamaV2ForkJobAsync(
            FakeGen(), input_ids=torch.tensor([[1, 2, 3]]),
            max_new_tokens=16, max_context_tokens=16384)
        self.assertEqual(job.max_context_tokens, 16384)

    def test_default_zero(self):
        import torch
        from backends.exllamav2 import fork_generator as fg

        class FakeGen:
            def enqueue(self, job):
                pass

        job = fg.ExLlamaV2ForkJobAsync(
            FakeGen(), input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=16)
        self.assertEqual(job.max_context_tokens, 0)


class TestConfigDefault(unittest.TestCase):
    def test_max_seq_len_default_off(self):
        from common.config_models import BeavernetConfig
        self.assertEqual(BeavernetConfig().max_seq_len, 0)
        self.assertEqual(BeavernetConfig(max_seq_len=16384).max_seq_len, 16384)


if __name__ == "__main__":
    unittest.main(verbosity=2)
