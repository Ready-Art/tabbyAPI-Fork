"""Generator-level wiring of the V2 split store: the offload_enabled gate must
include v2_on (regression: v2 forced ram_on/disk_on False and gated ITSELF off,
logging 'split store ignored' on a valid mp+MTP config). No GPU/model — mocked
streaming generator + fingerprint, fake process group, real store init.

Usage: cd tabbyAPI-Fork && python tests/test_prompt_v2_wiring.py
"""

import asyncio
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import backends.exllamav2.fork_generator as fg  # noqa: E402


def fake_pg():
    pg = Mock()
    pg.cache.gdn_conv_states = None
    pg.model.config.name = "m1"
    return pg


class TestV2Wiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.meta = os.path.join(self.tmp.name, "meta")
        self.data = os.path.join(self.tmp.name, "data")
        # Clean env: no launch-time overrides leak into the cases.
        self.env = patch.dict(os.environ)
        self.env.start()
        for k in ("EXL2_PROMPT_V2", "EXL2_PROMPT_V2_META_PATH",
                  "EXL2_PROMPT_V2_DATA_PATH", "EXL2_PROMPT_V2_LIMIT_MB",
                  "EXL2_PROMPT_OFFLOAD", "EXL2_PROMPT_DISK",
                  "EXL2_PROMPT_DISK_PATH", "EXL2_PROMPT_RAM_LIMIT_MB",
                  "EXL2_PROMPT_DISK_LIMIT_MB", "EXL2_MAX_REPROCESS_TOKENS"):
            os.environ.pop(k, None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _build(self, drafter="mtp", **kwargs):
        async def go():
            with patch.object(fg, "ExLlamaV2StreamingGenerator", Mock()), \
                    patch.object(fg, "_cache_fingerprint", lambda pg, d: "fp1"):
                gen = fg.ExLlamaV2ForkGeneratorAsync(
                    model=Mock(), cache=Mock(), tokenizer=Mock(),
                    tp_group=fake_pg(),
                    mtp_drafter=(Mock(is_dflash=False) if drafter == "mtp"
                                 else None),
                    max_batch=1, **kwargs)
            gen._worker.cancel()
            try:
                await gen._worker
            except (asyncio.CancelledError, Exception):
                pass
            return gen
        return asyncio.run(go())

    def _v2_kwargs(self, **extra):
        return dict(prompt_cache_v2_metadata_path=self.meta,
                    prompt_cache_v2_data_path=self.data, **extra)

    def test_v2_enables_offload_gate(self):
        gen = self._build(**self._v2_kwargs())
        self.assertTrue(gen.offload_enabled)
        self.assertIsInstance(gen._cold_store, fg._SplitPromptStore)
        self.assertEqual(gen._cold_store.cap, 0)  # no RAM tier
        self.assertEqual(gen._cold_store.disk_dir, self.data)

    def test_v2_disables_first_system(self):
        gen = self._build(**self._v2_kwargs(
            prompt_cache_offload=True, prompt_cache_ram_limit_mb=8192,
            prompt_cache_disk_path=self.tmp.name, prompt_cache_disk_limit_mb=1024))
        self.assertTrue(gen.offload_enabled)
        self.assertIsInstance(gen._cold_store, fg._SplitPromptStore)

    def test_v2_kill_falls_back_to_first_system(self):
        os.environ["EXL2_PROMPT_V2"] = "0"
        gen = self._build(**self._v2_kwargs(prompt_cache_offload=True))
        self.assertTrue(gen.offload_enabled)
        self.assertIsInstance(gen._cold_store, fg._ColdPromptStore)
        self.assertNotIsInstance(gen._cold_store, fg._SplitPromptStore)
        self.assertGreater(gen._cold_store.cap, 0)  # RAM tier alive

    def test_first_system_unchanged_without_v2(self):
        gen = self._build(prompt_cache_offload=True)
        self.assertTrue(gen.offload_enabled)
        self.assertIsInstance(gen._cold_store, fg._ColdPromptStore)
        self.assertNotIsInstance(gen._cold_store, fg._SplitPromptStore)

    def test_global_kill_disables_v2(self):
        os.environ["EXL2_PROMPT_OFFLOAD"] = "0"
        gen = self._build(**self._v2_kwargs())
        self.assertFalse(gen.offload_enabled)
        self.assertIsNone(gen._cold_store)

    def test_no_mtp_still_gated_off(self):
        gen = self._build(drafter=None, **self._v2_kwargs())
        self.assertFalse(gen.offload_enabled)
        self.assertIsNone(gen._cold_store)

    def test_dflash_still_gated_off(self):
        async def go():
            with patch.object(fg, "ExLlamaV2StreamingGenerator", Mock()), \
                    patch.object(fg, "_cache_fingerprint", lambda pg, d: "fp1"):
                gen = fg.ExLlamaV2ForkGeneratorAsync(
                    model=Mock(), cache=Mock(), tokenizer=Mock(),
                    tp_group=fake_pg(), mtp_drafter=Mock(is_dflash=True),
                    max_batch=1, **self._v2_kwargs())
            gen._worker.cancel()
            try:
                await gen._worker
            except (asyncio.CancelledError, Exception):
                pass
            return gen
        gen = asyncio.run(go())
        self.assertFalse(gen.offload_enabled)
        self.assertIsNone(gen._cold_store)


if __name__ == "__main__":
    unittest.main(verbosity=2)