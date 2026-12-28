"""ban_slop wiring: config file merge + request param (no GPU/server).

Usage: cd tabbyAPI-Fork && python tests/test_ban_slop.py
"""

import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from common import sampling
from common.config_models import SamplingConfig
from common.tabby_config import config


class TestBanSlop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_slop = config.sampling.ban_slop
        self._old_overrides = dict(sampling.overrides_container.overrides)

    def tearDown(self):
        config.sampling.ban_slop = self._old_slop
        sampling.overrides_container.overrides = self._old_overrides
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return p

    # ---- config file merge ----

    def test_default_off(self):
        c = SamplingConfig()
        self.assertEqual(c.ban_slop, [])

    def test_file_bare_list(self):
        p = self._write("slop.json", ["delve", "a testament to"])
        c = SamplingConfig(ban_slop=["existing"], ban_slop_file=p)
        self.assertEqual(c.ban_slop, ["existing", "delve", "a testament to"])

    def test_file_mapping_phrases(self):
        p = self._write("slop.json", {"phrases": ["delve", "tapestry"]})
        c = SamplingConfig(ban_slop_file=p)
        self.assertEqual(c.ban_slop, ["delve", "tapestry"])

    def test_file_antislop_pairs(self):
        p = self._write("slop.json", [["delve", 3.2], ["a testament to", 1.0]])
        c = SamplingConfig(ban_slop_file=p)
        self.assertEqual(c.ban_slop, ["delve", "a testament to"])

    def test_file_dedup(self):
        p = self._write("slop.json", ["delve", "delve", "tapestry"])
        c = SamplingConfig(ban_slop=["delve"], ban_slop_file=p)
        self.assertEqual(c.ban_slop, ["delve", "tapestry"])

    def test_file_missing_skipped(self):
        c = SamplingConfig(ban_slop=["keep"], ban_slop_file="/nonexistent/slop.json")
        self.assertEqual(c.ban_slop, ["keep"])

    def test_file_malformed_skipped(self):
        p = os.path.join(self.tmp.name, "bad.json")
        with open(p, "w") as f:
            f.write("{not valid json")
        c = SamplingConfig(ban_slop=["keep"], ban_slop_file=p)
        self.assertEqual(c.ban_slop, ["keep"])

    # ---- request param ----

    def test_request_default_from_config(self):
        config.sampling.ban_slop = ["delve", "tapestry"]
        r = sampling.BaseSamplerRequest()
        self.assertEqual(r.ban_slop, ["delve", "tapestry"])

    def test_request_str_to_list(self):
        r = sampling.BaseSamplerRequest(ban_slop="delve")
        self.assertEqual(r.ban_slop, ["delve"])

    def test_request_explicit_overrides_config(self):
        config.sampling.ban_slop = ["from-config"]
        r = sampling.BaseSamplerRequest(ban_slop=["explicit"])
        self.assertEqual(r.ban_slop, ["explicit"])

    def test_request_preset_override_wins(self):
        config.sampling.ban_slop = ["from-config"]
        sampling.overrides_container.overrides = {
            "ban_slop": {"override": ["from-preset"], "force": True}
        }
        r = sampling.BaseSamplerRequest()
        self.assertEqual(r.ban_slop, ["from-preset"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
