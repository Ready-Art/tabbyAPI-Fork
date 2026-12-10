"""Landing-page stats: completion rolling metrics, regex summaries, ban_regex
config wiring, static info (no GPU/server).

Usage: cd tabbyAPI-Fork && python tests/test_webstats.py
"""

import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.webstats as ws
from common import sampling
from common.tabby_config import config


class TestWebstats(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_completions = list(ws._completions)
        self._old_totals = dict(ws._totals)
        self._old_history = list(ws._history)
        ws._completions.clear()
        ws._history.clear()
        for k in ws._totals:
            ws._totals[k] = 0
        self._old_ban = config.sampling.ban_regex
        self._old_desc = config.web.regex_descriptions
        self._old_text = config.network.disable_text_completion
        self._old_overrides = dict(sampling.overrides_container.overrides)

    def tearDown(self):
        config.sampling.ban_regex = self._old_ban
        config.web.regex_descriptions = self._old_desc
        config.network.disable_text_completion = self._old_text
        sampling.overrides_container.overrides = self._old_overrides
        ws._completions.clear()
        ws._completions.extend(self._old_completions)
        ws._history.clear()
        ws._history.extend(self._old_history)
        ws._totals.update(self._old_totals)
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def _completion(self, age=0, prompt=1000, cached=200, gen=100,
                    prompt_time=1.0, gen_time=2.0, queue=0.5):
        return {
            "ts": time.time() - age,
            "prompt_tokens": prompt, "cached_tokens": cached, "gen_tokens": gen,
            "prompt_time": prompt_time, "gen_time": gen_time, "queue_time": queue,
            "draft_accept": None, "draft_reject": None,
        }

    def test_record_completion_totals(self):
        ws.record_completion({"prompt_tokens": 1000, "cached_tokens": 200,
                              "gen_tokens": 100, "prompt_time": 1.0,
                              "gen_time": 2.0, "queue_time": 0.5})
        self.assertEqual(ws._totals["requests"], 1)
        self.assertEqual(ws._totals["gen_tokens"], 100)
        self.assertEqual(ws._totals["new_prompt_tokens"], 800)

    def test_rolling_prefill_weighted_and_cached_free(self):
        comps = [self._completion(prompt=1000, cached=200, prompt_time=1.0),
                 self._completion(prompt=500, cached=500, prompt_time=0.0)]
        prefill, wait, rpm, accept = ws._rolling(comps)
        # 800 new tokens / 1 s; the fully-cached job contributes nothing.
        self.assertEqual(prefill, 800.0)
        self.assertEqual(wait, 0.5)
        self.assertEqual(rpm, 2)
        self.assertIsNone(accept)

    def test_rolling_acceptance(self):
        c = self._completion()
        c["draft_accept"], c["draft_reject"] = 30, 10
        _, _, _, accept = ws._rolling([c])
        self.assertEqual(accept, 75.0)

    def test_snapshot_since_filter(self):
        now = time.time()
        ws._history.append({"ts": now - 10})
        ws._history.append({"ts": now})
        snap = ws.snapshot(since=now - 5)
        self.assertEqual(len(snap["history"]), 1)
        self.assertEqual(snap["current"]["ts"], now)

    def test_ban_regex_config_wiring(self):
        # The config.yml sampling.ban_regex list must reach request defaults
        # (regression: SamplingConfig used to drop the field silently).
        config.sampling.ban_regex = [r"\bnot\b.*\bbut\b"]
        self.assertEqual(sampling.BaseSamplerRequest().ban_regex, [r"\bnot\b.*\bbut\b"])
        self.assertEqual(ws.effective_ban_regex(), [r"\bnot\b.*\bbut\b"])
        # A sampler override preset wins over the config list.
        sampling.overrides_container.overrides = {"ban_regex": {"override": ["preset-pattern"]}}
        self.assertEqual(sampling.BaseSamplerRequest().ban_regex, ["preset-pattern"])
        self.assertEqual(ws.effective_ban_regex(), ["preset-pattern"])

    def test_regex_descriptions(self):
        config.sampling.ban_regex = [
            r"\bnot\s+(?:just|only)?\s*.{1,50}?\s*but\s+",
            r"\bnot\s+only\s+.{1,50}?\s*but\s+also\s+",
            r"\bmore\s+than\s+just\s+(?:a|an|the)?\s*\w+",
            r"\bless\s+about\s+.{1,40}?\s+and\s+more\s+about\s+\w",
            r"\bit'?s\s+not\s+.{1,50}?it'?s\s+",
            r"\b.{1,50}?is\s+not\s+about\s+.{1,50}?it'?s\s+about\s+",
            "\\b(?:is|are)n['’]t\\b.{0,80}[;.]\\s*(?:it|instead)\\b",
            r"(?<!said),(?!\s*\").*?\b(?:eyes|gaze|shoulders)\b",
        ]
        config.web.regex_descriptions = []
        rules = ws.describe_regex_rules()
        joined = " | ".join(rules)
        self.assertIn('Blocks "not X, but Y" contrastive phrasing', joined)
        self.assertIn('Blocks "not only X, but also Y" phrasing', joined)
        self.assertIn('Blocks "more than just a …" phrasing', joined)
        self.assertIn('Blocks "less about X, more about Y" phrasing', joined)
        self.assertIn('Blocks "it\'s not X, it\'s Y" phrasing', joined)
        self.assertIn('Blocks "X is not about Y, it\'s about Z" phrasing', joined)
        self.assertIn("negation-pivot", joined)
        self.assertIn("body-language comma splices", joined)
        # Raw patterns never leak.
        self.assertNotIn("\\b", joined)

    def test_regex_description_override(self):
        config.sampling.ban_regex = [r"\bnot\b.*\bbut\b", r"\bother\b"]
        config.web.regex_descriptions = ["Custom owner description"]
        rules = ws.describe_regex_rules()
        self.assertEqual(rules[0], "Custom owner description")
        self.assertEqual(len(rules), 2)

    def test_static_info_no_model(self):
        import common.model as model_mod
        old = model_mod.container
        model_mod.container = None
        try:
            info = ws.static_info()
            self.assertFalse(info["model"]["loaded"])
            self.assertTrue(info["api"]["chat_completions"])
            self.assertTrue(info["api"]["text_completions"])
            config.network.disable_text_completion = True
            info = ws.static_info()
            self.assertFalse(info["api"]["text_completions"])
            self.assertTrue(info["api"]["cache_salt"]["auto_per_key"])
            self.assertIn("ban_regex", info["api"]["per_request_overrides"])
            self.assertGreater(len(info["api"]["samplers"]), 5)
            self.assertEqual(info["kv_cache"]["k"], "fp16")
            # No secrets anywhere in the public payload.
            import json
            blob = json.dumps(info)
            self.assertNotIn("api_key", blob)
            self.assertNotIn("admin_key", blob)
        finally:
            model_mod.container = old
            config.network.disable_text_completion = self._old_text


if __name__ == "__main__":
    unittest.main(verbosity=2)
