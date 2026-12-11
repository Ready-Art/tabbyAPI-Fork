"""Per-layer on-demand requant unit tests (guard + map + quant math).

Covers the never-upcast guard, target normalization, per-layer map parsing /
matching, and the weight-only INT8/Q6/INT4 quantize->dequant round-trip parity.
The guard/map tests are pure Python; the round-trip needs torch + the compiled
exllamav2 extension, so run inside the deployment venv (e.g. westfox35
~/exl2work/venv). No GPU is required for these (CPU tensors).

Usage: cd tabbyAPI-Fork && python tests/test_requant.py
"""

import pathlib
import sys
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from exllamav2.requant import (
    guard_allows, normalize_target, parse_requant_map, _match_map, TARGET_BITS,
)


class TestGuard(unittest.TestCase):
    def test_nominal_bits(self):
        self.assertEqual(TARGET_BITS, {"int4": 4, "q6": 6, "int8": 8, "fp16": 16})

    def test_spec_table(self):
        # source 4.0 -> only int4
        self.assertTrue(guard_allows(4.0, "int4"))
        for t in ("q6", "int8", "fp16"):
            self.assertFalse(guard_allows(4.0, t))
        # source 5.0 -> only int4
        self.assertTrue(guard_allows(5.0, "int4"))
        self.assertFalse(guard_allows(5.0, "q6"))
        # source 6.0 -> int4, q6
        self.assertTrue(guard_allows(6.0, "int4"))
        self.assertTrue(guard_allows(6.0, "q6"))
        self.assertFalse(guard_allows(6.0, "int8"))
        self.assertFalse(guard_allows(6.0, "fp16"))
        # source 8.0 -> int4, q6, int8 (NOT fp16)
        for t in ("int4", "q6", "int8"):
            self.assertTrue(guard_allows(8.0, t))
        self.assertFalse(guard_allows(8.0, "fp16"))
        # source 16 (fp16) -> everything
        for t in ("int4", "q6", "int8", "fp16"):
            self.assertTrue(guard_allows(16.0, t))

    def test_off_never_allowed(self):
        self.assertFalse(guard_allows(16.0, "off"))

    def test_normalize(self):
        self.assertEqual(normalize_target("INT8"), "int8")
        self.assertEqual(normalize_target("f16"), "fp16")
        self.assertEqual(normalize_target("6bit"), "q6")
        self.assertEqual(normalize_target(""), "off")
        with self.assertRaises(ValueError):
            normalize_target("int3")


class TestMap(unittest.TestCase):
    def test_parse_dict_and_json(self):
        m = parse_requant_map({"model.layers.5.*": "int4", "10": "q6"})
        self.assertEqual(m["model.layers.5.*"], "int4")
        self.assertEqual(m["10"], "q6")
        j = parse_requant_map('{"*.mlp.gate_proj": "int8"}')
        self.assertEqual(j["*.mlp.gate_proj"], "int8")

    def test_parse_empty(self):
        self.assertEqual(parse_requant_map(None), {})
        self.assertEqual(parse_requant_map(""), {})
        self.assertEqual(parse_requant_map("  "), {})

    def test_bad_target_raises(self):
        with self.assertRaises(ValueError):
            parse_requant_map({"x": "int3"})

    def test_match_pattern_and_index(self):
        rmap = parse_requant_map({"model.layers.5.*": "int4", "10": "q6"})
        m5 = types.SimpleNamespace(key="model.layers.5.mlp.gate_proj", layer_idx=5)
        m10 = types.SimpleNamespace(key="model.layers.10.self_attn.q_proj", layer_idx=10)
        m3 = types.SimpleNamespace(key="model.layers.3.mlp.up_proj", layer_idx=3)
        self.assertEqual(_match_map(m5, rmap), "int4")
        self.assertEqual(_match_map(m10, rmap), "q6")
        self.assertIsNone(_match_map(m3, rmap))


class TestQuantRoundTrip(unittest.TestCase):
    """quantize -> dequant parity on CPU (no GPU). Per-group symmetric schemes."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.manual_seed(0)

    def _w(self, N=256, K=512):
        torch = self.torch
        w = torch.randn(N, K, dtype=torch.float32)
        # outlier channels (real activations/weights carry them)
        w[:, 7] *= 20.0
        w[3, :] *= 8.0
        return w.half()

    def _cos(self, a, b):
        torch = self.torch
        a = a.float().flatten()
        b = b.float().flatten()
        return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))

    def test_int8(self):
        from exllamav2.weight_quant import quantize_int8, dequant_int8, int8_group_for
        w = self._w()
        g = int8_group_for(w.shape[1])
        self.assertEqual(g, 128)
        q, s = quantize_int8(w, g)
        self.assertEqual(q.dtype, self.torch.int8)
        dq = dequant_int8(q, s, g)
        self.assertGreater(self._cos(w, dq), 0.999)

    def test_q6(self):
        from exllamav2.weight_quant import quantize_q6, dequant_q6, q6_group_for
        w = self._w()
        g = q6_group_for(w.shape[1])
        self.assertEqual(g, 32)
        q, s = quantize_q6(w, g)
        dq = dequant_q6(q, s, g)
        self.assertGreater(self._cos(w, dq), 0.995)

    def test_int4(self):
        from exllamav2.weight_quant import quantize_int4, dequant_int4, int4_group_for
        w = self._w()
        g = int4_group_for(w.shape[1])
        self.assertEqual(g, 32)
        q, s = quantize_int4(w, g)
        dq = dequant_int4(q, s, g)
        self.assertGreater(self._cos(w, dq), 0.98)

    def test_int8_group_gate(self):
        from exllamav2.weight_quant import int8_group_for
        self.assertEqual(int8_group_for(512), 128)
        self.assertEqual(int8_group_for(500), 0)  # not 128-aligned -> skip


class TestConfigWiring(unittest.TestCase):
    def test_model_config_fields(self):
        from common.config_models import ModelConfig
        fields = ModelConfig.model_fields
        self.assertIn("requant_weights", fields)
        self.assertIn("requant_map", fields)

    def test_env_wiring(self):
        import os
        # Import common.model first (the app's entry order) to avoid the backend's
        # circular import when loaded in isolation; verify the tabby wrapper exists.
        import common.model as cm
        self.assertTrue(hasattr(cm, "requantize_layers"))
        from exllamav2.requant import resolve_requant_mode, resolve_requant_map
        os.environ["EXL2_REQUANT_WEIGHTS"] = "int4"
        os.environ["EXL2_REQUANT_MAP"] = '{"model.layers.0.*": "q6"}'
        try:
            self.assertEqual(resolve_requant_mode(), "int4")
            self.assertEqual(resolve_requant_map()["model.layers.0.*"], "q6")
        finally:
            del os.environ["EXL2_REQUANT_WEIGHTS"]
            del os.environ["EXL2_REQUANT_MAP"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
