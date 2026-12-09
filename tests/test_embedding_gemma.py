"""EmbeddingGemma-2 native backend + per-key embedding permissions (no GPU/server).

Verifies: per-key allow_embeddings gating (legacy keys always allowed, banned
keys denied, hot grant/revoke with persistence), INT8 quantize/dequantize
round-trip + TP slice consistency, head/MLM shard ranges, GQA kv mapping.

Usage: cd tabbyAPI-Fork && python tests/test_embedding_gemma.py
"""

import os
import pathlib
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

import common.auth as auth
from common.auth import AuthKeys, UserKey
from backends.embedding.model import (
    Int8Weight,
    _LayerShards,
    _split_ranges,
    quantize_int8,
)


class TestEmbeddingKeyPermissions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(api_key="legacy-api", admin_key="legacy-admin")

    def tearDown(self):
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def test_user_key_denied_by_default(self):
        auth.add_user_key("alice", key="alice-key")
        self.assertFalse(auth.embeddings_allowed_for_key("alice-key"))

    def test_legacy_keys_always_allowed(self):
        self.assertTrue(auth.embeddings_allowed_for_key("legacy-api"))
        self.assertTrue(auth.embeddings_allowed_for_key("legacy-admin"))

    def test_grant_and_revoke_hot(self):
        auth.add_user_key("alice", key="alice-key")
        self.assertTrue(auth.set_user_key_embeddings("alice-key", True))
        self.assertTrue(auth.embeddings_allowed_for_key("alice-key"))
        # persisted + reload round-trip
        self.assertTrue(auth.reload_auth_keys())
        self.assertTrue(auth.embeddings_allowed_for_key("alice-key"))
        self.assertTrue(auth.set_user_key_embeddings("alice-key", False))
        self.assertFalse(auth.embeddings_allowed_for_key("alice-key"))

    def test_add_with_allow_embeddings(self):
        uk = auth.add_user_key("bob", key="bob-key", allow_embeddings=True)
        self.assertTrue(uk.allow_embeddings)
        self.assertTrue(auth.embeddings_allowed_for_key("bob-key"))

    def test_banned_key_denied_even_if_allowed(self):
        auth.add_user_key("eve", key="eve-key", allow_embeddings=True)
        auth.set_user_key_banned("eve-key", True)
        self.assertFalse(auth.embeddings_allowed_for_key("eve-key"))

    def test_unknown_key_denied(self):
        self.assertFalse(auth.embeddings_allowed_for_key("nope"))
        self.assertFalse(auth.embeddings_allowed_for_key(None))

    def test_disable_auth_allows_all(self):
        auth.DISABLE_AUTH = True
        self.assertTrue(auth.embeddings_allowed_for_key("anything"))

    def test_set_embeddings_unknown_key(self):
        self.assertFalse(auth.set_user_key_embeddings("nope", True))


def _fake_cfg(nq=4, kv=2, hd=256, inter=2048, hidden=512, layers=24):
    per_layer = {}
    for i in range(layers):
        full = (i % 6 == 5)
        per_layer[i] = types.SimpleNamespace(
            head_dim=512 if full else hd,
            num_key_value_heads=1 if full else kv,
        )
    return types.SimpleNamespace(
        num_attention_heads=nq,
        intermediate_size=inter,
        hidden_size=hidden,
        num_hidden_layers=layers,
        rms_norm_eps=1e-6,
        layer_types=["full_attention" if i % 6 == 5 else "sliding_attention"
                     for i in range(layers)],
        per_layer_config=per_layer,
    )


def _fake_layer_weights(cfg, i, hidden=512):
    tc = cfg.per_layer_config[i]
    hd, kv = tc.head_dim, tc.num_key_value_heads
    nq, inter = cfg.num_attention_heads, cfg.intermediate_size
    g = torch.Generator().manual_seed(i)
    def r(*shape):
        return torch.randn(*shape, generator=g)
    return {
        "self_attn.q_proj.weight": r(nq * hd, hidden),
        "self_attn.k_proj.weight": r(kv * hd, hidden),
        "self_attn.v_proj.weight": r(kv * hd, hidden),
        "self_attn.o_proj.weight": r(hidden, nq * hd),
        "self_attn.q_norm.weight": r(hd),
        "self_attn.k_norm.weight": r(hd),
        "mlp.gate_proj.weight": r(inter, hidden),
        "mlp.up_proj.weight": r(inter, hidden),
        "mlp.down_proj.weight": r(hidden, inter),
        "input_layernorm.weight": r(hidden),
        "post_attention_layernorm.weight": r(hidden),
        "pre_feedforward_layernorm.weight": r(hidden),
        "post_feedforward_layernorm.weight": r(hidden),
        "ple_block.per_layer_input_gate.weight": r(hidden, hidden),
        "ple_block.per_layer_projection.weight": r(hidden, hidden),
        "ple_block.post_per_layer_input_norm.weight": r(hidden),
        "layer_scalar": torch.ones(1),
    }


class TestSharding(unittest.TestCase):
    def test_split_ranges(self):
        self.assertEqual(_split_ranges(4, 4), [(0, 1), (1, 1), (2, 1), (3, 1)])
        self.assertEqual(_split_ranges(4, 3), [(0, 2), (2, 1), (3, 1)])
        self.assertEqual(_split_ranges(2048, 4), [(0, 512), (512, 512), (1024, 512), (1536, 512)])
        self.assertEqual(sum(n for _, n in _split_ranges(7, 3)), 7)

    def test_shard_shapes_and_kv_map(self):
        cfg = _fake_cfg()
        cpu = torch.device("cpu")
        for world in (1, 2, 3, 4):
            devices = [cpu] * world  # same device, distinct shard slots
            for i in (0, 5):  # sliding (hd256 kv2) + full (hd512 kv1)
                w = _fake_layer_weights(cfg, i)
                s = _LayerShards(w, cfg, i, devices, torch.float32, int8=False)
                tc = cfg.per_layer_config[i]
                hd = tc.head_dim
                total_q = sum(m[1] for m in s.q_meta)
                self.assertEqual(total_q, cfg.num_attention_heads)
                # every q head maps to the right kv head
                groups = cfg.num_attention_heads // tc.num_key_value_heads
                for rank in range(world):
                    qs, qn, kn, kv_map = s.q_meta[rank]
                    self.assertEqual(s.q_w[rank].shape[0], qn * hd)
                    self.assertEqual(s.k_w[rank].shape[0], kn * hd)
                    self.assertEqual(s.o_w[rank].shape[1], qn * hd)
                    for j in range(qn):
                        self.assertEqual(int(kv_map[j]), (qs + j) // groups - qs // groups)
                # MLP shards tile the intermediate dim exactly
                self.assertEqual(sum(t.shape[0] for t in s.gate_w), cfg.intermediate_size)
                self.assertEqual(sum(t.shape[1] for t in s.down_w), cfg.intermediate_size)

    def test_int8_roundtrip_and_slice_consistency(self):
        g = torch.Generator().manual_seed(0)
        w = torch.randn(64, 128, generator=g)
        iw = quantize_int8(w)
        deq = iw.dequant(torch.float32)
        rel = (deq - w).norm() / w.norm()
        self.assertLess(float(rel), 0.02)  # ~1% per-channel int8 error
        # slicing the quantized weight == quantizing the sliced weight values
        rows = iw.slice_rows(8, 24).dequant(torch.float32)
        self.assertTrue(torch.equal(rows, deq[8:24]))
        cols = iw.slice_cols(16, 48).dequant(torch.float32)
        self.assertTrue(torch.equal(cols, deq[:, 16:48]))

    def test_int8_shards_match_unsharded_dequant(self):
        cfg = _fake_cfg()
        cpu = torch.device("cpu")
        w = _fake_layer_weights(cfg, 0)
        full = _LayerShards(w, cfg, 0, [cpu], torch.float32, int8=True)
        sharded = _LayerShards(w, cfg, 0, [cpu] * 4, torch.float32, int8=True)
        # concat of shard dequants == full dequant (quantize-before-slice)
        q_full = full.q_w[0].dequant(torch.float32)
        q_cat = torch.cat([t.dequant(torch.float32) for t in sharded.q_w])
        self.assertTrue(torch.equal(q_full, q_cat))
        o_full = full.o_w[0].dequant(torch.float32)
        o_cat = torch.cat([t.dequant(torch.float32) for t in sharded.o_w], dim=1)
        self.assertTrue(torch.equal(o_full, o_cat))


if __name__ == "__main__":
    unittest.main(verbosity=2)
