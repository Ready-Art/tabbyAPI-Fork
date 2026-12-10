"""
Native DeBERTa-v2 cross-encoder reranker backend (ReadyArt fork).

Runs mixedbread-ai/mxbai-rerank-xsmall-v1 (DebertaV2ForSequenceClassification,
70.8M params) CONCURRENTLY with the main generation model and the embedding
model:

- Primary execution on CPU/RAM with multi-threaded torch ops (fp32 compute).
- Optional weight-only INT8 (per-output-channel symmetric scales, same scheme
  as the embedding backend) to cut RAM/VRAM ~4x vs fp32.
- Optional VRAM offload of the trailing N transformer layers (+ pooler +
  classifier head). When the main model runs tensor-parallel (MP/SP/native TP),
  the offloaded layers are TP-SHARDED across the same GPUs (attention heads +
  MLP intermediate split; LayerNorms/residual stay on the home device), so no
  single card takes the whole reranker. The 128k-vocab word-embedding table
  (~49M of the 70.8M params) ALWAYS stays in RAM.
- GPU forwards hold the exllamav2 capture gate (same contract as the embedding
  backend) so they can never race the fork's CUDA-graph captures.

The math is a direct port of transformers' modeling_deberta_v2.py for the
share_att_key=True configuration: disentangled attention with content->content,
content->position and position->content terms, where the position keys/queries
reuse the content query/key projections applied to the (LayerNorm'd) relative
position embeddings, log-bucketed relative positions, post-LN attention/FFN
blocks, CLS-token ContextPooler (dense + gelu) and a 1-unit classifier whose
raw logit is the relevance score.
"""

import asyncio
import math
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from common.logger import xlogger
from common.utils import unwrap

# Shared weight-only INT8 scheme + TP split helpers (single source of truth
# with the embedding backend so both quantize/shard identically).
from backends.embedding.model import (
    quantize_int8,
    _is_int8,
    _linear,
    _split_ranges,
)


def _layer_norm(x, weight, bias, eps):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def _log_bucket_position(rel: torch.Tensor, buckets: int, max_pos: int) -> torch.Tensor:
    """transformers make_log_bucket_position (signed log buckets)."""
    sign = torch.sign(rel)
    mid = buckets // 2
    abs_pos = torch.where(
        (rel < mid) & (rel > -mid),
        torch.tensor(mid - 1).type_as(rel),
        rel.abs(),
    )
    log_pos = (
        torch.ceil(
            torch.log(abs_pos / mid) / math.log((max_pos - 1) / mid) * (mid - 1)
        )
        + mid
    )
    return torch.where(abs_pos <= mid, rel.type_as(log_pos), log_pos * sign)


class _RerankLayerShards:
    """One DeBERTa-v2 layer's weights, sharded across `devices` (home = devices[0]).

    Column-parallel: query/key/value (head split, biases sliced) and the FFN
    intermediate dense. Row-parallel: attention output dense + FFN output dense
    (input dim split, partial sums reduced to home; biases added once on home).
    The post-attention/post-FFN LayerNorms live on home. The position terms
    reuse each rank's own q/k shards applied to the relative embeddings, so
    they shard exactly like the content terms. With a single device this
    degenerates to the plain full-weight layer (no transfers).
    """

    def __init__(self, weights: dict, cfg, devices: list, dtype, int8: bool):
        self.devices = devices
        self.home = devices[0]
        self.world = len(devices)
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_heads = cfg.num_attention_heads
        self.hidden = cfg.hidden_size
        self.inter = cfg.intermediate_size
        self.eps = cfg.layer_norm_eps
        self.pos_att_type = list(cfg.pos_att_type or []) if getattr(cfg, "relative_attention", False) else []
        self.scale_factor = 1 + sum(t in self.pos_att_type for t in ("c2p", "p2c"))

        hd = self.head_dim
        nq = self.n_heads
        inter = self.inter

        def prep(w):
            # quantize BEFORE slicing so TP shards carry the exact same
            # quantization as the unsharded INT8 path
            return quantize_int8(w) if int8 else w

        q_full = prep(weights["attention.self.query_proj.weight"])
        k_full = prep(weights["attention.self.key_proj.weight"])
        v_full = prep(weights["attention.self.value_proj.weight"])
        ao_full = prep(weights["attention.output.dense.weight"])
        ai_full = prep(weights["intermediate.dense.weight"])
        ff_full = prep(weights["output.dense.weight"])

        self.q_w, self.k_w, self.v_w, self.ao_w = [], [], [], []
        self.ai_w, self.ff_w = [], []
        self.q_b, self.k_b, self.v_b, self.ai_b = [], [], [], []
        self.q_meta = []

        q_ranges = _split_ranges(nq, self.world)
        mlp_ranges = _split_ranges(inter, self.world)
        for r, d in enumerate(devices):
            qs, qn = q_ranges[r]
            ms, mn = mlp_ranges[r]

            def put(w, rows=None, cols=None):
                if _is_int8(w):
                    if rows is not None:
                        w = w.slice_rows(*rows)
                    if cols is not None:
                        w = w.slice_cols(*cols)
                    return w.to(device=d, dtype=torch.float32)
                t = w
                if rows is not None:
                    t = t[rows[0]:rows[1]]
                if cols is not None:
                    t = t[:, cols[0]:cols[1]]
                return t.to(device=d, dtype=dtype).contiguous()

            def put_b(name, rows=None):
                b = weights[name]
                if rows is not None:
                    b = b[rows[0]:rows[1]]
                # compute dtype: an fp32 bias would promote the bf16 GPU
                # activations and break the next GEMM's dtype contract
                return b.to(device=d, dtype=dtype).contiguous()

            self.q_w.append(put(q_full, rows=(qs * hd, (qs + qn) * hd)))
            self.k_w.append(put(k_full, rows=(qs * hd, (qs + qn) * hd)))
            self.v_w.append(put(v_full, rows=(qs * hd, (qs + qn) * hd)))
            self.ao_w.append(put(ao_full, cols=(qs * hd, (qs + qn) * hd)))
            self.ai_w.append(put(ai_full, rows=(ms, ms + mn)))
            self.ff_w.append(put(ff_full, cols=(ms, ms + mn)))
            self.q_b.append(put_b("attention.self.query_proj.bias", (qs * hd, (qs + qn) * hd)))
            self.k_b.append(put_b("attention.self.key_proj.bias", (qs * hd, (qs + qn) * hd)))
            self.v_b.append(put_b("attention.self.value_proj.bias", (qs * hd, (qs + qn) * hd)))
            self.ai_b.append(put_b("intermediate.dense.bias", (ms, ms + mn)))
            self.q_meta.append((qs, qn))

        # home-only: row-parallel biases + post LayerNorms (fp32; the LN step
        # upcasts the residual, normalizes in fp32 and casts back — same
        # fp32-norm approach as the embedding backend)
        def home_t(name):
            return weights[name].to(self.home, dtype=torch.float32)

        self.ao_b = home_t("attention.output.dense.bias")
        self.ff_b = home_t("output.dense.bias")
        self.attn_ln_w = home_t("attention.output.LayerNorm.weight")
        self.attn_ln_b = home_t("attention.output.LayerNorm.bias")
        self.ffn_ln_w = home_t("output.LayerNorm.weight")
        self.ffn_ln_b = home_t("output.LayerNorm.bias")

    def forward(self, r: torch.Tensor, rel: dict, pos: dict, mask: dict) -> torch.Tensor:
        """r: residual on home (B,S,H). rel/pos/mask: per-device dicts."""
        home = self.home
        hd = self.head_dim
        scale = math.sqrt(hd * self.scale_factor)

        attn_partials = []
        for rank, d in enumerate(self.devices):
            x = r if d == home else r.to(d)
            B, S, _ = x.shape
            qs, qn = self.q_meta[rank]
            q = (_linear(x, self.q_w[rank]) + self.q_b[rank]).view(B, S, qn, hd).transpose(1, 2)
            k = (_linear(x, self.k_w[rank]) + self.k_b[rank]).view(B, S, qn, hd).transpose(1, 2)
            v = (_linear(x, self.v_w[rank]) + self.v_b[rank]).view(B, S, qn, hd).transpose(1, 2)

            scores = q @ (k.transpose(-1, -2) / scale)
            if self.pos_att_type:
                rel_d = rel[d]
                P = rel_d.shape[0]
                # position keys/queries reuse the content q/k projections
                pq = (_linear(rel_d, self.q_w[rank]) + self.q_b[rank]).view(1, P, qn, hd).transpose(1, 2)
                pk = (_linear(rel_d, self.k_w[rank]) + self.k_b[rank]).view(1, P, qn, hd).transpose(1, 2)
                c2p_idx, p2c_idx = pos[d]
                if "c2p" in self.pos_att_type:
                    c2p = torch.gather(
                        q @ pk.transpose(-1, -2), -1, c2p_idx.expand(B, qn, S, S)
                    )
                    scores = scores + c2p / scale
                if "p2c" in self.pos_att_type:
                    p2c = torch.gather(
                        k @ pq.transpose(-1, -2), -1, p2c_idx.expand(B, qn, S, S)
                    ).transpose(-1, -2)
                    scores = scores + p2c / scale

            scores = scores.masked_fill(~mask[d], torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores, dim=-1)
            ctx = (probs @ v).transpose(1, 2).reshape(B, S, qn * hd)
            attn_partials.append(_linear(ctx, self.ao_w[rank]))

        attn = attn_partials[0]
        for p in attn_partials[1:]:
            attn = attn + p.to(home)
        r = _layer_norm(
            attn.float() + self.ao_b + r.float(), self.attn_ln_w, self.attn_ln_b, self.eps
        ).to(r.dtype)

        ffn_partials = []
        for rank, d in enumerate(self.devices):
            x = r if d == home else r.to(d)
            h = F.gelu(_linear(x, self.ai_w[rank]) + self.ai_b[rank])
            ffn_partials.append(_linear(h, self.ff_w[rank]))

        ffn = ffn_partials[0]
        for p in ffn_partials[1:]:
            ffn = ffn + p.to(home)
        r = _layer_norm(
            ffn.float() + self.ff_b + r.float(), self.ffn_ln_w, self.ffn_ln_b, self.eps
        ).to(r.dtype)
        return r


class RerankContainer:
    """Concurrent CPU-first cross-encoder reranker (DeBERTa-v2, share_att_key)."""

    def __init__(self, model_directory: pathlib.Path):
        self.model_dir = model_directory
        self.loaded = False
        self.engine = None  # compat with the infinity-container loaded check
        self._executor: Optional[ThreadPoolExecutor] = None
        self._layers: List[_RerankLayerShards] = []
        self._cpu_layer_count = 0
        self._devices: list = []
        self._gpu_dtype = torch.bfloat16
        self.max_seq_len = 512
        self.int8 = False
        self.gpu_layers = 0

    # ---- load ----

    async def load(self, **kwargs):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync, kwargs)

    def _resolve_devices(self, gpu_layers: int, n_heads: int) -> list:
        if gpu_layers <= 0 or not torch.cuda.is_available():
            return []
        # Shard across the main model's TP devices when it uses TP (MP path:
        # master keeps device 0 in-process; workers own the rest). Never more
        # ranks than attention heads (a zero-head rank cannot run attention).
        from common import model as model_module

        c = model_module.container
        world = 1
        if c is not None and getattr(c, "use_tp", False):
            split = getattr(c, "gpu_split", None)
            world = len(split) if split else torch.cuda.device_count()
        world = min(world, torch.cuda.device_count(), n_heads)
        return list(range(world))

    def _load_sync(self, kwargs: dict):
        from transformers import AutoConfig, AutoTokenizer

        device_cfg = unwrap(kwargs.get("rerank_device"), "cpu")
        self.int8 = bool(unwrap(kwargs.get("rerank_int8"), False))
        threads = int(unwrap(kwargs.get("rerank_cpu_threads"), 0))
        # exllamav2 sets torch's global intra-op threads to 1 at import; the
        # rerank forward sets its own count INSIDE the worker thread around
        # each forward and restores it afterwards (same contract as embeddings).
        self._cpu_threads = threads if threads > 0 else min(16, os.cpu_count() or 1)
        self.max_seq_len = int(unwrap(kwargs.get("rerank_max_seq_len"), 512))

        cfg = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        if getattr(cfg, "model_type", None) != "deberta-v2":
            raise ValueError(
                f"The native rerank backend supports deberta-v2 models only "
                f"(got {getattr(cfg, 'model_type', None)})."
            )
        if getattr(cfg, "position_biased_input", False):
            raise ValueError("Native rerank backend: position_biased_input models are not supported.")
        if getattr(cfg, "type_vocab_size", 0) > 0:
            raise ValueError("Native rerank backend: token-type embeddings are not supported.")
        if not getattr(cfg, "share_att_key", False) and getattr(cfg, "relative_attention", False):
            raise ValueError(
                "Native rerank backend: only share_att_key=true models are supported "
                "(separate pos_key_proj/pos_query_proj weights are not ported)."
            )
        if getattr(cfg, "conv_kernel_size", 0) > 0:
            raise ValueError("Native rerank backend: conv-layer models are not supported.")
        if getattr(cfg, "embedding_size", cfg.hidden_size) != cfg.hidden_size:
            raise ValueError("Native rerank backend: embedding_size != hidden_size is not supported.")
        self.cfg = cfg
        n_layers = cfg.num_hidden_layers

        gpu_layers = int(unwrap(kwargs.get("rerank_gpu_layers"), 0))
        if device_cfg == "cuda":
            gpu_layers = n_layers
        gpu_layers = max(0, min(gpu_layers, n_layers))
        self.gpu_layers = gpu_layers
        self._devices = self._resolve_devices(gpu_layers, cfg.num_attention_heads)
        if gpu_layers > 0 and not self._devices:
            xlogger.warning("Rerank VRAM offload requested but CUDA is unavailable; staying on CPU.")
            gpu_layers = 0
            self.gpu_layers = 0
        self._cpu_layer_count = n_layers - gpu_layers

        if threads > 0:
            torch.set_num_threads(threads)  # best-effort; per-forward set is authoritative

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.tokenizer.padding_side = "right"

        st_path = self.model_dir / "model.safetensors"
        raw = {}
        with safe_open(str(st_path), framework="pt") as f:
            for key in f.keys():
                raw[key] = f.get_tensor(key).float()

        cpu = torch.device("cpu")
        home = self._devices[0] if self._devices else cpu
        gdt = self._gpu_dtype

        def cpu_weight(name):
            w = raw[name]
            return quantize_int8(w) if self.int8 else w

        # word embeddings + embedding LN always in RAM (the 128k vocab table is
        # ~49M of the 70.8M params)
        self._embed = cpu_weight("deberta.embeddings.word_embeddings.weight")
        self._emb_ln_w = raw["deberta.embeddings.LayerNorm.weight"]
        self._emb_ln_b = raw["deberta.embeddings.LayerNorm.bias"]
        self._eps = cfg.layer_norm_eps

        # relative position embeddings + their LN: home only (tiny, 512xH);
        # the LN'd table is distributed per device each forward
        self.relative_attention = bool(getattr(cfg, "relative_attention", False))
        if self.relative_attention:
            self._rel_raw = raw["deberta.encoder.rel_embeddings.weight"].to(home)
            self._rel_ln_w = raw["deberta.encoder.LayerNorm.weight"].to(home)
            self._rel_ln_b = raw["deberta.encoder.LayerNorm.bias"].to(home)
            self._buckets = int(getattr(cfg, "position_buckets", -1))
            max_rel = int(getattr(cfg, "max_relative_positions", -1))
            self._max_rel = max_rel if max_rel > 0 else cfg.max_position_embeddings
            self._att_span = self._buckets if self._buckets > 0 else self._max_rel

        # transformer layers: leading ones on CPU, trailing N sharded on GPU(s)
        self._layers = []
        for i in range(n_layers):
            prefix = f"deberta.encoder.layer.{i}."
            lw = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
            if i < self._cpu_layer_count:
                devices, dtype = [cpu], torch.float32
            else:
                devices, dtype = self._devices, gdt
            self._layers.append(_RerankLayerShards(lw, cfg, devices, dtype, self.int8))

        # pooler + classifier follow the last layer's placement
        head_dev = home if self._devices else cpu
        head_dt = gdt if self._devices else torch.float32

        def head_weight(name):
            w = raw[name]
            if self.int8:
                return quantize_int8(w).to(device=head_dev, dtype=torch.float32)
            return w.to(device=head_dev, dtype=head_dt)

        self._pool_w = head_weight("pooler.dense.weight")
        self._pool_b = raw["pooler.dense.bias"].to(head_dev, dtype=head_dt)
        self._cls_w = head_weight("classifier.weight")
        self._cls_b = raw["classifier.bias"].to(head_dev, dtype=head_dt)

        del raw

        # VRAM footprint estimate (shards only; CUDA contexts on non-master
        # devices add ~250-400 MB each on first touch)
        if self._devices:
            per_dev = {d: 0 for d in self._devices}
            for layer in self._layers[self._cpu_layer_count:]:
                for rank, d in enumerate(self._devices):
                    for w in (layer.q_w[rank], layer.k_w[rank], layer.v_w[rank],
                              layer.ao_w[rank], layer.ai_w[rank], layer.ff_w[rank]):
                        per_dev[d] += w.nbytes() if _is_int8(w) else w.numel() * w.element_size()
            for d in self._devices:
                xlogger.info(
                    f"Rerank offload: cuda:{d} ~{per_dev[d] / 1024**2:.0f} MiB of layer shards"
                    + (" (+ new CUDA context ~300 MiB)" if d != 0 else "")
                )

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")
        self.loaded = True
        xlogger.info(
            f"Reranker loaded: {self.model_dir.name} ({n_layers} layers, "
            f"{self._cpu_layer_count} CPU / {gpu_layers} GPU"
            f"{', TP x' + str(len(self._devices)) if len(self._devices) > 1 else ''}), "
            f"{'INT8' if self.int8 else 'fp32/bf16'}, "
            f"max_seq_len {self.max_seq_len}, cpu threads {self._cpu_threads}."
        )

    # ---- forward ----

    def _gpu_gate(self):
        # Serialize GPU forwards against master-process CUDA-graph capture
        # (same contract as the embedding backend; CPU-only needs no gate).
        from contextlib import nullcontext

        if not self._devices:
            return nullcontext()
        try:
            from exllamav2.capture_gate import capture_gate
        except ImportError:
            return nullcontext()
        return capture_gate()

    def _rel_positions(self, S: int):
        """(c2p_idx, p2c_idx) (1,S,S) long tensors on CPU."""
        ids = torch.arange(S, dtype=torch.long)
        rel = ids[:, None] - ids[None, :]
        if self._buckets > 0:
            rel = _log_bucket_position(rel, self._buckets, self._max_rel)
        else:
            rel = torch.clamp(rel, -self._max_rel, self._max_rel) + self._max_rel
        # the log-bucket math runs in float; indices must be long (the
        # reference casts back via build_relative_position's .to(torch.long))
        rel = rel.to(torch.long)
        span = self._att_span
        c2p = torch.clamp(rel + span, 0, span * 2 - 1).unsqueeze(0)
        p2c = torch.clamp(-rel + span, 0, span * 2 - 1).unsqueeze(0)
        return c2p, p2c

    @torch.inference_mode()
    def _forward_sync(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
        prev_threads = torch.get_num_threads()
        if prev_threads != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)
        try:
            with self._gpu_gate():
                return self._forward_impl(input_ids, attention_mask)
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)

    def _forward_impl(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
        B, S = input_ids.shape
        cpu = torch.device("cpu")
        pad = attention_mask.bool()

        # embed (CPU fp32) + LN + zero padded rows
        if _is_int8(self._embed):
            x = F.embedding(input_ids, self._embed.q).float() * self._embed.s[input_ids].unsqueeze(-1)
        else:
            x = F.embedding(input_ids, self._embed)
        x = _layer_norm(x, self._emb_ln_w, self._emb_ln_b, self._eps)
        x = x * pad.unsqueeze(-1)

        ext = pad[:, None, None, :] & pad[:, None, :, None]  # (B,1,S,S)

        def rel_for(devices, dtype):
            if not self.relative_attention:
                return {d: None for d in devices}
            rel = _layer_norm(self._rel_raw, self._rel_ln_w, self._rel_ln_b, self._eps)
            return {d: rel.to(device=d, dtype=dtype) for d in devices}

        def pos_for(devices):
            if not self.relative_attention:
                return {d: (None, None) for d in devices}
            c2p, p2c = self._rel_positions(S)
            return {d: (c2p.to(d), p2c.to(d)) for d in devices}

        r = x
        if self._cpu_layer_count > 0:
            cpu_rel = rel_for([cpu], torch.float32)
            cpu_pos = pos_for([cpu])
            cpu_mask = {cpu: ext}
            for i in range(self._cpu_layer_count):
                r = self._layers[i].forward(r, cpu_rel, cpu_pos, cpu_mask)

        if self._devices:
            home = self._devices[0]
            r = r.to(home, dtype=self._gpu_dtype)
            gpu_rel = rel_for(self._devices, self._gpu_dtype)
            gpu_pos = pos_for(self._devices)
            gpu_mask = {d: ext.to(d) for d in self._devices}
            for i in range(self._cpu_layer_count, len(self._layers)):
                r = self._layers[i].forward(r, gpu_rel, gpu_pos, gpu_mask)

        # CLS pooler (dense + gelu) + classifier; raw logit = relevance score
        h = r[:, 0]
        pooled = F.gelu(_linear(h, self._pool_w) + self._pool_b)
        logits = _linear(pooled, self._cls_w) + self._cls_b
        return logits[:, 0].float().cpu().numpy()

    async def generate(self, query: str, documents: List[str]) -> dict:
        if not self.loaded:
            raise RuntimeError("Rerank model is not loaded.")
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string.")
        if not documents:
            raise ValueError("documents must be a non-empty list of strings.")

        enc = self.tokenizer(
            [query] * len(documents),
            list(documents),
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        usage = int(attention_mask.sum().item())

        loop = asyncio.get_event_loop()
        chunks = []
        # Sub-batch to bound the S^2 attention memory on long padded batches
        step = 16
        for start in range(0, len(documents), step):
            ids = input_ids[start:start + step]
            mask = attention_mask[start:start + step]
            keep = int(mask.sum(dim=0).gt(0).sum().item())
            ids, mask = ids[:, :keep], mask[:, :keep]
            scores = await loop.run_in_executor(
                self._executor, self._forward_sync, ids, mask
            )
            chunks.append(scores)

        scores = list(np.concatenate(chunks, axis=0)) if chunks else []
        return {"scores": [float(s) for s in scores], "usage": usage}

    # ---- unload ----

    async def unload(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._layers = []
        self._embed = None
        self._pool_w = None
        self._cls_w = None
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        xlogger.info("Reranker unloaded.")
