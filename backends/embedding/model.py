"""
Native EmbeddingGemma-2 backend (ReadyArt fork).

Runs google/embeddinggemma-2 (text tower only) CONCURRENTLY with the main
generation model:

- Primary execution on CPU/RAM with multi-threaded torch ops (fp32 compute;
  the model card forbids fp16 -- bf16 storage is upcast, never fp16).
- Optional weight-only INT8 (per-output-channel symmetric scales) to cut
  RAM/VRAM ~4x vs fp32 / ~2x vs bf16.
- Optional VRAM offload of the trailing N transformer layers (+ final norm +
  embedding projection). When the main model runs tensor-parallel (MP/SP/native
  TP), the offloaded layers are TP-SHARDED across the same GPUs (attention heads
  + MLP intermediate split; norms/PLE blocks/residual stay on the home device),
  so no single card takes the whole embedding model. The master process already
  owns device 0 on the MP path; other devices get a small CUDA context.
- The embed table + per-layer-embedding (PLE) projection always stay in RAM
  (cheap gather + one small linear), keeping the VRAM footprint minimal.

Embeddings = mean pooling over the projected token states + L2 normalize
(sentence-transformers pipeline: Transformer -> mean Pooling -> Normalize).
MRL truncation (`dimensions`) keeps the leading dims and re-normalizes.

The text-tower math is a direct port of transformers'
modeling_embedding_gemma2.py (bidirectional encoder, SWA 512 + full attention,
per-layer head_dim 256/512, q/k/v RMSNorm, scaling=1.0, PLE gate block).
"""

import asyncio
import json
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


class Int8Weight:
    """Weight-only INT8: symmetric per-output-channel scales (fp32)."""

    __slots__ = ("q", "s")

    def __init__(self, q: torch.Tensor, s: torch.Tensor):
        self.q = q  # int8 (out, in)
        self.s = s  # fp32 (out,)

    def to(self, device=None, dtype=None):
        return Int8Weight(
            self.q.to(device=device),
            self.s.to(device=device, dtype=dtype),
        )

    def dequant(self, dtype) -> torch.Tensor:
        return self.q.to(dtype=dtype) * self.s.to(dtype=dtype).unsqueeze(1)

    def slice_rows(self, start: int, end: int) -> "Int8Weight":
        return Int8Weight(self.q[start:end], self.s[start:end])

    def slice_cols(self, start: int, end: int) -> "Int8Weight":
        return Int8Weight(self.q[:, start:end], self.s)

    def nbytes(self) -> int:
        return self.q.numel() + self.s.numel() * 4


def quantize_int8(w: torch.Tensor) -> Int8Weight:
    w = w.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return Int8Weight(q, scale)


def _is_int8(w) -> bool:
    return isinstance(w, Int8Weight)


def _linear(x: torch.Tensor, w) -> torch.Tensor:
    if _is_int8(w):
        w = w.dequant(x.dtype)
    return F.linear(x, w)


def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        xf = xf * weight.float()
    return xf.to(x.dtype)


def _split_ranges(total: int, world: int):
    """Contiguous (start, size) chunks, remainder spread over the first ranks."""
    base, rem = divmod(total, world)
    out = []
    start = 0
    for r in range(world):
        size = base + (1 if r < rem else 0)
        out.append((start, size))
        start += size
    return out


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _LayerShards:
    """One encoder layer's weights, sharded across `devices` (home = devices[0]).

    Column-parallel: q/k/v/gate/up (output dim split). Row-parallel: o/down
    (input dim split, partial sums reduced to home). input_layernorm and
    pre_feedforward_layernorm are replicated (tiny); post norms, the PLE block
    and layer_scalar live on home only. With a single device this degenerates
    to the plain full-weight layer (no transfers).
    """

    def __init__(self, weights: dict, cfg, layer_idx: int, devices: list, dtype, int8: bool):
        self.devices = devices
        self.home = devices[0]
        self.layer_idx = layer_idx
        tc = cfg.per_layer_config[layer_idx]
        self.head_dim = tc.head_dim
        self.num_kv_heads = tc.num_key_value_heads
        self.groups = cfg.num_attention_heads // self.num_kv_heads
        self.layer_type = cfg.layer_types[layer_idx]
        self.eps = cfg.rms_norm_eps
        self.world = len(devices)

        hd = self.head_dim
        nq = cfg.num_attention_heads
        inter = cfg.intermediate_size

        def prep(w):
            # weights arrive fp32 (CPU) -- quantize BEFORE slicing so TP shards
            # carry the exact same quantization as the unsharded INT8 path
            if int8:
                return quantize_int8(w)
            return w

        q_full = prep(weights["self_attn.q_proj.weight"])
        k_full = prep(weights["self_attn.k_proj.weight"])
        v_full = prep(weights["self_attn.v_proj.weight"])
        o_full = prep(weights["self_attn.o_proj.weight"])
        gate_full = prep(weights["mlp.gate_proj.weight"])
        up_full = prep(weights["mlp.up_proj.weight"])
        down_full = prep(weights["mlp.down_proj.weight"])

        self.q_w, self.k_w, self.v_w, self.o_w = [], [], [], []
        self.gate_w, self.up_w, self.down_w = [], [], []
        self.in_norm, self.pre_ffn_norm = [], []
        self.q_norm_w, self.k_norm_w = [], []
        self.q_meta = []

        q_ranges = _split_ranges(nq, self.world)
        mlp_ranges = _split_ranges(inter, self.world)
        for r, d in enumerate(devices):
            qs, qn = q_ranges[r]
            ks = qs // self.groups
            ke = (qs + qn - 1) // self.groups + 1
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

            self.q_w.append(put(q_full, rows=(qs * hd, (qs + qn) * hd)))
            self.k_w.append(put(k_full, rows=(ks * hd, ke * hd)))
            self.v_w.append(put(v_full, rows=(ks * hd, ke * hd)))
            self.o_w.append(put(o_full, cols=(qs * hd, (qs + qn) * hd)))
            self.gate_w.append(put(gate_full, rows=(ms, ms + mn)))
            self.up_w.append(put(up_full, rows=(ms, ms + mn)))
            self.down_w.append(put(down_full, cols=(ms, ms + mn)))

            # replicated tiny norms (fp32)
            self.in_norm.append(weights["input_layernorm.weight"].to(d))
            self.pre_ffn_norm.append(weights["pre_feedforward_layernorm.weight"].to(d))
            self.q_norm_w.append(weights["self_attn.q_norm.weight"].to(d))
            self.k_norm_w.append(weights["self_attn.k_norm.weight"].to(d))

            kv_map = torch.tensor(
                [(qs + i) // self.groups - ks for i in range(qn)],
                dtype=torch.long, device=d,
            )
            self.q_meta.append((qs, qn, ke - ks, kv_map))

        # home-only weights
        def home_t(name):
            return weights[name].to(self.home)

        self.post_attn_norm = home_t("post_attention_layernorm.weight")
        self.post_ffn_norm = home_t("post_feedforward_layernorm.weight")
        self.ple_gate = prep(weights["ple_block.per_layer_input_gate.weight"])
        self.ple_proj = prep(weights["ple_block.per_layer_projection.weight"])
        if _is_int8(self.ple_gate):
            self.ple_gate = self.ple_gate.to(device=self.home, dtype=torch.float32)
            self.ple_proj = self.ple_proj.to(device=self.home, dtype=torch.float32)
        else:
            self.ple_gate = self.ple_gate.to(device=self.home, dtype=dtype)
            self.ple_proj = self.ple_proj.to(device=self.home, dtype=dtype)
        self.ple_norm = home_t("ple_block.post_per_layer_input_norm.weight")
        # keep the residual stream's dtype: an fp32 scalar would promote the
        # bf16 GPU residual to fp32 and break the next layer's GEMM
        self.layer_scalar = home_t("layer_scalar").to(dtype)

    def forward(self, r: torch.Tensor, ple_slice: torch.Tensor,
                mask, rope) -> torch.Tensor:
        """r: residual on home (B,S,H). mask/rope: per-device dicts."""
        home = self.home
        eps = self.eps

        # ---- attention block ----
        o_partials = []
        for rank, d in enumerate(self.devices):
            x = r if d == home else r.to(d)
            x = _rms_norm(x, self.in_norm[rank], eps)
            qs, qn, kn, kv_map = self.q_meta[rank]
            B, S, _ = x.shape
            hd = self.head_dim
            q = _linear(x, self.q_w[rank]).view(B, S, qn, hd).transpose(1, 2)
            k = _linear(x, self.k_w[rank]).view(B, S, kn, hd).transpose(1, 2)
            v = _linear(x, self.v_w[rank]).view(B, S, kn, hd).transpose(1, 2)
            q = _rms_norm(q, self.q_norm_w[rank], eps)
            k = _rms_norm(k, self.k_norm_w[rank], eps)
            v = _rms_norm(v, None, eps)
            c, s = rope[d]
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
            q = q * c + _rotate_half(q) * s
            k = k * c + _rotate_half(k) * s
            if kn != qn:
                k = k.index_select(1, kv_map)
                v = v.index_select(1, kv_map)
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask[d], scale=1.0
            )
            attn = attn.transpose(1, 2).reshape(B, S, qn * hd)
            o_partials.append(_linear(attn, self.o_w[rank]))

        o = o_partials[0]
        for p in o_partials[1:]:
            o = o + p.to(home)
        r = r + _rms_norm(o, self.post_attn_norm, eps)

        # ---- MLP block ----
        d_partials = []
        for rank, d in enumerate(self.devices):
            x = r if d == home else r.to(d)
            x = _rms_norm(x, self.pre_ffn_norm[rank], eps)
            g = _linear(x, self.gate_w[rank])
            u = _linear(x, self.up_w[rank])
            h = F.gelu(g, approximate="tanh") * u
            d_partials.append(_linear(h, self.down_w[rank]))

        mlp = d_partials[0]
        for p in d_partials[1:]:
            mlp = mlp + p.to(home)
        r = r + _rms_norm(mlp, self.post_ffn_norm, eps)

        # ---- PLE block (home) ----
        h = _linear(r, self.ple_gate)
        h = F.gelu(h, approximate="tanh") * ple_slice
        h = _linear(h, self.ple_proj)
        h = _rms_norm(h, self.ple_norm, eps)
        r = (r + h) * self.layer_scalar
        return r


class EmbeddingGemmaContainer:
    """Concurrent CPU-first embedding container for EmbeddingGemma-2."""

    def __init__(self, model_directory: pathlib.Path):
        self.model_dir = model_directory
        self.loaded = False
        self.engine = None  # compat with the infinity-container loaded check
        self._executor: Optional[ThreadPoolExecutor] = None
        self._weights = {}
        self._layers: List[_LayerShards] = []
        self._cpu_layer_count = 0
        self._devices: list = []
        self._gpu_dtype = torch.bfloat16
        self._prompts = {}
        self.max_seq_len = 2048
        self.embedding_dim = 768
        self.int8 = False
        self.gpu_layers = 0

    # ---- load ----

    async def load(self, **kwargs):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync, kwargs)

    def _resolve_devices(self, gpu_layers: int) -> list:
        if gpu_layers <= 0 or not torch.cuda.is_available():
            return []
        # Shard across the main model's TP devices when it uses TP (MP path:
        # master keeps device 0 in-process; workers own the rest).
        from common import model as model_module

        c = model_module.container
        world = 1
        if c is not None and getattr(c, "use_tp", False):
            split = getattr(c, "gpu_split", None)
            world = len(split) if split else torch.cuda.device_count()
        return list(range(min(world, torch.cuda.device_count())))

    def _load_sync(self, kwargs: dict):
        from transformers import AutoConfig, AutoTokenizer

        device_cfg = unwrap(kwargs.get("embeddings_device"), "cpu")
        self.int8 = bool(unwrap(kwargs.get("embeddings_int8"), False))
        threads = int(unwrap(kwargs.get("embeddings_cpu_threads"), 0))
        # exllamav2 sets torch's global intra-op threads to 1 at import (GPU
        # dispatch latency). The embedding forward sets its own thread count
        # INSIDE the worker thread around each forward (a main-thread
        # set_num_threads does not reliably resize an already-initialized
        # pool) and restores the previous value afterwards.
        self._cpu_threads = threads if threads > 0 else min(16, os.cpu_count() or 1)
        self.max_seq_len = int(unwrap(kwargs.get("embeddings_max_seq_len"), 2048))

        hf_cfg = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        if getattr(hf_cfg, "model_type", None) != "embedding_gemma2":
            raise ValueError(
                f"The native embedding backend supports embedding_gemma2 models only "
                f"(got {getattr(hf_cfg, 'model_type', None)})."
            )
        cfg = hf_cfg.text_config
        self.cfg = cfg
        self.embedding_dim = cfg.embedding_dim
        n_layers = cfg.num_hidden_layers

        gpu_layers = int(unwrap(kwargs.get("embeddings_gpu_layers"), 0))
        if device_cfg == "cuda":
            gpu_layers = n_layers
        gpu_layers = max(0, min(gpu_layers, n_layers))
        self.gpu_layers = gpu_layers
        self._devices = self._resolve_devices(gpu_layers)
        if gpu_layers > 0 and not self._devices:
            xlogger.warning("Embedding VRAM offload requested but CUDA is unavailable; staying on CPU.")
            gpu_layers = 0
            self.gpu_layers = 0
        self._cpu_layer_count = n_layers - gpu_layers

        if threads > 0:
            torch.set_num_threads(threads)  # best-effort; per-forward set is authoritative

        # ---- tokenizer + task prompts ----
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.tokenizer.padding_side = "right"
        st_cfg_path = self.model_dir / "config_sentence_transformers.json"
        if st_cfg_path.exists():
            self._prompts = json.loads(st_cfg_path.read_text()).get("prompts", {}) or {}

        # ---- text-tower weights only (skip vision/audio towers) ----
        st_path = self.model_dir / "model.safetensors"
        raw = {}
        with safe_open(str(st_path), framework="pt") as f:
            for key in f.keys():
                if key.startswith("language_model."):
                    raw[key[len("language_model."):]] = f.get_tensor(key).float()

        cpu = torch.device("cpu")
        home = self._devices[0] if self._devices else cpu
        gdt = self._gpu_dtype

        def cpu_weight(name):
            w = raw[name]
            return quantize_int8(w) if self.int8 else w

        # embed table + PLE always in RAM
        self._embed = cpu_weight("embed_tokens.weight")
        self._embed_scale = float(cfg.hidden_size) ** 0.5
        self._ple_proj = cpu_weight("ple.per_layer_model_projection.weight")
        self._ple_scale = float(cfg.hidden_size) ** -0.5
        self._ple_norm = raw["ple.per_layer_projection_norm.weight"]
        self._ple_layers = n_layers
        self._ple_dim = cfg.hidden_size_per_layer_input
        self._eps = cfg.rms_norm_eps

        # transformer layers: leading ones on CPU, trailing N sharded on GPU(s)
        self._layers = []
        for i in range(n_layers):
            prefix = f"layers.{i}."
            lw = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
            if i < self._cpu_layer_count:
                devices, dtype = [cpu], torch.float32
            else:
                devices, dtype = self._devices, gdt
            self._layers.append(_LayerShards(lw, cfg, i, devices, dtype, self.int8))

        # final norm + projection follow the last layer's placement
        if self._devices:
            self._final_norm = raw["norm.weight"].to(home)
            proj = raw["embedding_projection.weight"]
            self._final_proj = (
                quantize_int8(proj).to(device=home, dtype=torch.float32)
                if self.int8 else proj.to(device=home, dtype=gdt)
            )
        else:
            self._final_norm = raw["norm.weight"]
            self._final_proj = cpu_weight("embedding_projection.weight")

        del raw
        self._weights = {}

        # VRAM footprint estimate (shards only; CUDA contexts on non-master
        # devices add ~250-400 MB each on first touch)
        if self._devices:
            per_dev = {d: 0 for d in self._devices}
            for layer in self._layers[self._cpu_layer_count:]:
                for rank, d in enumerate(self._devices):
                    for w in (layer.q_w[rank], layer.k_w[rank], layer.v_w[rank], layer.o_w[rank],
                              layer.gate_w[rank], layer.up_w[rank], layer.down_w[rank]):
                        per_dev[d] += w.nbytes() if _is_int8(w) else w.numel() * w.element_size()
            for d in self._devices:
                xlogger.info(
                    f"Embedding offload: cuda:{d} ~{per_dev[d] / 1024**2:.0f} MiB of layer shards"
                    + (" (+ new CUDA context ~300 MiB)" if d != 0 else "")
                )

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embgemma")
        self.loaded = True
        xlogger.info(
            f"EmbeddingGemma-2 loaded: {n_layers} layers "
            f"({self._cpu_layer_count} CPU / {gpu_layers} GPU"
            f"{', TP x' + str(len(self._devices)) if len(self._devices) > 1 else ''}), "
            f"{'INT8' if self.int8 else 'fp32/bf16'}, "
            f"max_seq_len {self.max_seq_len}, cpu threads {self._cpu_threads}."
        )

    # ---- forward ----

    def _ple_forward(self, x: torch.Tensor) -> torch.Tensor:
        p = _linear(x, self._ple_proj) * self._ple_scale
        p = p.view(*x.shape[:-1], self._ple_layers, self._ple_dim)
        return _rms_norm(p, self._ple_norm, self._eps)

    def _build_rope(self, S: int, devices: list, dtype):
        out = {}
        for lt in set(self.cfg.layer_types):
            theta = self.cfg.rope_parameters[lt]["rope_theta"]
            hd = self.cfg.per_layer_config[lt].head_dim
            per_d = {}
            for d in devices:
                inv = 1.0 / (
                    theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=d) / hd)
                )
                freqs = torch.arange(S, dtype=torch.float32, device=d)[:, None] * inv[None, :]
                emb = torch.cat((freqs, freqs), dim=-1)
                per_d[d] = (emb.cos().to(dtype)[None], emb.sin().to(dtype)[None])
            out[lt] = per_d
        return out

    def _build_masks(self, pad: torch.Tensor, S: int, devices: list):
        B = pad.shape[0]
        no_pad = bool(pad.all().item())
        out = {}
        pos = torch.arange(S)
        band = (pos[:, None] - pos[None, :]).abs() <= self.cfg.sliding_window
        for lt in set(self.cfg.layer_types):
            per_d = {}
            for d in devices:
                if lt == "full_attention" and no_pad:
                    per_d[d] = None
                    continue
                m = band[None, None].to(d) if lt == "sliding_attention" else None
                if not no_pad:
                    p = pad.view(B, 1, 1, S).to(d)
                    m = p if m is None else (m & p)
                per_d[d] = None if m is None else m.to(d)
            out[lt] = per_d
        return out

    def _gpu_gate(self):
        # Serialize GPU forwards against master-process CUDA-graph capture:
        # global capture mode forbids other-thread allocations/launches while
        # a capture is active (TP recapture / lazy drafter graphs). CPU-only
        # forwards touch no CUDA and need no gate.
        from contextlib import nullcontext

        if not self._devices:
            return nullcontext()
        try:
            from exllamav2.capture_gate import capture_gate
        except ImportError:
            return nullcontext()
        return capture_gate()

    @torch.inference_mode()
    def _forward_sync(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      dimensions: Optional[int]) -> np.ndarray:
        prev_threads = torch.get_num_threads()
        if prev_threads != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)
        try:
            with self._gpu_gate():
                return self._forward_impl(input_ids, attention_mask, dimensions)
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)

    def _forward_impl(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      dimensions: Optional[int]) -> np.ndarray:
        B, S = input_ids.shape
        cpu = torch.device("cpu")

        # embed (CPU, fp32)
        if _is_int8(self._embed):
            rows = F.embedding(input_ids, self._embed.q).float()
            x = rows * self._embed.s[input_ids].unsqueeze(-1) * self._embed_scale
        else:
            x = F.embedding(input_ids, self._embed) * self._embed_scale

        ple = self._ple_forward(x)  # (B,S,L,D) CPU fp32
        pad = attention_mask.bool()

        cpu_devices = [cpu]
        cpu_masks = self._build_masks(pad, S, cpu_devices)
        cpu_rope = self._build_rope(S, cpu_devices, torch.float32)

        r = x
        for i in range(self._cpu_layer_count):
            layer = self._layers[i]
            lt = layer.layer_type
            r = layer.forward(r, ple[:, :, i, :], cpu_masks[lt], cpu_rope[lt])

        if self._devices:
            home = self._devices[0]
            r = r.to(home, dtype=self._gpu_dtype)
            ple_gpu = ple[:, :, self._cpu_layer_count:, :].to(home, dtype=self._gpu_dtype)
            pad_gpu = pad.to(home)
            gpu_masks = self._build_masks(pad_gpu, S, self._devices)
            gpu_rope = self._build_rope(S, self._devices, self._gpu_dtype)
            for j, i in enumerate(range(self._cpu_layer_count, len(self._layers))):
                layer = self._layers[i]
                lt = layer.layer_type
                r = layer.forward(r, ple_gpu[:, :, j, :], gpu_masks[lt], gpu_rope[lt])
            pool_mask = pad_gpu
        else:
            pool_mask = pad

        r = _rms_norm(r, self._final_norm, self._eps)
        r = _linear(r, self._final_proj)  # (B,S,768)

        # mean pooling (padding excluded) + L2 normalize
        r = r.float() * pool_mask.unsqueeze(-1)
        pooled = r.sum(dim=1) / pool_mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = F.normalize(pooled, p=2, dim=-1)
        if dimensions is not None and dimensions < pooled.shape[-1]:
            pooled = F.normalize(pooled[:, :dimensions], p=2, dim=-1)
        return pooled.cpu().numpy()

    async def generate(self, sentence_input: List[str], dimensions: Optional[int] = None,
                       prompt_name: Optional[str] = None) -> dict:
        if not self.loaded:
            raise RuntimeError("Embedding model is not loaded.")
        if dimensions is not None and not (1 <= dimensions <= self.embedding_dim):
            raise ValueError(
                f"dimensions must be between 1 and {self.embedding_dim} (MRL truncation)."
            )
        if prompt_name is not None:
            if prompt_name not in self._prompts:
                raise ValueError(
                    f"Unknown prompt_name '{prompt_name}'. "
                    f"Available: {sorted(self._prompts.keys())}"
                )
            prefix = self._prompts[prompt_name]
            sentence_input = [prefix + s for s in sentence_input]

        texts = [unwrap(s, "") for s in sentence_input]
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_seq_len, return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        usage = int(attention_mask.sum().item())

        loop = asyncio.get_event_loop()
        chunks = []
        # Sub-batch to bound the S^2 attention memory on long padded batches
        step = 16
        for start in range(0, len(texts), step):
            ids = input_ids[start:start + step]
            mask = attention_mask[start:start + step]
            # re-trim padding to this chunk's longest sequence
            keep = int(mask.sum(dim=0).gt(0).sum().item())
            ids, mask = ids[:, :keep], mask[:, :keep]
            emb = await loop.run_in_executor(
                self._executor, self._forward_sync, ids, mask, dimensions
            )
            chunks.append(emb)

        embeddings = list(np.concatenate(chunks, axis=0)) if chunks else []
        return {"embeddings": embeddings, "usage": usage}

    # ---- unload ----

    async def unload(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._layers = []
        self._embed = None
        self._ple_proj = None
        self._final_proj = None
        self._weights = {}
        self.loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        xlogger.info("EmbeddingGemma-2 unloaded.")
