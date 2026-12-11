"""
Native Gemma-4 vision tower backend (ReadyArt fork).

Loads a SEPARATE mmproj-style vision weight artifact (decoupled from the main
EXL2.5 text quant, like a GGUF mmproj) and runs it CONCURRENTLY with the main
generation model:

- Primary execution on CPU/RAM with multi-threaded torch ops (fp32 compute).
- Weight-only quantization selectable at load: fp16 (dense), INT8 (per-output-
  channel symmetric), Q6 / INT4 (per-group symmetric along the input dim, reusing
  exllamav2.weight_quant packing). Cuts RAM/VRAM ~2x / ~2.7x / ~4x vs bf16.
- Optional VRAM offload of the trailing N encoder layers (+ pooler / standardize /
  multimodal projector). When the main model runs tensor-parallel (MP), the
  offloaded layers are TP-SHARDED across the same GPUs (attention heads + MLP
  intermediate split; norms / residual on the home device), so no single card
  takes the whole tower. Mirrors backends/embedding/model.py.
- The patch embedder + 2-D learned position table always stay in RAM (cheap
  gather + one small linear), keeping the VRAM footprint minimal.

IMAGE ONLY. Video and audio towers are never loaded; the API layer rejects them.

The math is a direct port of transformers' modeling_gemma4.py vision path
(Gemma4VisionPatchEmbedder / Encoder / Pooler / Gemma4MultimodalEmbedder) and the
PIL image processor (image_processing_pil_gemma4.py). Gemma-4 vision is a
bidirectional SigLIP-style encoder: axial 2-D RoPE, q/k/v RMSNorm, attention
scaling 1.0, sandwich norms, 3x3 spatial pooling, sqrt(hidden) scaling, then
standardize + a no-scale RMSNorm + linear projection into the text hidden space.

The number of soft tokens per image is VARIABLE (70/140/280/560/1120 cap, actual
count set by the image's aspect-ratio-preserving resize into the patch budget).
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
from PIL import Image
from safetensors import safe_open

from common.logger import xlogger
from common.utils import unwrap

_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)


# ---------------------------------------------------------------------------
# Image preprocessing (port of image_processing_pil_gemma4.py; PIL, no torchvision)
# ---------------------------------------------------------------------------

def get_aspect_ratio_preserving_size(height, width, patch_size, max_patches,
                                     pooling_kernel_size):
    total_px = height * width
    target_px = max_patches * (patch_size ** 2)
    factor = math.sqrt(target_px / total_px)
    ideal_height = factor * height
    ideal_width = factor * width
    side_mult = pooling_kernel_size * patch_size

    target_height = int(math.floor(ideal_height / side_mult)) * side_mult
    target_width = int(math.floor(ideal_width / side_mult)) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError("Attempting to resize to a 0 x 0 image.")

    max_side_length = (max_patches // pooling_kernel_size ** 2) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(int(math.floor(height / width)) * side_mult, max_side_length)

    if target_height * target_width > target_px:
        raise ValueError(f"Resizing [{height}x{width}] exceeds {max_patches} patches.")
    return target_height, target_width


def preprocess_image(image: Image.Image, patch_size: int, max_soft_tokens: int,
                     pooling_kernel_size: int) -> dict:
    """PIL image -> patch pixels + (x, y) position ids + soft-token count.

    Processes the image at its NATIVE (resized) patch count with no padding: the
    reference pads every image to max_patches and masks the padding in attention,
    which is mathematically identical to running the real patches alone (padding
    queries are discarded and never attended to by real queries).
    """
    if max_soft_tokens not in _SUPPORTED_SOFT_TOKENS:
        raise ValueError(f"max_soft_tokens must be one of {_SUPPORTED_SOFT_TOKENS}, "
                         f"got {max_soft_tokens}.")
    image = image.convert("RGB")
    width, height = image.size
    max_patches = max_soft_tokens * pooling_kernel_size ** 2
    th, tw = get_aspect_ratio_preserving_size(
        height, width, patch_size, max_patches, pooling_kernel_size)
    if (th, tw) != (height, width):
        image = image.resize((tw, th), Image.BICUBIC)

    arr = np.asarray(image, dtype=np.float32) / 255.0  # (H, W, C) in [0, 1]
    arr = arr.transpose(2, 0, 1)  # (C, H, W)
    ph, pw = th // patch_size, tw // patch_size
    # (C, ph, ps, pw, ps) -> (ph, pw, ps, ps, C) -> (ph*pw, ps*ps*C)
    patches = arr.reshape(3, ph, patch_size, pw, patch_size)
    patches = patches.transpose(1, 3, 2, 4, 0).reshape(ph * pw, -1)
    gx, gy = np.meshgrid(np.arange(pw), np.arange(ph), indexing="xy")
    positions = np.stack([gx, gy], axis=-1).reshape(ph * pw, 2)

    return {
        "pixel_values": torch.from_numpy(patches.copy()),          # (P, 768) fp32
        "position_ids": torch.from_numpy(positions.astype(np.int64)),  # (P, 2)
        "num_soft_tokens": (ph * pw) // (pooling_kernel_size ** 2),
        "grid": (ph, pw),
        "preprocessed_size": (th, tw),
    }


# ---------------------------------------------------------------------------
# Weight-only quantization
# ---------------------------------------------------------------------------

class _QW:
    """A weight-only quantized (or dense) linear weight. dequant() reconstructs a
    dense tensor in the requested compute dtype at forward time (weight-only)."""

    __slots__ = ("mode", "q", "s", "group")

    def __init__(self, mode, q, s=None, group=0):
        self.mode = mode
        self.q = q
        self.s = s
        self.group = group

    def dequant(self, dtype) -> torch.Tensor:
        if self.mode == "int8":
            return self.q.to(dtype=dtype) * self.s.to(dtype=dtype).unsqueeze(1)
        if self.mode == "q6":
            from exllamav2.weight_quant import dequant_q6
            return dequant_q6(self.q, self.s, self.group).to(dtype=dtype)
        if self.mode == "int4":
            from exllamav2.weight_quant import dequant_int4
            return dequant_int4(self.q, self.s, self.group).to(dtype=dtype)
        return self.q.to(dtype=dtype)

    def to(self, device=None, dtype=None):
        q = self.q.to(device=device)
        s = self.s.to(device=device) if self.s is not None else None
        return _QW(self.mode, q, s, self.group)

    def nbytes(self) -> int:
        n = self.q.numel() * self.q.element_size()
        if self.s is not None:
            n += self.s.numel() * self.s.element_size()
        return n


def _quantize(w: torch.Tensor, mode: str) -> _QW:
    """Quantize a full fp32 (N, K) weight. Slice-then-quantize is used for TP shards
    so every shard carries a self-consistent, kernel-legal quantization.

    Honors the shared never-upcast guard (exllamav2.requant): the vision tower
    source is dense fp32 (>=16 bpw), so every target (int4/q6/int8/fp16) is a legal
    downcast. The guard is asserted here so the vision family obeys the same rule
    as the EXL2.5 target layers and the MTP/EAGLE/head weight options."""
    from exllamav2.requant import guard_allows
    if mode in ("int4", "q6", "int8", "fp16") and not guard_allows(16.0, mode):
        raise ValueError(f"vision requant: illegal upcast to {mode} (never-upcast guard)")
    w = w.float()
    N, K = w.shape
    if mode == "int8":
        s = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q = torch.round(w / s.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        return _QW("int8", q, s)
    if mode == "q6":
        from exllamav2.weight_quant import q6_group_for, quantize_q6
        g = q6_group_for(K)
        if g:
            q, s = quantize_q6(w, g)
            return _QW("q6", q, s, g)
    if mode == "int4":
        from exllamav2.weight_quant import int4_group_for, quantize_int4
        g = int4_group_for(K)
        if g:
            q, s = quantize_int4(w, g)
            return _QW("int4", q, s, g)
    # fp16 / fallback: dense (stored fp32 on CPU, cast to compute dtype at forward)
    return _QW("dense", w)


def _linear(x: torch.Tensor, w: _QW) -> torch.Tensor:
    return F.linear(x, w.dequant(x.dtype))


def _rms_norm(x, weight, eps):
    xf = x.float()
    xf = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        xf = xf * weight.float()
    return xf.to(x.dtype)


def _split_ranges(total, world):
    base, rem = divmod(total, world)
    out, start = [], 0
    for r in range(world):
        size = base + (1 if r < rem else 0)
        out.append((start, size))
        start += size
    return out


# ---------------------------------------------------------------------------
# Axial 2-D RoPE (Gemma4VisionRotaryEmbedding + apply_multidimensional_rope)
# ---------------------------------------------------------------------------

def _vision_rope(position_ids: torch.Tensor, head_dim: int, theta: float,
                 device, dtype):
    """cos/sin (P, head_dim) recomposed H-H-W-W. The first head_dim/2 channels rotate
    with the x (width) frequencies, the last head_dim/2 with y (height)."""
    spatial = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float32,
                                        device=device) / spatial))
    fx = position_ids[:, 0].float()[:, None] * inv[None, :]   # (P, spatial/2)
    fy = position_ids[:, 1].float()[:, None] * inv[None, :]
    cos = torch.cat([fx.cos(), fx.cos(), fy.cos(), fy.cos()], dim=-1)
    sin = torch.cat([fx.sin(), fx.sin(), fy.sin(), fy.sin()], dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _apply_rope(x, cos, sin):
    """x (B, H, P, D); cos/sin (P, D). Split D into two D/2 chunks, rotate each with
    rotate_half over D/2 (the reference's apply_multidimensional_rope with ndim=2)."""
    half = x.shape[-1] // 2
    quarter = half // 2

    def rot(t, c, s):
        t1, t2 = t[..., :quarter], t[..., quarter:]
        return t * c + torch.cat((-t2, t1), dim=-1) * s

    c = cos[None, None]
    s = sin[None, None]
    return torch.cat([rot(x[..., :half], c[..., :half], s[..., :half]),
                      rot(x[..., half:], c[..., half:], s[..., half:])], dim=-1)


# ---------------------------------------------------------------------------
# One encoder layer, TP-sharded across devices (home = devices[0])
# ---------------------------------------------------------------------------

class _VisionLayerShards:
    def __init__(self, weights: dict, cfg, devices: list, dtype, mode: str):
        self.devices = devices
        self.home = devices[0]
        self.world = len(devices)
        self.head_dim = cfg["head_dim"]
        self.nq = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.groups = self.nq // self.nkv
        self.inter = cfg["intermediate_size"]
        self.eps = cfg["rms_norm_eps"]
        hd = self.head_dim

        def shard(w, rows=None, cols=None):
            t = w
            if rows is not None:
                t = t[rows[0]:rows[1]]
            if cols is not None:
                t = t[:, cols[0]:cols[1]]
            return _quantize(t.contiguous(), mode).to(device=None)

        q_full = weights["self_attn.q_proj.linear.weight"]
        k_full = weights["self_attn.k_proj.linear.weight"]
        v_full = weights["self_attn.v_proj.linear.weight"]
        o_full = weights["self_attn.o_proj.linear.weight"]
        gate_full = weights["mlp.gate_proj.linear.weight"]
        up_full = weights["mlp.up_proj.linear.weight"]
        down_full = weights["mlp.down_proj.linear.weight"]

        self.q_w, self.k_w, self.v_w, self.o_w = [], [], [], []
        self.gate_w, self.up_w, self.down_w = [], [], []
        self.in_norm, self.post_attn_norm = [], []
        self.pre_ffn_norm, self.post_ffn_norm = [], []
        self.q_norm_w, self.k_norm_w = [], []
        self.q_meta = []

        q_ranges = _split_ranges(self.nq, self.world)
        mlp_ranges = _split_ranges(self.inter, self.world)
        for r, d in enumerate(devices):
            qs, qn = q_ranges[r]
            ks = qs // self.groups
            ke = (qs + qn - 1) // self.groups + 1
            ms, mn = mlp_ranges[r]

            def put(w, rows=None, cols=None):
                return shard(w, rows, cols).to(device=d)

            self.q_w.append(put(q_full, rows=(qs * hd, (qs + qn) * hd)))
            self.k_w.append(put(k_full, rows=(ks * hd, ke * hd)))
            self.v_w.append(put(v_full, rows=(ks * hd, ke * hd)))
            self.o_w.append(put(o_full, cols=(qs * hd, (qs + qn) * hd)))
            self.gate_w.append(put(gate_full, rows=(ms, ms + mn)))
            self.up_w.append(put(up_full, rows=(ms, ms + mn)))
            self.down_w.append(put(down_full, cols=(ms, ms + mn)))

            self.in_norm.append(weights["input_layernorm.weight"].to(d))
            self.post_attn_norm.append(weights["post_attention_layernorm.weight"].to(d))
            self.pre_ffn_norm.append(weights["pre_feedforward_layernorm.weight"].to(d))
            self.post_ffn_norm.append(weights["post_feedforward_layernorm.weight"].to(d))
            self.q_norm_w.append(weights["self_attn.q_norm.weight"].to(d))
            self.k_norm_w.append(weights["self_attn.k_norm.weight"].to(d))

            kv_map = torch.tensor([(qs + i) // self.groups - ks for i in range(qn)],
                                  dtype=torch.long, device=d)
            self.q_meta.append((qs, qn, ke - ks, kv_map))

    def forward(self, r, rope):
        """r: residual on home (1, P, H). rope: per-device dict {dev: (cos, sin)}."""
        home = self.home
        eps = self.eps
        hd = self.head_dim
        B, P, _ = r.shape

        o_partials = []
        for rank, d in enumerate(self.devices):
            x = r if d == home else r.to(d)
            x = _rms_norm(x, self.in_norm[rank], eps)
            qs, qn, kn, kv_map = self.q_meta[rank]
            q = _linear(x, self.q_w[rank]).view(B, P, qn, hd)
            k = _linear(x, self.k_w[rank]).view(B, P, kn, hd)
            v = _linear(x, self.v_w[rank]).view(B, P, kn, hd)
            q = _rms_norm(q, self.q_norm_w[rank], eps)
            k = _rms_norm(k, self.k_norm_w[rank], eps)
            v = _rms_norm(v, None, eps)  # v_norm: no scale
            c, s = rope[d]
            q = _apply_rope(q.transpose(1, 2), c, s)
            k = _apply_rope(k.transpose(1, 2), c, s)
            v = v.transpose(1, 2)
            if kn != qn:
                k = k.index_select(1, kv_map)
                v = v.index_select(1, kv_map)
            attn = F.scaled_dot_product_attention(q, k, v, scale=1.0)
            attn = attn.transpose(1, 2).reshape(B, P, qn * hd)
            o_partials.append(_linear(attn, self.o_w[rank]))

        o = o_partials[0]
        for p in o_partials[1:]:
            o = o + p.to(home)
        r = r + _rms_norm(o, self.post_attn_norm[0], eps)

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
        r = r + _rms_norm(mlp, self.post_ffn_norm[0], eps)
        return r


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

class Gemma4VisionContainer:
    """Concurrent CPU-first Gemma-4 vision tower (mmproj-style separate artifact)."""

    def __init__(self, model_directory: pathlib.Path):
        self.model_dir = model_directory
        self.loaded = False
        self.engine = None  # compat with container loaded checks
        self._executor: Optional[ThreadPoolExecutor] = None
        self._layers: List[_VisionLayerShards] = []
        self._cpu_layer_count = 0
        self._devices: list = []
        self._gpu_dtype = torch.bfloat16
        self.mode = "fp16"
        self.gpu_layers = 0
        self.max_soft_tokens = 280
        self.hidden_size = 1152       # vision hidden
        self.text_hidden_size = 5376  # projection target
        self.patch_size = 16
        self.pooling_kernel_size = 3

    # ---- load ----

    async def load(self, **kwargs):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync, kwargs)

    def _resolve_devices(self, gpu_layers: int) -> list:
        if gpu_layers <= 0 or not torch.cuda.is_available():
            return []
        from common import model as model_module
        c = model_module.container
        world = 1
        if c is not None and getattr(c, "use_tp", False):
            split = getattr(c, "gpu_split", None)
            world = len(split) if split else torch.cuda.device_count()
        return list(range(min(world, torch.cuda.device_count())))

    def _load_sync(self, kwargs: dict):
        device_cfg = unwrap(kwargs.get("vision_device"), "cpu")
        self.mode = str(unwrap(kwargs.get("vision_weights"), "fp16")).lower()
        if self.mode not in ("fp16", "int8", "q6", "int4"):
            xlogger.warning(f"Unknown vision_weights '{self.mode}'; using fp16.")
            self.mode = "fp16"
        threads = int(unwrap(kwargs.get("vision_cpu_threads"), 0))
        self._cpu_threads = threads if threads > 0 else min(16, os.cpu_count() or 1)
        self.max_soft_tokens = int(unwrap(kwargs.get("vision_max_soft_tokens"), 280))
        if self.max_soft_tokens not in _SUPPORTED_SOFT_TOKENS:
            raise ValueError(f"vision_max_soft_tokens must be one of {_SUPPORTED_SOFT_TOKENS}.")

        cfg_path = self.model_dir / "mmproj_config.json"
        st_path = self.model_dir / "mmproj.safetensors"
        if not cfg_path.exists() or not st_path.exists():
            raise FileNotFoundError(
                f"Vision mmproj not found in {self.model_dir} "
                f"(expected mmproj_config.json + mmproj.safetensors). "
                f"Build it with backends/vision/convert_mmproj.py.")
        import json
        meta = json.loads(cfg_path.read_text())
        vc = meta["vision_config"]
        self.cfg = vc
        self.hidden_size = vc["hidden_size"]
        self.text_hidden_size = meta["text_hidden_size"]
        self.patch_size = vc["patch_size"]
        self.pooling_kernel_size = vc["pooling_kernel_size"]
        self.boi_token_id = meta.get("boi_token_id")
        self.eoi_token_id = meta.get("eoi_token_id")
        self.image_token_id = meta.get("image_token_id")
        self.head_dim = vc.get("head_dim", self.hidden_size // vc["num_attention_heads"])
        self.rope_theta = vc["rope_parameters"]["rope_theta"]
        self.standardize = vc.get("standardize", True)
        n_layers = vc["num_hidden_layers"]

        gpu_layers = int(unwrap(kwargs.get("vision_gpu_layers"), 0))
        if device_cfg == "cuda":
            gpu_layers = n_layers
        gpu_layers = max(0, min(gpu_layers, n_layers))
        self.gpu_layers = gpu_layers
        self._devices = self._resolve_devices(gpu_layers)
        if gpu_layers > 0 and not self._devices:
            xlogger.warning("Vision VRAM offload requested but CUDA unavailable; staying on CPU.")
            gpu_layers = 0
            self.gpu_layers = 0
        self._cpu_layer_count = n_layers - gpu_layers

        raw = {}
        with safe_open(str(st_path), framework="pt") as f:
            for key in f.keys():
                raw[key] = f.get_tensor(key).float()

        cpu = torch.device("cpu")
        home = self._devices[0] if self._devices else cpu
        gdt = self._gpu_dtype

        # patch embedder + position table always in RAM
        self._input_proj = _quantize(raw["vision_tower.patch_embedder.input_proj.weight"], self.mode)
        self._pos_table = raw["vision_tower.patch_embedder.position_embedding_table"]  # (2, S, H)
        self._std_bias = raw.get("vision_tower.std_bias")
        self._std_scale = raw.get("vision_tower.std_scale")

        self._layers = []
        for i in range(n_layers):
            prefix = f"vision_tower.encoder.layers.{i}."
            lw = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
            if i < self._cpu_layer_count:
                devices, dtype = [cpu], torch.float32
            else:
                devices, dtype = self._devices, gdt
            self._layers.append(_VisionLayerShards(lw, vc, devices, dtype, self.mode))

        # pooler / standardize / projector follow the last layer's placement
        proj_w = raw["embed_vision.embedding_projection.weight"]
        if self._devices:
            self._proj = _quantize(proj_w, self.mode).to(device=home)
            self._proj_device = home
            self._std_bias = self._std_bias.to(home) if self._std_bias is not None else None
            self._std_scale = self._std_scale.to(home) if self._std_scale is not None else None
        else:
            self._proj = _quantize(proj_w, self.mode)
            self._proj_device = cpu

        del raw

        if self._devices:
            per_dev = {d: 0 for d in self._devices}
            for layer in self._layers[self._cpu_layer_count:]:
                for rank, d in enumerate(self._devices):
                    for w in (layer.q_w[rank], layer.k_w[rank], layer.v_w[rank],
                              layer.o_w[rank], layer.gate_w[rank], layer.up_w[rank],
                              layer.down_w[rank]):
                        per_dev[d] += w.nbytes()
            per_dev[home] += self._proj.nbytes()
            for d in self._devices:
                xlogger.info(
                    f"Vision offload: cuda:{d} ~{per_dev[d] / 1024**2:.0f} MiB of layer shards"
                    + (" (+ new CUDA context ~300 MiB)" if d != 0 else ""))

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemma4vision")
        self.loaded = True
        xlogger.info(
            f"Gemma-4 vision tower loaded: {n_layers} layers "
            f"({self._cpu_layer_count} CPU / {gpu_layers} GPU"
            f"{', TP x' + str(len(self._devices)) if len(self._devices) > 1 else ''}), "
            f"{self.mode.upper()}, max_soft_tokens {self.max_soft_tokens}, "
            f"cpu threads {self._cpu_threads}.")

    # ---- forward ----

    def _gpu_gate(self):
        from contextlib import nullcontext
        if not self._devices:
            return nullcontext()
        try:
            from exllamav2.capture_gate import capture_gate
        except ImportError:
            return nullcontext()
        return capture_gate()

    @torch.inference_mode()
    def _forward_sync(self, pixel_values, position_ids, grid):
        prev = torch.get_num_threads()
        if prev != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)
        try:
            with self._gpu_gate():
                return self._forward_impl(pixel_values, position_ids, grid)
        finally:
            if torch.get_num_threads() != prev:
                torch.set_num_threads(prev)

    def _forward_impl(self, pixel_values, position_ids, grid):
        cpu = torch.device("cpu")
        ph, pw = grid
        P = pixel_values.shape[0]

        # patch embedder (CPU): 2*(x-0.5) -> input_proj + learned 2-D position emb
        pv = 2.0 * (pixel_values - 0.5)
        x = _linear(pv, self._input_proj)                       # (P, H) fp32
        pos = self._pos_table[0][position_ids[:, 0]] + self._pos_table[1][position_ids[:, 1]]
        x = (x + pos).unsqueeze(0)                              # (1, P, H)

        # CPU layers
        cos_cpu, sin_cpu = _vision_rope(position_ids, self.head_dim, self.rope_theta,
                                        cpu, torch.float32)
        cpu_rope = {cpu: (cos_cpu, sin_cpu)}
        for i in range(self._cpu_layer_count):
            x = self._layers[i].forward(x, cpu_rope)

        # GPU layers (TP-sharded)
        if self._devices:
            home = self._devices[0]
            x = x.to(home, dtype=self._gpu_dtype)
            gpu_rope = {}
            for d in self._devices:
                c, s = _vision_rope(position_ids.to(d), self.head_dim, self.rope_theta,
                                    d, self._gpu_dtype)
                gpu_rope[d] = (c, s)
            for i in range(self._cpu_layer_count, len(self._layers)):
                x = self._layers[i].forward(x, gpu_rope)
            work_device = home
        else:
            work_device = cpu

        # pooler: 3x3 spatial average (grid dims are multiples of pooling_kernel_size)
        k = self.pooling_kernel_size
        h = x[0].view(ph // k, k, pw // k, k, self.hidden_size)
        h = h.mean(dim=(1, 3)).reshape(-1, self.hidden_size)    # (N, H)
        h = h.float() * (self.hidden_size ** 0.5)

        # standardize (fp32)
        if self.standardize and self._std_bias is not None:
            h = (h - self._std_bias.float()) * self._std_scale.float()

        # multimodal projector: no-scale RMSNorm + linear into text hidden space
        h = _rms_norm(h, None, self.cfg["rms_norm_eps"])
        h = _linear(h, self._proj)                              # (N, text_hidden)
        return h.float().cpu()

    async def embed_images(self, images: List[Image.Image],
                           max_soft_tokens: Optional[int] = None) -> List[dict]:
        """Encode a list of PIL images -> per-image soft-token embeddings + metadata.
        Images are processed sequentially to bound the activation working set."""
        if not self.loaded:
            raise RuntimeError("Vision model is not loaded.")
        mst = int(unwrap(max_soft_tokens, self.max_soft_tokens))
        if mst not in _SUPPORTED_SOFT_TOKENS:
            raise ValueError(f"max_soft_tokens must be one of {_SUPPORTED_SOFT_TOKENS}.")
        loop = asyncio.get_event_loop()
        out = []
        for img in images:
            prep = preprocess_image(img, self.patch_size, mst, self.pooling_kernel_size)
            emb = await loop.run_in_executor(
                self._executor, self._forward_sync,
                prep["pixel_values"], prep["position_ids"], prep["grid"])
            out.append({
                "embeddings": emb.to(torch.float16),   # (N, text_hidden)
                "num_soft_tokens": prep["num_soft_tokens"],
                "grid": prep["grid"],
                "preprocessed_size": prep["preprocessed_size"],
                "max_soft_tokens": mst,
            })
        return out

    def unload(self):
        self._layers = []
        self._input_proj = None
        self._pos_table = None
        self._proj = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self.loaded = False