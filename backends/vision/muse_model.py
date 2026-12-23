"""Muse-Glimmer (muse_glimmer) vision tower — CPU-only mmproj backend.

Loads a SEPARATE mmproj-style artifact (built by
backends/vision/convert_muse_mmproj.py from a Muse-Glimmer HF checkpoint)
and runs it entirely on CPU in fp32 compute, like the Gemma-4 tower but for
the muse_glimmer ViT: patch embedding + learned 2-D position table
(bilinear-resampled), 50 encoder layers with window/full attention and
axial 2-D RoPE, ln_post, 2x2 pixel-shuffle merge, then the vision adapter
(fc1 -> gelu -> fc2) + projection into the text hidden space (6656).

Ported from transformers' modeling_muse_glimmer.py (Apache-2.0) and
vision_utils.py helpers, minus GPU/FA paths: attention is eager, segments
are split by cu_seqlens / cu_window_seqlens exactly as the reference
eager path does. CPU-only by design: the tower is small next to the text
model and runs on a dedicated worker thread so generation never blocks.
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


# ---------------------------------------------------------------- helpers
# (ported from transformers/vision_utils.py, Apache-2.0)

def _vision_cu_seqlens(grid_thw):
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


def _vision_position_ids(grid_thw, spatial_merge_size=1):
    out = []
    for (t, h, w) in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        block_shape = (h // spatial_merge_size, spatial_merge_size,
                       w // spatial_merge_size, spatial_merge_size)
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        out.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(out, dim=0)


def _vision_window_index(grid_thw, spatial_merge_size, window_size, patch_size):
    window_index, cu_window_seqlens = [], [0]
    window_index_id = 0
    vit_merger_window_size = window_size // spatial_merge_size // patch_size
    spatial_merge_unit = spatial_merge_size ** 2
    for grid_t, grid_h, grid_w in grid_thw.tolist():
        grid_t, grid_h, grid_w = int(grid_t), int(grid_h), int(grid_w)
        llm_grid_h, llm_grid_w = grid_h // spatial_merge_size, grid_w // spatial_merge_size
        index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        index_padded = index_padded.reshape(
            grid_t, num_windows_h, vit_merger_window_size, num_windows_w, vit_merger_window_size)
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            grid_t, num_windows_h * num_windows_w, vit_merger_window_size, vit_merger_window_size)
        seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != -100]
        window_index.append(index_new + window_index_id)
        cu_tmp = seqlens.cumsum(0) * spatial_merge_unit + cu_window_seqlens[-1]
        cu_window_seqlens.extend(cu_tmp.tolist())
        window_index_id += grid_t * llm_grid_h * llm_grid_w
    cu_window_seqlens = torch.tensor(cu_window_seqlens, dtype=torch.int32)
    return torch.cat(window_index, dim=0), torch.unique_consecutive(cu_window_seqlens)


def _interp_axis_taps(index, size, side, padding="zeros"):
    """Bilinear taps (align_corners=False) into a `side`-length table."""
    src = (index.to(torch.float32) + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    raw_taps = floor.long()[:, None] + torch.arange(0, 2)
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - torch.arange(0, 2)).abs()
    weights = (1 - distance).clamp(min=0)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def _interp_indices_weights(grid_thw, num_grid_per_side, spatial_merge_size=1):
    """Bilinear-resample indices/weights for the position table (merge=1 path)."""
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(counts.sum()) - starts) % (heights * widths)
    blocks_w = widths // spatial_merge_size
    in_col = within % spatial_merge_size
    in_row = (within // spatial_merge_size) % spatial_merge_size
    block_col = (within // (spatial_merge_size * spatial_merge_size)) % blocks_w
    block_row = within // (spatial_merge_size * spatial_merge_size * blocks_w)
    row = block_row * spatial_merge_size + in_row
    col = block_col * spatial_merge_size + in_col
    h_taps, h_weights = _interp_axis_taps(row, heights, num_grid_per_side)
    w_taps, w_weights = _interp_axis_taps(col, widths, num_grid_per_side)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


def _rotate_half(x):
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def _axial_rope_cos_sin(position_ids, head_dim, theta):
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
    freqs = position_ids[..., None].float() * inv_freq
    cos, sin = freqs.cos(), freqs.sin()
    freq_hw = torch.cat([cos[:, 0], cos[:, 1]], dim=-1)
    sin_hw = torch.cat([sin[:, 0], sin[:, 1]], dim=-1)
    return torch.cat([freq_hw, freq_hw], dim=-1), torch.cat([sin_hw, sin_hw], dim=-1)


def _apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    return (q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype), \
           (k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype)


def _smart_resize(height, width, patch_size, max_tokens):
    """Aspect-preserving target size in pixels (patch_size already includes merge)."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = set()
    for ph in (math.floor(ideal_h), math.ceil(ideal_h)):
        for pw in (math.floor(ideal_w), math.ceil(ideal_w)):
            if ph >= 1 and pw >= 1 and ph * pw <= max_tokens:
                candidates.add((ph, pw))
    if not candidates:
        candidates = {(max(1, round(ideal_h)), max(1, round(ideal_w)))}
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


# ---------------------------------------------------------------------------
# Weight-only quantization (CPU/RAM only)
#
# Linear weights are stored quantized and dequantized to fp32 at forward
# time, exactly like the Gemma-4 tower: int8 = per-output-channel symmetric;
# q6/int4 = per-group symmetric along the input dim, packed with
# exllamav2.weight_quant. Norms, biases and the position table stay dense
# fp32 (small). No GPU is ever touched: vision_device / vision_gpu_layers
# are ignored for this tower (it is CPU-only by design).

class _QW:
    """A weight-only quantized (or dense) linear weight. dequant() reconstructs
    a dense tensor in the requested compute dtype at forward time."""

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

    def nbytes(self) -> int:
        n = self.q.numel() * self.q.element_size()
        if self.s is not None:
            n += self.s.numel() * self.s.element_size()
        return n


def _quantize(w: torch.Tensor, mode: str):
    """Quantize a full fp32 (N, K) linear weight for CPU-only storage."""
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
    # fp16 / fallback: dense fp16 (halves RAM vs fp32; cast at forward)
    return _QW("dense", w.half())


def _is_linear_weight(key: str, tensor: torch.Tensor) -> bool:
    """2-D weights feeding a linear, except the learned position table."""
    return tensor.dim() == 2 and not key.endswith("position_embedding_table.weight")


# ---------------------------------------------------------------- container

class MuseVisionContainer:
    """CPU-only Muse-Glimmer vision tower (mmproj-style separate artifact)."""

    def __init__(self, model_directory: pathlib.Path):
        self.model_dir = model_directory
        self.loaded = False
        self.engine = None  # compat with container loaded checks
        self._executor: Optional[ThreadPoolExecutor] = None
        self._cpu_threads = min(16, os.cpu_count() or 1)
        self.mode = "fp16"
        self.max_soft_tokens = 4096
        self.hidden_size = 1536
        self.text_hidden_size = 6656
        self.patch_size = 14
        self.merge_size = 2
        self.boi_token_id = None
        self.eoi_token_id = None
        self.image_token_id = None
        self._w = {}

    async def load(self, **kwargs):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync, kwargs)

    def _load_sync(self, kwargs: dict):
        # CPU/RAM only, always: the Muse tower never uses a GPU, so GPU
        # offload knobs are ignored (with a warning) instead of honored.
        if str(unwrap(kwargs.get("vision_device"), "cpu")).lower() == "cuda" or int(unwrap(kwargs.get("vision_gpu_layers"), 0)) > 0:
            xlogger.warning("Muse vision tower is CPU-only: ignoring vision_device/vision_gpu_layers (weights stay in RAM).")
        self.mode = str(unwrap(kwargs.get("vision_weights"), "fp16")).lower()
        if self.mode not in ("fp16", "int8", "q6", "int4"):
            xlogger.warning(f"Unknown vision_weights '{self.mode}'; using fp16.")
            self.mode = "fp16"
        self._cpu_threads = int(unwrap(kwargs.get("vision_cpu_threads"), 0)) or min(16, os.cpu_count() or 1)
        cfg_path = self.model_dir / "mmproj_config.json"
        st_path = self.model_dir / "mmproj.safetensors"
        if not cfg_path.exists() or not st_path.exists():
            raise FileNotFoundError(
                f"Muse vision mmproj not found in {self.model_dir} "
                "(expected mmproj_config.json + mmproj.safetensors). "
                "Build it with backends/vision/convert_muse_mmproj.py.")
        import json
        meta = json.loads(cfg_path.read_text())
        if meta.get("model_type") != "muse_glimmer_vision_mmproj":
            raise ValueError(f"{cfg_path} is not a muse_glimmer mmproj artifact "
                             f"(model_type={meta.get('model_type')!r}).")
        vc = meta["vision_config"]
        self.cfg = vc
        self.hidden_size = vc["hidden_size"]
        self.text_hidden_size = meta.get("text_hidden_size", 6656)
        self.patch_size = vc["patch_size"]
        self.merge_size = vc.get("merge_size", 2)
        self.image_token_id = meta.get("image_token_id")
        self.max_soft_tokens = int(unwrap(kwargs.get("vision_max_soft_tokens"), 4096))
        raw = {}
        with safe_open(str(st_path), framework="pt") as f:
            for key in f.keys():
                raw[key] = f.get_tensor(key).float()
        # perception_emb_norm is not in the mmproj; the reference applies a
        # weightless RMSNorm after vision_projection, handled in forward.
        # Linear weights are stored quantized (vision_weights); norms, biases
        # and the position table stay dense fp32. All tensors stay on CPU.
        self._w = {}
        stored_bytes = 0
        for key, tensor in raw.items():
            if _is_linear_weight(key, tensor):
                qw = _quantize(tensor, self.mode)
                stored_bytes += qw.nbytes()
                self._w[key] = qw
            else:
                stored_bytes += tensor.numel() * tensor.element_size()
                self._w[key] = tensor
        del raw
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="muse-vision")
        self.loaded = True
        xlogger.info(
            f"Muse-Glimmer vision tower loaded (CPU-only, RAM {stored_bytes / 1024**3:.2f} GiB): "
            f"{vc['num_hidden_layers']} layers, hidden {self.hidden_size} -> text {self.text_hidden_size}, "
            f"weights {self.mode.upper()}, cpu threads {self._cpu_threads}.")

    # ---- forward ----

    def _preprocess(self, image: Image.Image):
        """PIL -> (pixel_values (P, temporal*3*patch^2), grid_thw (1,3))."""
        image = image.convert("RGB")
        th, tw = _smart_resize(image.height, image.width,
                               self.patch_size * self.merge_size, self.max_soft_tokens)
        if (th, tw) != (image.height, image.width):
            image = image.resize((tw, th), Image.LANCZOS)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        grid_h, grid_w = th // self.patch_size, tw // self.patch_size
        t = torch.from_numpy(arr.transpose(2, 0, 1).copy())  # (C, H, W)
        patches = t.reshape(3, grid_h, self.patch_size, grid_w, self.patch_size)
        patches = patches.permute(1, 3, 0, 2, 4)  # (gh, gw, C, ph, pw)
        # temporal expansion: repeat each patch temporal_patch_size times,
        # flatten order (temporal, channel, ph, pw) to match patch_embedding.
        patches = patches.unsqueeze(2).expand(-1, -1, 2, -1, -1, -1).reshape(
            grid_h * grid_w, 2 * 3 * self.patch_size * self.patch_size)
        return patches.contiguous(), torch.tensor([[1, grid_h, grid_w]])

    def _forward_sync(self, pixel_values, grid_thw):
        prev = torch.get_num_threads()
        if prev != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)
        try:
            with torch.inference_mode():
                return self._forward_impl(pixel_values, grid_thw)
        finally:
            if torch.get_num_threads() != prev:
                torch.set_num_threads(prev)

    def _linear(self, x, w, b=None):
        if isinstance(w, _QW):
            w = w.dequant(x.dtype)
        y = F.linear(x, w)
        return y + b if b is not None else y

    def _forward_impl(self, pixel_values, grid_thw):
        w = self._w
        vc = self.cfg
        hidden, heads = vc["hidden_size"], vc["num_attention_heads"]
        head_dim = hidden // heads

        # patch embedder + resampled learned position table
        x = self._linear(pixel_values, w["vision_tower.patch_embedder.patch_embedding.weight"])
        idx, weights = _interp_indices_weights(
            grid_thw[:, [0, 2, 1]], vc["pos_emb_height"], spatial_merge_size=1)
        pos = (w["vision_tower.patch_embedder.position_embedding_table.weight"][idx]
               * weights[:, :, None]).sum(1)
        x = x + pos
        x = F.layer_norm(x, (hidden,), w["vision_tower.ln_pre.weight"],
                         w["vision_tower.ln_pre.bias"], vc.get("layer_norm_eps", 1e-5))

        cu_seqlens = _vision_cu_seqlens(grid_thw)
        window_index, cu_window = _vision_window_index(
            grid_thw, 1, vc["pos_emb_height"] * vc["patch_size"], vc["patch_size"])
        x = x[window_index]
        position_ids = _vision_position_ids(grid_thw, 1).flip(-1) + 1
        position_ids = position_ids[window_index]
        cos, sin = _axial_rope_cos_sin(position_ids, head_dim, vc["rope_parameters"]["rope_theta"])

        for i, layer_type in enumerate(vc["layer_types"]):
            cu = cu_window if layer_type == "window_attention" else cu_seqlens
            pre = F.layer_norm(x, (hidden,), w[f"vision_tower.layers.{i}.norm1.weight"],
                               w[f"vision_tower.layers.{i}.norm1.bias"], vc.get("layer_norm_eps", 1e-5))
            q = self._linear(pre, w[f"vision_tower.layers.{i}.attn.q_proj.weight"],
                             w[f"vision_tower.layers.{i}.attn.q_proj.bias"])
            k = self._linear(pre, w[f"vision_tower.layers.{i}.attn.k_proj.weight"],
                             w[f"vision_tower.layers.{i}.attn.k_proj.bias"])
            v = self._linear(pre, w[f"vision_tower.layers.{i}.attn.v_proj.weight"],
                             w[f"vision_tower.layers.{i}.attn.v_proj.bias"])
            q = q.reshape(-1, heads, head_dim).unsqueeze(0)
            k = k.reshape(-1, heads, head_dim).unsqueeze(0)
            v = v.reshape(-1, heads, head_dim).unsqueeze(0)
            q, k = _apply_rope(q, k, cos, sin)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            bounds = cu.tolist()
            outs = []
            for s in range(len(bounds) - 1):
                seg = slice(bounds[s], bounds[s + 1])
                outs.append(F.scaled_dot_product_attention(
                    q[:, :, seg], k[:, :, seg], v[:, :, seg], is_causal=False))
            # SDPA outputs are (1, heads, seq, head_dim): transpose to
            # (1, seq, heads, head_dim) BEFORE flattening, or the reshape
            # scrambles head/sequence ordering (reference eager path permutes).
            attn = torch.cat(outs, dim=2).transpose(1, 2).reshape(x.shape[0], -1)
            x = x + self._linear(attn, w[f"vision_tower.layers.{i}.attn.proj.weight"],
                                 w[f"vision_tower.layers.{i}.attn.proj.bias"])
            pre2 = F.layer_norm(x, (hidden,), w[f"vision_tower.layers.{i}.norm2.weight"],
                                w[f"vision_tower.layers.{i}.norm2.bias"], vc.get("layer_norm_eps", 1e-5))
            x = x + self._linear(F.gelu(self._linear(pre2, w[f"vision_tower.layers.{i}.mlp.fc1.weight"],
                                                     w[f"vision_tower.layers.{i}.mlp.fc1.bias"])),
                                 w[f"vision_tower.layers.{i}.mlp.fc2.weight"],
                                 w[f"vision_tower.layers.{i}.mlp.fc2.bias"])
        x = x[torch.argsort(window_index)]
        x = F.layer_norm(x, (hidden,), w["vision_tower.ln_post.weight"],
                         w["vision_tower.ln_post.bias"], vc.get("layer_norm_eps", 1e-5))

        # 2x2 pixel-shuffle merge, then adapter + projection.
        factor = self.merge_size
        perm = []
        for (t, h, wd) in grid_thw.tolist():
            p = torch.arange(h * wd).reshape(h // factor, factor, wd // factor, factor)
            perm.append(p.permute(0, 2, 1, 3).reshape(-1))
        x = x[torch.cat(perm)]
        x = x.view(-1, factor * factor, hidden).permute(0, 2, 1).reshape(-1, hidden * factor * factor)
        x = F.gelu(self._linear(x, w["vision_adapter.fc1.weight"]))
        x = F.gelu(self._linear(x, w["vision_adapter.fc2.weight"]))
        x = self._linear(x, w["vision_projection.weight"])
        # weightless RMSNorm (perception_emb_norm)
        eps = vc.get("rms_norm_eps", 1e-6)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return x.float()

    async def embed_images(self, images: List[Image.Image],
                           max_soft_tokens: Optional[int] = None) -> List[dict]:
        if not self.loaded:
            raise RuntimeError("Vision model is not loaded.")
        loop = asyncio.get_event_loop()
        out = []
        for img in images:
            pixel_values, grid_thw = self._preprocess(img)
            emb = await loop.run_in_executor(self._executor, self._forward_sync,
                                             pixel_values, grid_thw)
            out.append({
                "embeddings": emb.to(torch.float16),
                "num_soft_tokens": int(emb.shape[0]),
                "grid": (int(grid_thw[0, 1]), int(grid_thw[0, 2])),
                "preprocessed_size": (int(grid_thw[0, 1] * self.patch_size),
                                      int(grid_thw[0, 2] * self.patch_size)),
                "max_soft_tokens": self.max_soft_tokens,
            })
        return out

    def unload(self):
        self._w = {}
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self.loaded = False
