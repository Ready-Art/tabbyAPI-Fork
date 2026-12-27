"""NemoChonk-Nano (Pixtral) vision tower — CPU-only mmproj backend.

Loads the SEPARATE mmproj artifact built by convert_nemochonk_vision.py from
the native Mistral checkpoint (vision_encoder.* + patch_merger.* +
pre_mm_projector_norm.* + vision_language_adapter.*) and runs it entirely on
CPU, like the Muse-Glimmer tower. Pixtral encoder: patch Conv2d -> ln_pre
RMSNorm -> 30 pre-norm transformer layers (2-D meshgrid RoPE, full block
attention, SwiGLU FFN) -> pre_mm_projector_norm RMSNorm -> spatial-merge
patch_merger (2x2, channel-major) -> vision_language_adapter (w_in -> gelu
tanh -> w_out) into the text hidden space (3072).

Math transcribed from transformers modeling_pixtral.py (Apache-2.0) and the
vLLM mistral_large5 Pixtral patch merger / projector. CPU-only by design: the
tower is small next to the text model and runs on a dedicated worker thread
so generation never blocks. vision_weights fp16/int8/q6/int4 selects the
weight-only storage precision (compute is fp32 for parity, norms/softmax fp32).
"""

import asyncio
import json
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
from backends.vision.muse_model import _QW, _quantize


# CLIP normalization (PixtralImageProcessor defaults).
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _rms_norm(x, w, eps):
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w.float() * xf).to(dt)


def _fit_image_size(height, width, longest_edge, patch_size, merge_size):
    """Pixtral get_image_size_fit: rescale to fit longest_edge, then floor to
    patch_size * merge_size multiples so the patch grid is divisible by the
    spatial merge (the patch_merger reshape requires it). Pixels out."""
    ratio = max(height / longest_edge, width / longest_edge)
    if ratio > 1:
        height = math.floor(height / ratio)
        width = math.floor(width / ratio)
    unit = patch_size * merge_size
    th = max(unit, (height // unit) * unit)
    tw = max(unit, (width // unit) * unit)
    return th, tw


def _merge_indices(image_sizes, spatial_merge_size):
    """vLLM _make_merge_indices: gather each m x m patch block contiguously.
    image_sizes: list of (h, w) in PATCH units. Returns (N/m^2, m^2) long."""
    m = spatial_merge_size
    indices = []
    offset = 0
    for h, w in image_sizes:
        grid = torch.arange(offset, offset + h * w).reshape(h // m, m, w // m, m)
        indices.append(grid.permute(0, 2, 1, 3).reshape(-1, m * m))
        offset += h * w
    return torch.cat(indices, dim=0)


class NemoVisionContainer:
    """CPU-only NemoChonk-Nano Pixtral vision tower (mmproj-style artifact)."""

    def __init__(self, model_directory: pathlib.Path):
        self.model_dir = model_directory
        self.loaded = False
        self.engine = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._cpu_threads = min(16, os.cpu_count() or 1)
        self.mode = "fp16"
        self.max_soft_tokens = 4096
        self.hidden_size = 2048
        self.text_hidden_size = 3072
        self.patch_size = 14
        self.merge_size = 2
        self.image_token_id = None
        self._w = {}
        self._inv_freq = None

    async def load(self, **kwargs):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync, kwargs)

    def _load_sync(self, kwargs: dict):
        if str(unwrap(kwargs.get("vision_device"), "cpu")).lower() == "cuda" or \
                int(unwrap(kwargs.get("vision_gpu_layers"), 0)) > 0:
            xlogger.warning("NemoChonk vision tower is CPU-only: ignoring "
                            "vision_device/vision_gpu_layers (weights stay in RAM).")
        self.mode = str(unwrap(kwargs.get("vision_weights"), "fp16")).lower()
        if self.mode not in ("fp16", "int8", "q6", "int4"):
            xlogger.warning(f"Unknown vision_weights '{self.mode}'; using fp16.")
            self.mode = "fp16"
        self._cpu_threads = int(unwrap(kwargs.get("vision_cpu_threads"), 0)) or \
            min(16, os.cpu_count() or 1)
        cfg_path = self.model_dir / "mmproj_config.json"
        st_path = self.model_dir / "mmproj.safetensors"
        if not cfg_path.exists() or not st_path.exists():
            raise FileNotFoundError(
                f"NemoChonk vision mmproj not found in {self.model_dir} "
                "(expected mmproj_config.json + mmproj.safetensors). "
                "Build it with convert_nemochonk_vision.py.")
        meta = json.loads(cfg_path.read_text())
        if meta.get("model_type") != "nemochonk_vision_mmproj":
            raise ValueError(f"{cfg_path} is not a nemochonk_vision mmproj artifact "
                             f"(model_type={meta.get('model_type')!r}).")
        vc = meta["vision_config"]
        self.cfg = vc
        self.hidden_size = vc["hidden_size"]
        self.text_hidden_size = meta.get("text_hidden_size", 3072)
        self.patch_size = vc["patch_size"]
        self.merge_size = vc.get("spatial_merge_size", 2)
        self.image_size = vc.get("image_size", 1540)
        self.max_image_size = vc.get("max_image_size", self.image_size)
        self.heads = vc["num_attention_heads"]
        self.head_dim = self.hidden_size // self.heads
        self.num_layers = vc["num_hidden_layers"]
        self.eps = vc.get("layer_norm_eps", 1e-5)
        self.rope_theta = vc.get("rope_theta", 10000.0)
        self.image_token_id = meta.get("image_token_id")
        self.add_pre_norm = meta.get("add_pre_mm_projector_layer_norm", True)
        self.gelu_tanh = meta.get("projector_gelu_tanh_approximate", True)
        self.max_soft_tokens = int(unwrap(kwargs.get("vision_max_soft_tokens"), 4096))

        raw = {}
        with safe_open(str(st_path), framework="pt") as f:
            for key in f.keys():
                raw[key] = f.get_tensor(key).float()
        # 2-D weights -> weight-only quant (vision_weights); the 4-D patch_conv
        # and 1-D norms stay dense. All tensors stay on CPU.
        self._w = {}
        stored_bytes = 0
        for key, tensor in raw.items():
            if tensor.dim() == 2:
                qw = _quantize(tensor, self.mode)
                stored_bytes += qw.nbytes()
                self._w[key] = qw
            else:
                stored_bytes += tensor.numel() * tensor.element_size()
                self._w[key] = tensor
        del raw
        self._build_rope()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nemo-vision")
        self.loaded = True
        xlogger.info(
            f"NemoChonk vision tower loaded (CPU-only, RAM {stored_bytes / 1024**3:.2f} GiB): "
            f"{self.num_layers} layers, hidden {self.hidden_size} -> text {self.text_hidden_size}, "
            f"patch {self.patch_size}, merge {self.merge_size}, weights {self.mode.upper()}, "
            f"cpu threads {self._cpu_threads}.")

    def _build_rope(self):
        # vLLM / mistral_common Pixtral: INTERLEAVED (complex) 2-D RoPE, indexed
        # by (row, col) patch coordinates. The native Mistral weights use THIS
        # convention -- NOT HF transformers' rotate_half (split-half) mapping,
        # which pairs frequency k with dims (k, k+dim/2) instead of (2k, 2k+1).
        dim = self.head_dim
        max_side = self.image_size // self.patch_size
        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        h = torch.arange(max_side)
        w = torch.arange(max_side)
        freqs_h = torch.outer(h, freqs[::2]).float()
        freqs_w = torch.outer(w, freqs[1::2]).float()
        freqs_2d = torch.cat([
            freqs_h[:, None, :].repeat(1, max_side, 1),
            freqs_w[None, :, :].repeat(max_side, 1, 1),
        ], dim=-1)
        freqs_cis = torch.polar(torch.ones_like(freqs_2d), freqs_2d)
        self._freqs_cis = torch.view_as_real(freqs_cis)  # (side, side, dim//2, 2)
        self._max_width = max_side

    # ---- forward ----

    def _preprocess(self, image: Image.Image):
        """PIL -> (pixel_values (1,3,H,W), grid (h,w) in patch units)."""
        image = image.convert("RGB")
        th, tw = _fit_image_size(image.height, image.width,
                                 self.max_image_size, self.patch_size, self.merge_size)
        if (th, tw) != (image.height, image.width):
            image = image.resize((tw, th), Image.LANCZOS)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - _CLIP_MEAN) / _CLIP_STD
        t = torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)
        return t.contiguous(), (th // self.patch_size, tw // self.patch_size)

    def _linear(self, x, w, b=None):
        if isinstance(w, _QW):
            w = w.dequant(x.dtype)
        y = F.linear(x, w)
        return y + b if b is not None else y

    def _forward_sync(self, pixel_values, grid):
        prev = torch.get_num_threads()
        if prev != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)
        try:
            with torch.inference_mode():
                return self._forward_impl(pixel_values, grid)
        finally:
            if torch.get_num_threads() != prev:
                torch.set_num_threads(prev)

    def _encoder(self, pixel_values, grid):
        """Patch conv + ln_pre + transformer + pre_mm_projector_norm -> (N, D)."""
        w = self._w
        gh, gw = grid
        # patch conv -> (1, D, gh, gw) -> (1, N, D)
        x = F.conv2d(pixel_values, w["vision_encoder.patch_conv.weight"],
                     stride=self.patch_size)
        x = x[..., :gh, :gw].flatten(2).transpose(1, 2)
        x = _rms_norm(x, w["vision_encoder.ln_pre.weight"], self.eps)

        # 2-D meshgrid (row, col) positions -> interleaved complex RoPE (vLLM).
        mesh = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
        positions = torch.stack([mesh[0].reshape(-1), mesh[1].reshape(-1)], dim=-1)
        freqs_cis = self._freqs_cis[positions[:, 0], positions[:, 1]].contiguous()
        fc = torch.view_as_complex(freqs_cis)[None, :, None, :]  # (1, N, 1, hd//2)

        heads, hd = self.heads, self.head_dim
        scale = hd ** -0.5

        def rope(t):
            tc = torch.view_as_complex(t.float().reshape(1, -1, heads, hd // 2, 2))
            return torch.view_as_real(tc * fc).flatten(3).to(t.dtype)

        for i in range(self.num_layers):
            p = f"vision_encoder.transformer.layers.{i}."
            residual = x
            h = _rms_norm(x, w[p + "attention_norm.weight"], self.eps)
            q = rope(self._linear(h, w[p + "attention.wq.weight"]).view(1, -1, heads, hd)).transpose(1, 2)
            k = rope(self._linear(h, w[p + "attention.wk.weight"]).view(1, -1, heads, hd)).transpose(1, 2)
            v = self._linear(h, w[p + "attention.wv.weight"]).view(1, -1, heads, hd).transpose(1, 2)
            aw = torch.matmul(q, k.transpose(2, 3)) * scale
            aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype)
            ao = torch.matmul(aw, v).transpose(1, 2).reshape(1, -1, heads * hd)
            x = residual + self._linear(ao, w[p + "attention.wo.weight"])
            residual = x
            h = _rms_norm(x, w[p + "ffn_norm.weight"], self.eps)
            h = self._linear(F.silu(self._linear(h, w[p + "feed_forward.w1.weight"]))
                             * self._linear(h, w[p + "feed_forward.w3.weight"]),
                             w[p + "feed_forward.w2.weight"])
            x = residual + h

        x = x.squeeze(0)  # (N, D)
        if self.add_pre_norm:
            x = _rms_norm(x, w["pre_mm_projector_norm.weight"], self.eps)
        return x

    def _forward_impl(self, pixel_values, grid):
        w = self._w
        gh, gw = grid
        x = self._encoder(pixel_values, grid)
        # spatial merge (m x m blocks, channel-major) -> merging_layer
        idx = _merge_indices([(gh, gw)], self.merge_size)
        m2 = self.merge_size * self.merge_size
        x = x[idx].transpose(1, 2).reshape(-1, self.hidden_size * m2)
        x = self._linear(x, w["patch_merger.merging_layer.weight"])
        # vision_language_adapter: w_in -> gelu(tanh) -> w_out
        x = self._linear(x, w["vision_language_adapter.w_in.weight"])
        x = F.gelu(x, approximate="tanh" if self.gelu_tanh else "none")
        x = self._linear(x, w["vision_language_adapter.w_out.weight"])
        return x.float()

    async def embed_images(self, images: List[Image.Image],
                           max_soft_tokens: Optional[int] = None) -> List[dict]:
        if not self.loaded:
            raise RuntimeError("Vision model is not loaded.")
        loop = asyncio.get_event_loop()
        out = []
        for img in images:
            pixel_values, grid = self._preprocess(img)
            emb = await loop.run_in_executor(self._executor, self._forward_sync,
                                             pixel_values, grid)
            out.append({
                "embeddings": emb.to(torch.float16),
                "num_soft_tokens": int(emb.shape[0]),
                "grid": (grid[0] // self.merge_size, grid[1] // self.merge_size),
                "preprocessed_size": (grid[0] * self.patch_size, grid[1] * self.patch_size),
                "max_soft_tokens": self.max_soft_tokens,
            })
        return out

    def unload(self):
        self._w = {}
        self._inv_freq = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self.loaded = False
