"""Parity test for the NemoChonk-Nano Pixtral vision tower (CPU).

Independent reference: a pure-torch transcription of the vLLM mistral_large5
Pixtral vision encoder (nemochonk-ref vllm/model_executor/models/pixtral.py) --
interleaved complex 2-D RoPE, pre-norm transformer, SwiGLU -- plus the
patch-merger / vision_language_adapter, run on the REAL mmproj weights in fp32.
Compares the NemoVisionContainer (fp16 weight-only storage) against it on a
deterministic image. (HF transformers is NOT used: 5.24-dev rewrote Pixtral to
an incompatible "axial" RoPE; the native weights use the vLLM convention.)

Run on the rig (CPU only, no GPU / server):
  venv/bin/python tests/parity_nemo_vision.py [mmproj_dir]
"""
import asyncio
import json
import os
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

MD = sys.argv[1] if len(sys.argv) > 1 else "models/NemoChonk-Nano-vision-mmproj"


def rms_norm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w.float() * xf


def load_raw():
    raw = {}
    with safe_open(os.path.join(MD, "mmproj.safetensors"), framework="pt") as f:
        for k in f.keys():
            raw[k] = f.get_tensor(k).float()
    return raw


def ref_encoder(pv, grid, raw, vc):
    """vLLM Pixtral VisionTransformer.forward_packed transcription (fp32)."""
    gh, gw = grid
    D = vc["hidden_size"]
    heads = vc["num_attention_heads"]
    hd = D // heads
    eps = 1e-5
    theta = vc.get("rope_theta", 10000.0)
    ps = vc["patch_size"]
    max_side = vc["image_size"] // ps

    x = F.conv2d(pv, raw["vision_encoder.patch_conv.weight"], stride=ps)
    x = x[..., :gh, :gw].flatten(2).transpose(1, 2)
    x = rms_norm(x, raw["vision_encoder.ln_pre.weight"], eps)

    freqs = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    hh, ww = torch.arange(max_side), torch.arange(max_side)
    fh = torch.outer(hh, freqs[::2]).float()
    fw = torch.outer(ww, freqs[1::2]).float()
    f2d = torch.cat([fh[:, None, :].repeat(1, max_side, 1),
                     fw[None, :, :].repeat(max_side, 1, 1)], dim=-1)
    fcis = torch.view_as_real(torch.polar(torch.ones_like(f2d), f2d))
    mesh = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    pos = torch.stack([mesh[0].reshape(-1), mesh[1].reshape(-1)], dim=-1)
    fc = torch.view_as_complex(fcis[pos[:, 0], pos[:, 1]].contiguous())[None, :, None, :]

    def rope(t):
        tc = torch.view_as_complex(t.float().reshape(1, -1, heads, hd // 2, 2))
        return torch.view_as_real(tc * fc).flatten(3).to(t.dtype)

    scale = hd ** -0.5
    for i in range(vc["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{i}."
        res = x
        h = rms_norm(x, raw[p + "attention_norm.weight"], eps)
        q = rope(F.linear(h, raw[p + "attention.wq.weight"]).view(1, -1, heads, hd)).transpose(1, 2)
        k = rope(F.linear(h, raw[p + "attention.wk.weight"]).view(1, -1, heads, hd)).transpose(1, 2)
        v = F.linear(h, raw[p + "attention.wv.weight"]).view(1, -1, heads, hd).transpose(1, 2)
        aw = torch.matmul(q, k.transpose(2, 3)) * scale
        aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(q.dtype)
        ao = torch.matmul(aw, v).transpose(1, 2).reshape(1, -1, heads * hd)
        x = res + F.linear(ao, raw[p + "attention.wo.weight"])
        res = x
        h = rms_norm(x, raw[p + "ffn_norm.weight"], eps)
        h = F.linear(F.silu(F.linear(h, raw[p + "feed_forward.w1.weight"]))
                     * F.linear(h, raw[p + "feed_forward.w3.weight"]),
                     raw[p + "feed_forward.w2.weight"])
        x = res + h
    x = x.squeeze(0)
    return rms_norm(x, raw["pre_mm_projector_norm.weight"], eps)


def ref_merge_projector(x, grid, raw, merge, tanh):
    gh, gw = grid
    D = x.shape[-1]
    m = merge
    idx = torch.arange(gh * gw).reshape(gh // m, m, gw // m, m)
    idx = idx.permute(0, 2, 1, 3).reshape(-1, m * m)
    x = x[idx].transpose(1, 2).reshape(-1, D * m * m)
    x = F.linear(x, raw["patch_merger.merging_layer.weight"])
    x = F.linear(x, raw["vision_language_adapter.w_in.weight"])
    x = F.gelu(x, approximate="tanh" if tanh else "none")
    return F.linear(x, raw["vision_language_adapter.w_out.weight"])


async def main():
    meta = json.loads(pathlib.Path(MD, "mmproj_config.json").read_text())
    vc = meta["vision_config"]
    raw = load_raw()

    from backends.vision.nemochonk_model import NemoVisionContainer
    c = NemoVisionContainer(pathlib.Path(MD))
    await c.load(vision_weights="fp16")

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, size=(378, 512, 3), dtype=np.uint8))
    pv, grid = c._preprocess(img)

    with torch.inference_mode():
        mine_enc = c._encoder(pv, grid)
        ref_enc = ref_encoder(pv, grid, raw, vc)
    ae, be = mine_enc.flatten().float(), ref_enc.flatten().float()
    enc_cos = F.cosine_similarity(ae, be, dim=0).item()
    print(f"ENCODER cos={enc_cos:.6f} rel_l2={((ae - be).norm() / be.norm()).item():.5f} "
          f"max_abs={(ae - be).abs().max().item():.5f}")

    mine = c._forward_impl(pv, grid)
    ref = ref_merge_projector(ref_enc, grid, raw, c.merge_size, c.gelu_tanh)
    a, b = mine.flatten().float(), ref.flatten().float()
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm()).item()
    print(f"grid={grid} soft_tokens={mine.shape[0]} dim={mine.shape[1]}")
    print(f"FULL cos={cos:.6f} max_abs_diff={(a - b).abs().max().item():.5f} rel_l2={rel:.5f}")
    ok = enc_cos > 0.999 and cos > 0.999 and rel < 0.02
    print("PARITY PASS" if ok else "PARITY FAIL")
    c.unload()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
