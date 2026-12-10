"""Parity: native Gemma-4 vision backend vs the transformers reference.

Runs on the rig (CPU). Compares soft-token embeddings from backends/vision/model.py
against Gemma4VisionModel + Gemma4MultimodalEmbedder fed by the HF PIL processor,
across image sizes / aspect ratios / max_soft_tokens, for fp16 (dense) and the
weight-only quant modes. Reports cosine similarity + max abs diff.

    ~/exl2work/venv/bin/python tests/parity_vision.py \
        --mmproj ~/exl2work/models/gemma-4-31B-vision-mmproj
"""
import argparse
import asyncio
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def make_image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    # add structure so positions matter
    yy, xx = np.mgrid[0:h, 0:w]
    base[..., 0] = (xx * 255 // max(1, w)).astype(np.uint8)
    base[..., 1] = (yy * 255 // max(1, h)).astype(np.uint8)
    return Image.fromarray(base)


def build_reference(mmproj_dir, vc, text_hidden):
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4VisionConfig, Gemma4TextConfig)
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4VisionModel, Gemma4MultimodalEmbedder)
    from safetensors.torch import load_file

    w = load_file(str(mmproj_dir / "mmproj.safetensors"))
    vcfg = Gemma4VisionConfig(**vc)
    vcfg.rope_parameters = dict(vcfg.rope_parameters or {})
    vcfg.rope_parameters["rope_type"] = "axial"
    vcfg._attn_implementation = "eager"
    vision = Gemma4VisionModel(vcfg)
    sd = {k[len("vision_tower."):]: v for k, v in w.items()
          if k.startswith("vision_tower.")}
    missing, unexpected = vision.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    vision = vision.float().eval()

    tcfg = Gemma4TextConfig(hidden_size=text_hidden)
    embedder = Gemma4MultimodalEmbedder(vcfg, tcfg)
    embedder.load_state_dict(
        {"embedding_projection.weight": w["embed_vision.embedding_projection.weight"]},
        strict=False)
    embedder = embedder.float().eval()
    return vision, embedder


def ref_embed(vision, embedder, pixel_values, position_ids):
    with torch.inference_mode():
        out = vision(pixel_values=pixel_values, pixel_position_ids=position_ids)
        feats = embedder(out.last_hidden_state)
    return feats.float()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--modes", default="fp16,int8,q6,int4")
    args = ap.parse_args()
    mmproj = pathlib.Path(args.mmproj)
    meta = json.loads((mmproj / "mmproj_config.json").read_text())
    vc = meta["vision_config"]
    text_hidden = meta["text_hidden_size"]

    vision, embedder = build_reference(mmproj, vc, text_hidden)

    from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil
    from backends.vision.model import Gemma4VisionContainer, preprocess_image

    cases = [(640, 480, 280), (480, 640, 280), (1024, 1024, 280),
             (300, 200, 70), (1920, 1080, 560), (800, 800, 1120),
             (256, 256, 140)]

    # Preprocess parity first (my PIL port vs HF PIL processor)
    print("== preprocessing parity ==")
    for (w, h, mst) in cases:
        img = make_image(w, h, seed=w + h)
        hf = Gemma4ImageProcessorPil(patch_size=vc["patch_size"],
                                     pooling_kernel_size=vc["pooling_kernel_size"],
                                     max_soft_tokens=mst)
        hf_out = hf(images=[img], return_tensors="pt")
        mine = preprocess_image(img, vc["patch_size"], mst, vc["pooling_kernel_size"])
        n = mine["num_soft_tokens"]
        # HF pads to max_patches; take the real prefix
        hp = hf_out["pixel_values"][0]
        real = n * vc["pooling_kernel_size"] ** 2
        diff = (hp[:real] - mine["pixel_values"]).abs().max().item()
        print(f"  {w}x{h} mst={mst}: soft={n} HF={hf_out['num_soft_tokens_per_image'][0]} "
              f"pixel_maxdiff={diff:.6f}")
        assert hf_out["num_soft_tokens_per_image"][0] == n

    for mode in args.modes.split(","):
        print(f"== vision parity mode={mode} ==")
        c = Gemma4VisionContainer(mmproj)
        await c.load(vision_weights=mode, vision_gpu_layers=0, vision_cpu_threads=8)
        worst_cos, worst_diff = 1.0, 0.0
        for (w, h, mst) in cases:
            img = make_image(w, h, seed=w + h)
            hf = Gemma4ImageProcessorPil(patch_size=vc["patch_size"],
                                         pooling_kernel_size=vc["pooling_kernel_size"],
                                         max_soft_tokens=mst)
            hf_out = hf(images=[img], return_tensors="pt")
            ref = ref_embed(vision, embedder,
                            hf_out["pixel_values"].float(),
                            hf_out["image_position_ids"])
            mine = (await c.embed_images([img], max_soft_tokens=mst))[0]["embeddings"].float()
            assert mine.shape == ref.shape, (mine.shape, ref.shape)
            cos = torch.nn.functional.cosine_similarity(
                mine.flatten(), ref.flatten(), dim=0).item()
            md = (mine - ref).abs().max().item()
            worst_cos = min(worst_cos, cos)
            worst_diff = max(worst_diff, md)
            print(f"  {w}x{h} mst={mst} soft={mine.shape[0]}: cos={cos:.6f} maxdiff={md:.5f}")
        print(f"  WORST mode={mode}: cos={worst_cos:.6f} maxdiff={worst_diff:.5f}")
        c.unload()


if __name__ == "__main__":
    asyncio.run(main())