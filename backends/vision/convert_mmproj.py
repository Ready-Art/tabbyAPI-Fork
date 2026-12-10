"""
Build a Gemma-4 vision mmproj artifact from a full HF checkpoint.

Extracts ONLY the vision tower + multimodal projector weights (the text model is
never touched -- the main EXL2.5 quant stays as-is) and writes a separate
mmproj-style directory:

    <output>/mmproj.safetensors   bf16 vision weights (vision_tower.* + embed_vision.*)
    <output>/mmproj_config.json   vision config + text hidden size + image token ids

The backend quantizes these weights at load time (vision_weights: fp16/int8/q6/int4),
exactly like a GGUF mmproj is loaded alongside the text model.

Usage:
    python backends/vision/convert_mmproj.py \
        --model_dir /path/to/gemma-4-31B-it \
        --output_dir /path/to/gemma-4-31B-vision-mmproj
"""

import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    model_dir = pathlib.Path(args.model_dir)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text())
    vc = cfg.get("vision_config")
    if not vc:
        raise SystemExit("config.json has no vision_config -- not a multimodal checkpoint.")
    text_cfg = cfg.get("text_config", cfg)
    text_hidden = text_cfg["hidden_size"]

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        # single-file checkpoint
        with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    prefixes = ("model.vision_tower.", "model.embed_vision.")
    wanted = {k: v for k, v in weight_map.items() if k.startswith(prefixes)}
    if not wanted:
        raise SystemExit("No vision_tower / embed_vision weights found in the checkpoint.")

    by_file = {}
    for k, fname in wanted.items():
        by_file.setdefault(fname, []).append(k)

    out = {}
    for fname, keys in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt") as f:
            for k in keys:
                t = f.get_tensor(k)
                # strip the leading "model." namespace
                nk = k[len("model."):]
                out[nk] = t.to(torch.bfloat16).contiguous()

    save_file(out, str(out_dir / "mmproj.safetensors"))

    meta = {
        "model_type": "gemma4_vision_mmproj",
        "vision_config": vc,
        "text_hidden_size": text_hidden,
        "image_token_id": cfg.get("image_token_id"),
        "boi_token_id": cfg.get("boi_token_id"),
        "eoi_token_id": cfg.get("eoi_token_id"),
        "patch_size": vc["patch_size"],
        "pooling_kernel_size": vc["pooling_kernel_size"],
        "supported_soft_tokens": [70, 140, 280, 560, 1120],
    }
    (out_dir / "mmproj_config.json").write_text(json.dumps(meta, indent=2))

    n_params = sum(t.numel() for t in out.values())
    print(f"Wrote {len(out)} tensors ({n_params/1e6:.1f}M params, bf16) to {out_dir}")
    print(f"  vision hidden {vc['hidden_size']}, {vc['num_hidden_layers']} layers, "
          f"projector -> {text_hidden}")


if __name__ == "__main__":
    main()