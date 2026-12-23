"""Build a Muse-Glimmer vision mmproj artifact from a full HF checkpoint.

Extracts ONLY the vision tower + adapter + projection weights (the text
model is never touched) and writes a separate mmproj-style directory:

    <output>/mmproj.safetensors   bf16 vision weights (vision_tower.*,
                                  vision_adapter.*, vision_projection)
    <output>/mmproj_config.json   vision config + text hidden size + ids

Loaded CPU-only by backends/vision/muse_model.py (MuseVisionContainer).

Usage:
    python backends/vision/convert_muse_mmproj.py \
        --model_dir /path/to/Muse-Glimmer-1.5-30B \
        --output_dir /path/to/Muse-Glimmer-vision-mmproj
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
    if cfg.get("model_type") != "muse_glimmer" or "vision_config" not in cfg:
        raise SystemExit(f"{model_dir} is not a muse_glimmer checkpoint (model_type={cfg.get('model_type')!r}).")
    vc = cfg["vision_config"]
    text_cfg = cfg.get("text_config", {})
    text_hidden = text_cfg["hidden_size"]

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    prefixes = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
    wanted = {k: v for k, v in weight_map.items() if k.startswith(prefixes)}
    if not wanted:
        raise SystemExit("No vision_tower / vision_adapter weights found in the checkpoint.")

    by_file = {}
    for k, fname in wanted.items():
        by_file.setdefault(fname, []).append(k)

    out = {}
    for fname, keys in by_file.items():
        with safe_open(str(model_dir / fname), framework="pt") as f:
            for k in keys:
                out[k[len("model."):]] = f.get_tensor(k).to(torch.bfloat16).contiguous()

    save_file(out, str(out_dir / "mmproj.safetensors"))

    meta = {
        "model_type": "muse_glimmer_vision_mmproj",
        "vision_config": vc,
        "text_hidden_size": text_hidden,
        "rms_norm_eps": text_cfg.get("rms_norm_eps", 1e-6),
        "image_token_id": cfg.get("image_token_id"),
        "video_token_id": cfg.get("video_token_id"),
        "patch_size": vc["patch_size"],
        "merge_size": vc.get("merge_size", 2),
        "supported_soft_tokens": [4096],
    }
    (out_dir / "mmproj_config.json").write_text(json.dumps(meta, indent=2))

    n_params = sum(t.numel() for t in out.values())
    print(f"Wrote {len(out)} tensors ({n_params / 1e6:.1f}M params, bf16) to {out_dir}")
    print(f"  vision hidden {vc['hidden_size']}, {vc['num_hidden_layers']} layers, "
          f"projector -> {text_hidden}")


if __name__ == "__main__":
    main()
