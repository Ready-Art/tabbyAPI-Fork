"""EmbeddingGemma-2 native-backend parity + perf verification (run on the GPU rig).

Compares the native container against transformers' EmbeddingGemma2TextModel
(reference, fp32 CPU) + mean pooling + L2 normalize:
  1. CPU fp32            (expect cosine ~1.0)
  2. CPU INT8            (expect cosine > 0.99)
  3. GPU bf16, 1 device  (expect cosine > 0.999)
  4. GPU bf16, TP x4     (expect cosine > 0.999 vs reference)
  5. Partial offload 12 layers TP x4
  6. CPU thread scaling (1 vs N threads)

Usage: cd ~/exl2work/tabbyAPI-Fork && ../venv/bin/python tests/parity_embedding_gemma.py [model_dir]
"""

import asyncio
import pathlib
import sys
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
    EmbeddingGemma2TextModel,
)

from backends.embedding.model import EmbeddingGemmaContainer
from common import model as model_module

MODEL = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "models/embeddinggemma-2")

SHORT = [
    "What causes the northern lights?",
    "The northern lights are caused by charged particles from the sun.",
    "title: none | text: The weather is lovely today.",
    "task: sentence similarity | query: He drove to the stadium.",
    "Embedding models map text into a vector space.",
    "",
]
LONG = ["The quick brown fox jumps over the lazy dog. " * 60]  # ~600+ tokens -> SWA band active
TEXTS = SHORT + LONG


def cosine_stats(a: np.ndarray, b: np.ndarray):
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True)
    cos = (an * bn).sum(axis=1)
    return float(cos.mean()), float(cos.min())


async def load_container(**kw):
    c = EmbeddingGemmaContainer(MODEL)
    await c.load(**kw)
    return c


async def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    tok.padding_side = "right"
    enc = tok(TEXTS, padding=True, truncation=True, max_length=2048, return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    print(f"tokens per row: {mask.sum(1).tolist()}")

    # ---- reference: transformers text model, fp32 CPU ----
    cfg = AutoConfig.from_pretrained(str(MODEL)).text_config
    ref = EmbeddingGemma2TextModel(cfg)
    sd = {}
    with safe_open(str(MODEL / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k.startswith("language_model."):
                sd[k[len("language_model."):]] = f.get_tensor(k).float()
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "inv_freq" not in m and "embed_scale" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    ref.eval()
    with torch.inference_mode():
        out = ref(input_ids=ids, attention_mask=mask).last_hidden_state
    pooled = (out * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    ref_emb = F.normalize(pooled, dim=-1).numpy()
    del ref, sd, out
    print(f"reference ready: {ref_emb.shape}")

    results = {}

    async def check(name, container, threshold):
        res = await container.generate(TEXTS)
        emb = np.stack(res["embeddings"])
        mean, mn = cosine_stats(emb, ref_emb)
        ok = mn >= threshold
        results[name] = ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: cosine mean={mean:.6f} min={mn:.6f} "
              f"(threshold {threshold}), usage={res['usage']}")
        await container.unload()
        return emb

    # 1. CPU fp32
    model_module.container = None
    c = await load_container(embeddings_device="cpu")
    await check("cpu-fp32", c, 0.9999)

    # 2. CPU INT8
    c = await load_container(embeddings_device="cpu", embeddings_int8=True)
    await check("cpu-int8", c, 0.99)

    # 3. GPU bf16 single device
    if torch.cuda.is_available():
        c = await load_container(embeddings_gpu_layers=24)
        await check("gpu-bf16-w1", c, 0.999)

        # 4. GPU bf16 TP x4 (fake main-container TP context)
        model_module.container = types.SimpleNamespace(use_tp=True, gpu_split=[22, 22, 22, 22])
        c = await load_container(embeddings_gpu_layers=24)
        await check("gpu-bf16-tp4", c, 0.999)

        # 5. Partial offload (12 layers) TP x4
        c = await load_container(embeddings_gpu_layers=12)
        await check("gpu-bf16-tp4-half", c, 0.999)
        model_module.container = None

    # 6. CPU thread scaling (long text, fp32) via the container's own setting
    for threads in (1, 4, 8, 16):
        c = await load_container(embeddings_device="cpu", embeddings_cpu_threads=threads)
        await c.generate(LONG)  # warm
        t0 = time.perf_counter()
        for _ in range(3):
            await c.generate(LONG)
        dt = (time.perf_counter() - t0) / 3
        print(f"cpu threads={threads}: {dt*1000:.0f} ms / {int(mask.sum(1)[-1])}-tok text")
        await c.unload()

    # 7. MRL dimensions + prompt_name
    c = await load_container(embeddings_device="cpu")
    res = await c.generate(["hello world"], dimensions=256)
    e = res["embeddings"][0]
    assert e.shape == (256,) and abs(np.linalg.norm(e) - 1) < 1e-4
    res2 = await c.generate(["hello world"], prompt_name="SearchQuery")
    res3 = await c.generate(["task: search result | query: hello world"])
    assert np.allclose(res2["embeddings"][0], res3["embeddings"][0], atol=1e-5)
    print("[PASS] MRL-256 renormalized + prompt_name equivalence")
    await c.unload()

    failed = [k for k, v in results.items() if not v]
    print("ALL PASS" if not failed else f"FAILURES: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
