"""Native reranker parity vs transformers DebertaV2ForSequenceClassification.

Compares raw relevance logits + rank order for: CPU fp32, CPU INT8, GPU bf16
(all layers), TP-sharded GPU bf16 (fake main-container TP context, world 4),
partial offload (6 CPU + 6 GPU TP4), and INT8 TP4. Includes a >128-token pair
to exercise the log-bucketed relative positions and 512-token truncation.

Usage: cd tabbyAPI-Fork && python tests/parity_rerank.py [--cpu-only]
"""

import asyncio
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, DebertaV2ForSequenceClassification

from backends.rerank.model import RerankContainer
from common import model as model_module

MODEL = pathlib.Path("/home/westfox35/exl2work/models/mxbai-rerank-xsmall-v1")

QUERY = "What is the capital of France?"
LONG_DOC = (
    "France is a country located primarily in Western Europe. "
    "It includes overseas regions and territories in the Americas and the Atlantic, "
    "Pacific and Indian Oceans. Its metropolitan area extends from the Rhine to the "
    "Atlantic Ocean and from the Mediterranean Sea to the English Channel and the "
    "North Sea. It borders Belgium, Luxembourg, Germany, Switzerland, Italy, Monaco, "
    "Spain and Andorra. The country has a population of about sixty-eight million "
    "people and spans more than six hundred thousand square kilometres. "
    "Its geography includes coastal plains, mountain ranges such as the Alps and the "
    "Pyrenees, and major river systems including the Seine, the Loire, the Garonne "
    "and the Rhone. The climate is temperate in the north and Mediterranean in the "
    "south. Agriculture, manufacturing, services and tourism all play major roles "
    "in the economy. The nation has a long history dating back to antiquity, through "
    "the medieval period, the early modern era and the revolutions of the eighteenth "
    "century. Its capital is Paris. "
) * 3
DOCS = [
    "Paris is the capital and most populous city of France.",
    "France is a country in Western Europe whose capital is Paris.",
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris.",
    "Bananas are an elongated edible fruit produced by large herbaceous flowering plants.",
    "Berlin is the capital and largest city of Germany by both area and population.",
    "The capital of Japan is Tokyo, a sprawling metropolis on the island of Honshu.",
    LONG_DOC,
    "Photosynthesis converts light energy into chemical energy in plants.",
]


def reference_scores():
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    ref = DebertaV2ForSequenceClassification.from_pretrained(
        str(MODEL), torch_dtype=torch.float32, local_files_only=True
    ).eval()
    enc = tok([QUERY] * len(DOCS), DOCS, padding=True, truncation=True,
              max_length=512, return_tensors="pt")
    with torch.inference_mode():
        logits = ref(**enc).logits[:, 0].float().numpy()
    del ref
    return logits


async def load_container(**kw):
    c = RerankContainer(MODEL)
    await c.load(**kw)
    return c


def rank_order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


async def main():
    cpu_only = "--cpu-only" in sys.argv
    ref = reference_scores()
    ref_order = rank_order(ref)
    print("reference logits:", [round(float(s), 4) for s in ref])
    print("reference order :", ref_order)
    failures = []

    async def check(name, container, threshold, require_exact_order=True):
        res = await container.generate(QUERY, DOCS)
        scores = res["scores"]
        assert len(scores) == len(DOCS), f"{name}: wrong score count"
        diffs = [abs(float(a) - float(b)) for a, b in zip(scores, ref)]
        max_diff = max(diffs)
        order = rank_order(scores)
        order_ok = order == ref_order
        ok = max_diff <= threshold and (order_ok or not require_exact_order)
        print(f"[{name}] max_diff={max_diff:.5f} order_ok={order_ok} "
              f"usage={res['usage']} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            print("   scores:", [round(float(s), 4) for s in scores])
            failures.append(name)
        await container.unload()

    model_module.container = None
    c = await load_container(rerank_device="cpu")
    await check("cpu-fp32", c, 5e-3)

    c = await load_container(rerank_device="cpu", rerank_int8=True)
    await check("cpu-int8", c, 0.35)

    if not cpu_only and torch.cuda.is_available():
        c = await load_container(rerank_device="cuda")
        await check("gpu-bf16-w1", c, 0.35)

        # TP x4 (fake main-container TP context)
        model_module.container = types.SimpleNamespace(use_tp=True, gpu_split=[22, 22, 22, 22])
        c = await load_container(rerank_device="cuda")
        await check("gpu-bf16-tp4", c, 0.35)

        # partial offload: 6 CPU + 6 GPU, TP4
        c = await load_container(rerank_gpu_layers=6)
        await check("gpu-bf16-tp4-half", c, 0.35)

        # INT8 TP4
        c = await load_container(rerank_device="cuda", rerank_int8=True)
        await check("gpu-int8-tp4", c, 0.5)
        model_module.container = None
    else:
        print("(GPU cases skipped)")

    print("ALL PASS" if not failures else f"FAILURES: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
