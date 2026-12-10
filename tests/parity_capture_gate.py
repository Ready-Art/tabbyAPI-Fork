"""Verify the capture-gate fix: graph capture racing embedding GPU forwards.

Phase A: gate ON (fixed code)  -> expect CLEAN
Phase B: gate OFF (pre-fix)    -> expect CUDA error (capture invalidation / unsafe op)

Run: venv/bin/python /tmp/capture_gate_test.py
"""
import asyncio
import pathlib
import sys
import threading
import time
from contextlib import nullcontext

sys.path.insert(0, "/home/westfox35/exl2work/tabbyAPI-Fork")

import torch
from exllamav2.capture_gate import capture_gate
from backends.embedding.model import EmbeddingGemmaContainer
from common import model as mm

mm.container = None
MODEL = pathlib.Path("/home/westfox35/exl2work/models/embeddinggemma-2")
LONG = ["The quick brown fox jumps over the lazy dog. " * 40]


def capture_loop(stop, errors, gate, n):
    a = torch.randn(256, 256, device="cuda:0")
    b = torch.randn(256, 256, device="cuda:0")
    for i in range(n):
        if stop.is_set():
            break
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    a @ b
            torch.cuda.current_stream().wait_stream(s)
            with gate():
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    a @ b
            g.replay()
            torch.cuda.synchronize()
            del g
        except Exception as e:
            errors.append(f"capture {i}: {type(e).__name__}: {str(e)[:140]}")
            stop.set()
            return
        time.sleep(0.005)


async def gen_loop(c, n, errors):
    try:
        for _ in range(n):
            await c.generate(LONG)
    except Exception as e:
        errors.append(f"generate: {type(e).__name__}: {str(e)[:140]}")


async def main():
    c = EmbeddingGemmaContainer(MODEL)
    await c.load(embeddings_gpu_layers=24)  # W=1 bf16 on cuda:0

    # Phase A: gate ON (both sides, as in the fixed fork)
    stop = threading.Event()
    errors = []
    t = threading.Thread(target=capture_loop, args=(stop, errors, capture_gate, 40))
    t.start()
    await gen_loop(c, 25, errors)
    stop.set()
    t.join()
    print("PHASE A (gate ON):", "CLEAN" if not errors else errors[:3], flush=True)

    # Phase B: gate OFF (pre-fix behavior)
    c._gpu_gate = lambda: nullcontext()
    stop2 = threading.Event()
    errors2 = []
    t2 = threading.Thread(target=capture_loop, args=(stop2, errors2, nullcontext, 60))
    t2.start()
    await gen_loop(c, 40, errors2)
    stop2.set()
    t2.join()
    if errors2:
        print("PHASE B (gate OFF): ERROR TRIGGERED (expected):", errors2[0], flush=True)
    else:
        print("PHASE B (gate OFF): no error triggered (timing-dependent)", flush=True)

    ok = not errors
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


asyncio.run(main())
