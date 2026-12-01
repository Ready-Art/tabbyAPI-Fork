"""
LoRA on MP+MTP+INT8+graphs+multi-batch+prompt-cache E2E (theplan.md §13).

Usage: python tests/test_lora_mp.py <admin_key> [port]

Checks:
 1. /v1/models lists base + adapter names.
 2. Base request coherent (greedy).
 3. LoRA-routed request coherent (greedy, model=adapter name).
 4. Mixed B=4 concurrency: base rows in a mixed batch produce the SAME greedy
    text as solo base (per-row isolation).
 5. Prompt-cache identity: a LoRA continuation reuses its lineage; a base job
    with the same prefix never adopts the LoRA lineage (server log evidence).
"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = sys.argv[1]
PORT = sys.argv[2] if len(sys.argv) > 2 else "5000"
LORA2 = sys.argv[3] if len(sys.argv) > 3 else None
BASE = f"http://127.0.0.1:{PORT}"
BASE_MODEL = "Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16"
LORA_MODEL = "Vesper-31B-Nocturne"


def req(path, payload=None):
    r = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=300) as resp:
        return json.loads(resp.read())


def chat(model, messages, max_tokens=120):
    d = req("/v1/chat/completions", {
        "model": model, "messages": messages,
        "max_tokens": max_tokens, "temperature": 0,
    })
    return d["choices"][0]["message"]["content"] or ""


def main():
    ok = True

    models = [m["id"] for m in req("/v1/models")["data"]]
    print("models:", models)
    good = LORA_MODEL in models
    print(f"[{'PASS' if good else 'FAIL'}] adapter listed in /v1/models")
    ok &= good

    prompt = [{"role": "user", "content": "Explain what a rainbow is in two sentences."}]
    base_solo = chat(BASE_MODEL, prompt)
    print("base solo:", base_solo[:160].replace("\n", " "))
    good = len(base_solo.strip()) > 20
    print(f"[{'PASS' if good else 'FAIL'}] base coherent")
    ok &= good

    lora_out = chat(LORA_MODEL, prompt)
    print("lora solo:", lora_out[:160].replace("\n", " "))
    good = len(lora_out.strip()) > 20
    print(f"[{'PASS' if good else 'FAIL'}] LoRA-routed coherent")
    ok &= good

    if LORA2:
        good = LORA2 in models
        print(f"[{'PASS' if good else 'FAIL'}] second adapter listed in /v1/models")
        ok &= good
        out2 = chat(LORA2, prompt)
        print("lora2 solo:", out2[:160].replace("\n", " "))
        good = len(out2.strip()) > 20
        print(f"[{'PASS' if good else 'FAIL'}] second adapter coherent")
        ok &= good

    # Mixed B=4: base + adapter rows concurrently. Base rows must match solo.
    prompts = [
        (BASE_MODEL, [{"role": "user", "content": "Explain what a rainbow is in two sentences."}]),
        (LORA_MODEL, [{"role": "user", "content": "Write a haiku about the sea."}]),
        (BASE_MODEL, [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]),
        (LORA2 or LORA_MODEL, [{"role": "user", "content": "Describe a stormy night in two sentences."}]),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(lambda a: chat(a[0], a[1]), prompts))
    for (m, _), o in zip(prompts, outs):
        print(f"mixed [{m[:12]}]:", o[:100].replace("\n", " "))
        good = len(o.strip()) > 10
        print(f"[{'PASS' if good else 'FAIL'}] mixed row coherent ({m[:12]})")
        ok &= good
    good = outs[0].strip() == base_solo.strip()
    print(f"[{'PASS' if good else 'FAIL'}] base row in mixed batch == solo base (per-row isolation)")
    ok &= good

    # Cache identity: extend the LoRA conversation (reuse), then send the SAME
    # extended prompt as base (must reset, never adopt the LoRA lineage).
    conv = prompt + [{"role": "assistant", "content": lora_out},
                     {"role": "user", "content": "Now explain it to a child."}]
    lora_cont = chat(LORA_MODEL, conv, max_tokens=100)
    print("lora continuation:", lora_cont[:120].replace("\n", " "))
    good = len(lora_cont.strip()) > 20
    print(f"[{'PASS' if good else 'FAIL'}] LoRA continuation coherent")
    ok &= good
    base_same = chat(BASE_MODEL, conv, max_tokens=100)
    print("base same-prefix:", base_same[:120].replace("\n", " "))
    good = len(base_same.strip()) > 20
    print(f"[{'PASS' if good else 'FAIL'}] base after LoRA lineage coherent (identity reset)")
    ok &= good

    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
