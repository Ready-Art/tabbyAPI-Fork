"""Instrumented repro: long multi-turn INT8-KV degeneration + VRAM growth.

Replicates the user's 2026-12-01 02:15-02:34 workload shape: BASE model (no LoRA
routing), temp 0.7, TWO interleaved conversations -- A grows via prompt-cache
continuations (~1.1k -> ~8k ctx), B re-prefills a fresh ~3k doc each turn.
Streams each reply, records text + a repetition score, prints per-turn summary.
Run the server with EXL2_VRAM_WATCH=1 EXL2_VRAM_CENSUS=1 EXL2_VRAM_REFS=1 to
localize the VRAM spike in logs/server.log alongside this client's degeneration
onset.

Usage: python tests/degen_vram_repro.py [port] [pairs] [max_tokens]
"""

import http.client
import json
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
PAIRS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 1100

DOC = ("The history of cartography spans thousands of years. " * 180)  # ~3k tokens


def stream(messages, tag):
    payload = {"messages": messages, "max_tokens": MAXTOK, "temperature": 0.7,
               "top_p": 0.95, "stream": True,
               "stream_options": {"include_usage": True}}
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read().decode("utf-8", "replace")
        conn.close()
        return {"tag": tag, "status": resp.status, "error": body[:300]}
    text, usage, finish = [], None, None
    buf = b""
    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                continue
            try:
                d = json.loads(data)
            except json.JSONDecodeError:
                continue
            ch = (d.get("choices") or [{}])[0]
            c = (ch.get("delta") or {}).get("content")
            if c:
                text.append(c)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if d.get("usage"):
                usage = d["usage"]
    conn.close()
    txt = "".join(text)
    return {"tag": tag, "status": 200, "text": txt, "finish": finish,
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "secs": round(time.perf_counter() - t0, 1),
            "rep": repetition(txt)}


def repetition(t):
    """Fraction of duplicate word 5-grams (0 = no repetition, ->1 = degenerate)."""
    w = t.split()
    if len(w) < 12:
        return 0.0
    grams = [tuple(w[i:i + 5]) for i in range(len(w) - 4)]
    seen, dup = set(), 0
    for g in grams:
        if g in seen:
            dup += 1
        seen.add(g)
    return round(dup / len(grams), 3)


def main():
    conv_a = [{"role": "user", "content":
               "Write a detailed essay about the history of cartography."}]
    out = []
    for i in range(PAIRS):
        ra = stream(conv_a, f"A{i}")
        out.append(ra)
        print(f"A{i}: status={ra['status']} tok={ra.get('completion_tokens')} "
              f"ctx={ra.get('prompt_tokens')} rep={ra.get('rep')} "
              f"finish={ra.get('finish')} {ra.get('secs')}s", flush=True)
        if ra["status"] != 200:
            print("  ERROR:", ra.get("error"), flush=True)
            break
        conv_a.append({"role": "assistant", "content": ra["text"]})
        conv_a.append({"role": "user", "content": "Continue with more detail."})

        conv_b = [{"role": "user", "content":
                   DOC + f"\n\nQuestion {i}: summarize the key themes above in detail."}]
        rb = stream(conv_b, f"B{i}")
        out.append(rb)
        print(f"B{i}: status={rb['status']} tok={rb.get('completion_tokens')} "
              f"ctx={rb.get('prompt_tokens')} rep={rb.get('rep')} "
              f"finish={rb.get('finish')} {rb.get('secs')}s", flush=True)
        if rb["status"] != 200:
            print("  ERROR:", rb.get("error"), flush=True)
            break

    with open("degen_repro_out.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("saved degen_repro_out.jsonl", flush=True)


if __name__ == "__main__":
    main()
