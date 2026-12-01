"""VRAM leak probe: streaming LoRA requests, growing conversation (prompt-cache
continuations) + periodic fresh prompts. Prints per-GPU VRAM after each turn.
Usage: python tests/lora_leak_probe.py <admin_key> [port] [turns]"""

import json
import subprocess
import sys
import urllib.request

KEY = sys.argv[1]
PORT = sys.argv[2] if len(sys.argv) > 2 else "5000"
TURNS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
MODEL = "Vesper-31B-Nocturne"


def vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"])
    return " | ".join(l.strip().replace(" ", "") for l in out.decode().splitlines())


def stream_chat(messages):
    payload = {"model": MODEL, "messages": messages, "max_tokens": 4096,
               "temperature": 0, "stream": True}
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    ntok = 0
    text = []
    with urllib.request.urlopen(r, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = d.get("choices", [{}])[0].get("delta", {})
            c = delta.get("content")
            if c:
                ntok += 1
                text.append(c)
    return ntok, "".join(text)


def main():
    print(f"baseline: {vram()}", flush=True)
    conv = [{"role": "user", "content": "Write a detailed essay about the history of cartography."}]
    for t in range(TURNS):
        if t and t % 3 == 0:
            conv = [{"role": "user", "content": f"Tell me a long story about a dragon named Ember{t}."}]
        ntok, text = stream_chat(conv)
        conv.append({"role": "assistant", "content": text})
        conv.append({"role": "user", "content": "Continue with more detail."})
        print(f"turn {t}: ~{ntok} chunks, ctx_msgs={len(conv)} :: {vram()}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
