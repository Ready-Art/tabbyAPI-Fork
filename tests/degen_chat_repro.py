"""Replay the user's SillyTavern chat (er2/chat.jsonl) against a running fork server.

Builds the OAI request from the jsonl export (mes fields; is_system -> system role),
streams the reply with the user's sampling (temp 0.8, top_p 0.92, enable_thinking),
and reports a repetition score so a degenerate run is obvious.

Usage: python tests/degen_chat_repro.py <chat.jsonl> [port] [max_tokens] [model]
"""

import http.client
import json
import os
import sys
import time

PATH = sys.argv[1] if len(sys.argv) > 1 else "chat.jsonl"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
MODEL = sys.argv[4] if len(sys.argv) > 4 else None
API_KEY = os.environ.get("TABBY_API_KEY", "")


def build_messages(path):
    msgs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "mes" not in d:
                continue  # chat_metadata header
            role = "system" if d.get("is_system") else (
                "user" if d.get("is_user") else "assistant")
            msgs.append({"role": role, "content": d["mes"]})
    return msgs


def repetition(t):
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
    msgs = build_messages(PATH)
    print(f"messages={len(msgs)} "
          f"chars={sum(len(m['content']) for m in msgs)}", flush=True)
    payload = {
        "messages": msgs,
        "max_tokens": MAXTOK,
        "temperature": 0.8,
        "top_p": 0.92,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if MODEL:
        payload["model"] = MODEL
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1200)
    t0 = time.perf_counter()
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
    conn.request("POST", "/v1/chat/completions",
                 body=json.dumps(payload).encode(), headers=headers)
    resp = conn.getresponse()
    if resp.status != 200:
        print("HTTP", resp.status, resp.read()[:500].decode("utf-8", "replace"))
        return
    text, usage, finish, buf = [], None, None, b""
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
    print(f"finish={finish} tokens={(usage or {}).get('completion_tokens')} "
          f"secs={time.perf_counter() - t0:.1f} rep={repetition(txt)}", flush=True)
    with open("degen_chat_out.txt", "w") as f:
        f.write(txt)
    print("--- tail 1200 chars ---", flush=True)
    print(txt[-1200:], flush=True)


if __name__ == "__main__":
    main()
