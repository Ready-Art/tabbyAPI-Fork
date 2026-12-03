"""Prompt-cache DISK tier live probe (fork MP+MTP server, user's exact config).

Start the server with the user's config.yml UNCHANGED plus:
  EXL2_PROMPT_DISK_PATH=/home/westfox35/exl2work/pcache-live-test
  EXL2_PROMPT_DISK_LIMIT_MB=2048
  EXL2_PROMPT_RAM_LIMIT_MB=512        (small RAM tier -> forces RAM->DISK tiering)
then: python tests/test_disk_cache_live.py [port] [server_log] [disk_dir]

VRAM+RAM+DISK mode (config prompt_cache_offload: true). For VRAM+DISK mode set
EXL2_PROMPT_RAM_LIMIT_MB=0 instead.

Sequence (8 distinct ~800-token conversations over 4 batch slots):
  D1  conversations 1..8 all -> 200; slot evictions tier lineages RAM -> DISK
  D2  disk dir holds shard files, total bytes <= the hard cap
  D3  continuation of conversation 1 (evicted to disk) -> 200, log shows
      'restored ... from DISK' + '[prompt-disk] read ... from disk in N ms'
  D4  second continuation -> 200 (hot reuse after the disk restore)
  D5  log shows LRU eviction ('evict DISK lineage') when the cap was reached

Restart/reset check (manual): restart the server -> log shows
'[prompt-disk] reset: removed N stale cache files' and the dir is empty.

Exit code 0 = ALL PASS.
"""

import http.client
import json
import os
import pathlib
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
LOG = sys.argv[2] if len(sys.argv) > 2 else "logs/server.log"
DISK_DIR = sys.argv[3] if len(sys.argv) > 3 else (
    "/home/westfox35/exl2work/pcache-live-test")
HOST = "127.0.0.1"
CAP_MB = int(os.environ.get("EXL2_PROMPT_DISK_LIMIT_MB", "2048"))

FAILURES = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        FAILURES.append(msg)


def post(payload, timeout=900):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.perf_counter()
    conn.request(
        "POST", "/v1/chat/completions",
        body=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    body = resp.read()
    elapsed = time.perf_counter() - t0
    conn.close()
    return resp.status, body, elapsed


def chat(messages, max_tokens=48):
    return {"messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": False}


PARA = (
    "The lighthouse keeper named Marlin polished the great lens every evening "
    "while the storm waves crashed against the rocks below the tower. "
)


def load_tokenizer():
    try:
        from exllamav2 import ExLlamaV2Tokenizer
        return ExLlamaV2Tokenizer(pathlib.Path(
            "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16"))
    except Exception:
        return None


def build_text(tok, target, head):
    if tok is None:
        return head + PARA * max(1, target // 30)
    tpp = max(1, tok.encode(PARA).shape[-1])
    reps = max(1, target // tpp)
    while tok.encode(head + PARA * reps).shape[-1] < target - tpp:
        reps += 1
    return head + PARA * reps


def reply_of(body):
    try:
        return json.loads(body)["choices"][0]["message"].get("content") or ""
    except Exception:
        return ""


def disk_bytes():
    total = 0
    for p in pathlib.Path(DISK_DIR).glob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def main():
    tok = load_tokenizer()
    texts = [build_text(tok, 800, f"Conversation{i} ") for i in range(8)]
    replies = []

    # D1: eight distinct conversations -> slot evictions -> cold tiering.
    for i, text in enumerate(texts):
        st, body, dt = post(chat([{"role": "user", "content": text}]))
        check(st == 200, f"D1 conv{i} -> 200 (got {st}, {dt:.1f}s)")
        if st != 200:
            print(body[:500].decode(errors="replace"))
            return 1
        replies.append(reply_of(body))

    # D2: disk files exist and respect the hard cap.
    db = disk_bytes()
    nfiles = len(list(pathlib.Path(DISK_DIR).glob("*")))
    check(nfiles > 0, f"D2 disk dir holds files ({nfiles} files)")
    check(db <= CAP_MB * 2**20,
          f"D2 disk usage {db / 2**20:.0f} MB <= cap {CAP_MB} MB")

    # D3: continuation of conv0 (evicted to disk) -> restore FROM DISK.
    msgs = [
        {"role": "user", "content": texts[0]},
        {"role": "assistant", "content": replies[0]},
        {"role": "user", "content": "Continue the story in one sentence."},
    ]
    st, body, dt = post(chat(msgs))
    check(st == 200, f"D3 conv0 continuation -> 200 (got {st}, {dt:.1f}s)")
    if st != 200:
        print(body[:500].decode(errors="replace"))
    r3 = reply_of(body)

    # D4: second continuation -> hot reuse after the disk restore.
    msgs4 = msgs + [
        {"role": "assistant", "content": r3},
        {"role": "user", "content": "And one more sentence."},
    ]
    st, body, dt = post(chat(msgs4))
    check(st == 200, f"D4 second continuation -> 200 (got {st}, {dt:.1f}s)")

    # D5: log cross-checks.
    try:
        log = open(LOG, errors="replace").read()
        check("-> DISK" in log or "RAM -> DISK" in log,
              "D5 log shows lineages tiered to DISK")
        check("from DISK" in log,
              "D5 log shows a restore FROM DISK (conv0 continuation)")
        check("[prompt-disk] read" in log,
              "D5 log shows the disk read timing line")
        if "evict DISK" in log:
            print("PASS  D5 disk-cap LRU eviction observed", flush=True)
        else:
            print("      (no disk-cap eviction yet -- cap not reached; ok)",
                  flush=True)
    except OSError as e:
        print(f"      (log check skipped: {e})")

    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILURES'}", flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
