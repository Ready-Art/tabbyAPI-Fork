"""max_reprocess_tokens live probe (fork MP+MTP server, user's exact config).

Semantics: ANY full from-scratch prefill over the cap is hard-blocked (brand-new
prompts included); conversations may GROW past the cap through continuations,
and edits ride the partial paths. Start the server with the cap enabled
(EXL2_MAX_REPROCESS_TOKENS=25000 or model.max_reprocess_tokens in config.yml),
then: python tests/test_reprocess_gate_live.py [port] [server_log] [model_dir]

  P1  first-time ~27k prompt (OVER cap)   -> 400 full_reprocess_disabled, fast
  P2  first-time ~23.5k prompt (UNDER)    -> 200 (initial prefill allowed)
  P3  continuation pushing total OVER cap -> 200 (natural growth, partial only)
  P4  early-edited variant of P3 (>cap)   -> 400 (no full re-processing)
  P5  identical retry of P4               -> 400 again (lineage preserved)
  P6  proper continuation of P3           -> 200 partial
  P7  edited assistant tail after P3      -> 200 (boundary restore / partial)
  P8  unrelated SHORT prompt              -> 200 (under-cap full prefill fine)
  P9  streaming first-time OVER cap       -> SSE error code + [DONE]

Prompt sizes are calibrated with the model tokenizer (exact token counts).
Exit code 0 = ALL PASS.
"""

import http.client
import json
import pathlib
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
LOG = sys.argv[2] if len(sys.argv) > 2 else None
MODEL_DIR = sys.argv[3] if len(sys.argv) > 3 else (
    "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16")
HOST = "127.0.0.1"
CAP = 25000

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
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    body = resp.read()
    elapsed = time.perf_counter() - t0
    conn.close()
    return resp.status, body, elapsed


def chat(messages, max_tokens=64, stream=False):
    p = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if stream:
        p["stream_options"] = {"include_usage": True}
    return p


def err_code(body):
    try:
        return json.loads(body)["error"].get("code")
    except Exception:
        return None


PARA = (
    "The lighthouse keeper named Marlin polished the great lens every evening "
    "while the storm waves crashed against the rocks below the tower. "
)


def load_tokenizer():
    try:
        from exllamav2 import ExLlamaV2Tokenizer
        return ExLlamaV2Tokenizer(pathlib.Path(MODEL_DIR))
    except Exception as e:
        print(f"      (tokenizer unavailable: {e}; using char estimate)", flush=True)
        return None


def build_text(tok, target, head="Alpha "):
    """Repeat PARA until the tokenized length is ~target (exact when tok given)."""
    if tok is None:
        return head + PARA * max(1, target // 30)
    tpp = max(1, tok.encode(PARA).shape[-1])
    reps = max(1, target // tpp)
    while True:
        text = head + PARA * reps
        if tok.encode(text).shape[-1] >= target - tpp:
            return text
        reps += 1


def reply_of(body):
    try:
        return json.loads(body)["choices"][0]["message"].get("content") or ""
    except Exception:
        return ""


def main():
    tok = load_tokenizer()
    BASE = build_text(tok, 23500)          # under cap after template overhead
    OVER = build_text(tok, 27000)          # over cap
    GROW = build_text(tok, 3500, head="Beta ")

    # P1: brand-new prompt OVER the cap -> hard block, no prefill.
    st, body, dt = post(chat([{"role": "user", "content": OVER}]))
    check(st == 400, f"P1 first-time OVER cap -> 400 (got {st}, {dt:.1f}s)")
    check(err_code(body) == "full_reprocess_disabled",
          f"P1 code full_reprocess_disabled (got {err_code(body)!r})")
    check(dt < 15, f"P1 rejected fast, no prefill ({dt:.1f}s)")
    if st == 400:
        msg = json.loads(body)["error"]["message"]
        check(str(CAP) in msg, "P1 message carries the cap")
        print(f"      P1 message: {msg[:200]}", flush=True)
    else:
        print(body[:500].decode(errors="replace"), flush=True)

    # P2: brand-new prompt UNDER the cap -> normal full prefill.
    st, body, dt = post(chat([{"role": "user", "content": BASE}]))
    check(st == 200, f"P2 first-time UNDER cap -> 200 (got {st}, {dt:.1f}s)")
    if st != 200:
        print(body[:1000].decode(errors="replace"))
        return 1
    j = json.loads(body)
    n_base = j.get("usage", {}).get("prompt_tokens", 0)
    reply2 = reply_of(body)
    check(n_base <= CAP, f"P2 prompt_tokens {n_base} <= cap {CAP}")

    # P3: continuation grows the conversation PAST the cap -> partial only, 200.
    msgs3 = [
        {"role": "user", "content": BASE},
        {"role": "assistant", "content": reply2},
        {"role": "user", "content": GROW},
    ]
    st, body, dt = post(chat(msgs3))
    check(st == 200, f"P3 growth past cap -> 200 (got {st}, {dt:.1f}s)")
    if st != 200:
        print(body[:1000].decode(errors="replace"))
        return 1
    n_grown = json.loads(body).get("usage", {}).get("prompt_tokens", 0)
    reply3 = reply_of(body)
    check(n_grown > CAP, f"P3 prompt_tokens {n_grown} > cap {CAP} (grown naturally)")

    # P4: early edit of the grown conversation -> full reprocess -> 400.
    msgs4 = [dict(m) for m in msgs3]
    msgs4[0] = {"role": "user", "content": "Bravo " + PARA * (BASE.count(PARA))}
    st, body, dt = post(chat(msgs4))
    check(st == 400 and err_code(body) == "full_reprocess_disabled",
          f"P4 early edit (>cap) -> 400 (got {st}, {err_code(body)!r}, {dt:.1f}s)")
    check(dt < 15, f"P4 rejected fast, no re-prefill ({dt:.1f}s)")

    # P5: identical retry -> still 400 (lineage preserved, no first-time bypass).
    st, body, dt = post(chat(msgs4))
    check(st == 400 and err_code(body) == "full_reprocess_disabled",
          f"P5 retry still 400 (got {st}, {err_code(body)!r})")

    # P6: proper continuation of the grown conversation -> partial, 200.
    msgs6 = msgs3 + [
        {"role": "assistant", "content": reply3},
        {"role": "user", "content": "Continue the story in one sentence."},
    ]
    st, body, dt = post(chat(msgs6))
    check(st == 200, f"P6 continuation -> 200 (got {st}, {dt:.1f}s)")
    if st != 200:
        print(body[:1000].decode(errors="replace"))

    # P7: edited assistant tail (divergence AFTER the prompt boundary) -> 200.
    msgs7 = msgs3 + [
        {"role": "assistant", "content": reply3 + " EDITED-TAIL."},
        {"role": "user", "content": "Continue the story in one sentence."},
    ]
    st, body, dt = post(chat(msgs7))
    check(st == 200, f"P7 edited-tail -> 200 (got {st}, {dt:.1f}s)")
    if st != 200:
        print(body[:1000].decode(errors="replace"))

    # P8: unrelated short prompt -> under-cap full prefill still allowed.
    st, body, dt = post(chat([{"role": "user", "content": "Say hello in one word."}]))
    check(st == 200, f"P8 short unrelated -> 200 (got {st}, {dt:.1f}s)")

    # P9: streaming first-time OVER cap -> SSE error chunk + [DONE].
    st, body, dt = post(chat([{"role": "user", "content": OVER}], stream=True))
    text = body.decode(errors="replace")
    events = [b[6:] for b in text.split("\n\n") if b.startswith("data: ")]
    check(st == 200 and events and events[-1] == "[DONE]",
          f"P9 stream ends with [DONE] (status {st}, {len(events)} events)")
    codes = []
    for e in events[:-1]:
        try:
            d = json.loads(e)
            if "error" in d:
                codes.append(d["error"].get("code"))
        except Exception:
            pass
    check("full_reprocess_disabled" in codes,
          f"P9 SSE error code full_reprocess_disabled (got {codes})")

    # Server-log cross-check.
    if LOG:
        try:
            log = open(LOG, errors="replace").read()
            check(log.count("BLOCKED") >= 4,
                  f"log has >=4 BLOCKED lines (got {log.count('BLOCKED')})")
            check("prompt cache" in log and ("hit" in log or "restore" in log
                                             or "clone" in log),
                  "log shows partial reuse for P3/P6/P7")
        except OSError as e:
            print(f"      (log check skipped: {e})")

    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILURES'}", flush=True)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
