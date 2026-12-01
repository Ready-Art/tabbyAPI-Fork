"""max_tokens + SSE well-formedness + 429 admission probe (live fork server).

Usage: python tests/test_max_tokens_sse.py <b4|b1> [port] [server_log]

Run against a fork MP+MTP server started with the user's config (b4 =
max_batch_size 4, b1 = max_batch_size 1). Validates:
  * every SSE stream is 'data: {json}' lines, each chunk valid JSON, ending
    with 'data: [DONE]' (raw byte-level framing check, no client library);
  * max_tokens honoured exactly on the MP+MTP scalar AND batch paths:
    min_tokens=max_tokens suppresses early stops, so finish_reason must be
    'length' and usage.completion_tokens must equal the cap;
  * batch full -> immediate HTTP 429 with a Retry-After header; a retry once
    a slot frees succeeds; a continuation sent right after [DONE] is admitted
    (no spurious 429 from the finish race);
  * an oversized max_tokens is capped to the cache depth (server log line).

Exit code 0 = ALL PASS.
"""

import http.client
import json
import sys
import threading
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "b4"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
LOG = sys.argv[3] if len(sys.argv) > 3 else None
HOST = "127.0.0.1"

FAILURES = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        FAILURES.append(msg)


def post(payload, timeout=900, read_body=True):
    """Raw POST; returns (status, headers, body, elapsed, conn)."""
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.perf_counter()
    conn.request(
        "POST", "/v1/chat/completions",
        body=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    body = resp.read() if read_body else b""
    elapsed = time.perf_counter() - t0
    headers = {k.lower(): v for k, v in resp.getheaders()}
    return resp.status, headers, body, elapsed, conn


def parse_sse(body):
    """Strict SSE framing: only 'data:' lines, blank-line event separators.
    Returns the list of data payloads (multi-line data joined with \\n)."""
    text = body.decode("utf-8")
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        parts = []
        for line in block.split("\n"):
            if line.startswith("data: "):
                parts.append(line[6:])
            elif line.startswith("data:"):
                parts.append(line[5:])
            elif line.startswith(":"):
                raise AssertionError(f"SSE comment line: {line[:80]!r}")
            else:
                raise AssertionError(f"non-data SSE line: {line[:80]!r}")
        events.append("\n".join(parts))
    return events


def chat_payload(cap, min_tokens=None, tag="", model=None, stream=True):
    p = {
        "messages": [{"role": "user", "content":
                      "Write a very long, extremely detailed story about a lighthouse "
                      "keeper named Marlin. Begin immediately, keep writing, never "
                      f"conclude. Variation tag: {tag}"}],
        "max_tokens": cap,
        "temperature": 0,
        "stream": stream,
        "stream_options": {"include_usage": True},
    }
    if min_tokens is not None:
        p["min_tokens"] = min_tokens
    if model:
        p["model"] = model
    return p


def stream_result(cap, min_tokens=None, tag="", model=None, timeout=900):
    """One streaming request -> validated summary dict."""
    status, headers, body, elapsed, conn = post(
        chat_payload(cap, min_tokens, tag, model), timeout=timeout)
    conn.close()
    r = {"status": status, "elapsed": elapsed, "cap": cap, "tag": tag}
    if status != 200:
        r["error_body"] = body[:400].decode("utf-8", "replace")
        r["retry_after"] = headers.get("retry-after")
        return r
    events = parse_sse(body)  # raises on framing violations
    r["sse_ok"] = True
    r["done_terminated"] = bool(events) and events[-1] == "[DONE]"
    chunks = []
    for e in events[:-1]:
        chunks.append(json.loads(e))  # raises if any chunk is not valid JSON
    r["all_chunks_json"] = True
    r["n_chunks"] = len(chunks)
    finish, usage = None, None
    text = []
    for c in chunks:
        ch = c.get("choices") or [{}]
        fr = ch[0].get("finish_reason")
        if fr:
            finish = fr
        if "usage" in c and c["usage"]:
            usage = c["usage"]
            if ch[0].get("finish_reason"):
                finish = ch[0]["finish_reason"]
        d = ch[0].get("delta") or {}
        if d.get("content"):
            text.append(d["content"])
    r["finish_reason"] = finish
    r["completion_tokens"] = usage.get("completion_tokens") if usage else None
    r["text_len"] = len("".join(text))
    return r


def check_exact(r, cap, label):
    ok = (r.get("status") == 200 and r.get("sse_ok") and r.get("done_terminated")
          and r.get("all_chunks_json"))
    check(ok, f"{label}: SSE well-formed (status={r.get('status')}, "
              f"chunks={r.get('n_chunks')}, [DONE]={r.get('done_terminated')})")
    if not ok:
        print("      detail:", {k: v for k, v in r.items() if k != "text_len"}, flush=True)
        return
    check(r.get("finish_reason") == "length",
          f"{label}: finish_reason=length (got {r.get('finish_reason')})")
    check(r.get("completion_tokens") == cap,
          f"{label}: completion_tokens == {cap} (got {r.get('completion_tokens')})")


def probe_429(label, cap=50):
    t0 = time.perf_counter()
    status, headers, body, elapsed, conn = post(chat_payload(cap, cap, "probe429"))
    conn.close()
    ra = headers.get("retry-after")
    check(status == 429, f"{label}: batch full -> HTTP 429 (got {status}, {elapsed:.2f}s)")
    check(elapsed < 2.0, f"{label}: 429 immediate (<2s, got {elapsed:.2f}s)")
    ok_ra = ra is not None and ra.isdigit() and 1 <= int(ra) <= 300
    check(ok_ra, f"{label}: Retry-After header present and sane (got {ra!r})")
    if status != 429:
        print("      body:", body[:200].decode("utf-8", "replace"), flush=True)
    return status


def depth_cap_check(label):
    """Oversized max_tokens must be capped to cache depth (log line), and the
    abort on client disconnect must leave the server healthy."""
    payload = chat_payload(100000, tag="depthcap")
    conn = http.client.HTTPConnection(HOST, PORT, timeout=120)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    resp.read(256)  # first bytes, then disconnect mid-stream
    conn.close()
    time.sleep(2.0)
    if LOG:
        try:
            with open(LOG, "r", errors="replace") as f:
                tail = f.read()[-200000:]
            check("capping max_new_tokens 100000" in tail,
                  f"{label}: oversized max_tokens capped to cache depth (log line)")
        except OSError as e:
            print(f"SKIP  {label}: cannot read server log: {e}", flush=True)
    r = stream_result(8, 8, tag="health-after-abort")
    check_exact(r, 8, f"{label}: server healthy after mid-stream disconnect")


def main():
    print(f"=== mode={MODE} port={PORT} ===", flush=True)

    # Warmup (graphs/autotune on first real job)
    r = stream_result(16, 16, tag="warmup")
    check_exact(r, 16, "warmup")

    if MODE == "b4":
        # User workload shape: streaming, max_tokens 4096, natural stop allowed
        r = stream_result(4096, tag="user4096")
        ok = (r.get("status") == 200 and r.get("sse_ok") and r.get("done_terminated")
              and r.get("all_chunks_json"))
        check(ok, f"user4096: SSE well-formed (chunks={r.get('n_chunks')})")
        ct, fr = r.get("completion_tokens"), r.get("finish_reason")
        check(ct is not None and ct <= 4096,
              f"user4096: completion_tokens <= 4096 (got {ct}, finish={fr})")
        if fr == "length":
            check(ct == 4096, f"user4096: length finish at exactly 4096 (got {ct})")

        # True concurrent B=4 with staggered admission + per-slot caps
        caps = [300, 400, 500, 600]
        results = {}
        done_evt = threading.Event()

        def worker(i, cap):
            time.sleep(0.4 * i)
            results[i] = stream_result(cap, cap, tag=f"batch{i}")
            done_evt.set()

        threads = [threading.Thread(target=worker, args=(i, c))
                   for i, c in enumerate(caps)]
        for t in threads:
            t.start()
        time.sleep(3.0)  # all four admitted and decoding
        probe_429("b4-full")
        # Wait for the first slot to free, then retry immediately
        deadline = time.time() + 300
        while not done_evt.wait(0.2):
            if time.time() > deadline:
                break
        r5 = stream_result(50, 50, tag="retry-after-free")
        check_exact(r5, 50, "b4-retry: request admitted once a slot freed")
        for t in threads:
            t.join()
        for i, cap in enumerate(caps):
            check_exact(results.get(i, {}), cap, f"batch-slot{i}")

        # Sequential continuations right after [DONE]: never a spurious 429
        for i in range(3):
            r = stream_result(24, 24, tag=f"seq{i}")
            check_exact(r, 24, f"sequential-{i}")

        # LoRA routing still works through the admission gate
        r = stream_result(32, 32, tag="vesper", model="Vesper-31B-Nocturne")
        check_exact(r, 32, "vesper-routing")

        depth_cap_check("b4")

    else:  # b1: scalar MP+MTP path
        for cap in (1, 7, 64, 200):
            r = stream_result(cap, cap, tag=f"scalar{cap}")
            check_exact(r, cap, f"scalar-cap{cap}")

        # 429 while the single slot is busy
        res = {}

        def long_job():
            res["long"] = stream_result(300, 300, tag="busy300")

        t = threading.Thread(target=long_job)
        t.start()
        time.sleep(2.0)
        probe_429("b1-full")
        t.join()
        check_exact(res.get("long", {}), 300, "b1-longjob")
        # Immediately after [DONE] the slot must be free (finish race)
        r = stream_result(20, 20, tag="after-done")
        check_exact(r, 20, "b1-immediate-continuation")

        for i in range(3):
            r = stream_result(16, 16, tag=f"seq{i}")
            check_exact(r, 16, f"sequential-{i}")

        depth_cap_check("b1")

    print("=" * 50, flush=True)
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES:", flush=True)
        for f in FAILURES:
            print("  -", f, flush=True)
        sys.exit(1)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
