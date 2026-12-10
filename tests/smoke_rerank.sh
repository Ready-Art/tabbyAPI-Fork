#!/bin/bash
# Live smoke for the native reranker: embeddings + rerank concurrent (CPU),
# per-key access + hot grant/revoke, aliases, top_n/return_documents,
# concurrency caps (429 + Retry-After), quiet per-user logging, and
# user-readable log_file (no ANSI, no width wrapping).
# Port 5001, temp CWD — never touches the user's running server.
# Run on westfox35: bash tests/smoke_rerank.sh
set -u
export TABBY_LOG_CONSOLE_WIDTH=200
D=/tmp/reranksmoke
V=$HOME/exl2work/venv/bin/python
T=$HOME/exl2work/tabbyAPI-Fork
H=http://127.0.0.1:5001

rm -rf "$D" && mkdir -p "$D" && cd "$D" || exit 1

cat > api_tokens.yml <<'EOF'
api_key: smoke-legacy-key
admin_key: smoke-admin-key
user_keys:
  - key: smoke-alice-key
    user: alice
    allow_embeddings: true
    allow_rerank: false
  - key: smoke-bob-key
    user: bob
    allow_rerank: true
EOF

"$V" - <<'PYEOF'
import json
small = {"query": "What is the capital of France?",
         "documents": ["Paris is the capital of France.",
                       "Bananas are a fruit.",
                       "Berlin is the capital of Germany."]}
json.dump(small, open("small.json", "w"))
topn = dict(small, top_n=2, return_documents=True)
json.dump(topn, open("topn.json", "w"))
big = {"query": "What is the capital of France?",
       "documents": [f"Document number {i} about various topics, cities and countries."
                     + " It discusses geography, history, economics and culture in detail." * 8
                     for i in range(64)]}
json.dump(big, open("big.json", "w"))
PYEOF

start_server() {
  setsid nohup "$V" "$T/main.py" > console.log 2>&1 &
  SPID=$!
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "$H/v1/models" -H 'x-api-key: smoke-admin-key' 2>/dev/null)
    [ "$code" = "200" ] && return 0
    sleep 1
  done
  echo "SERVER FAILED TO START"; tail -20 console.log; return 1
}

stop_server() {
  kill "$SPID" 2>/dev/null
  for i in $(seq 1 15); do kill -0 "$SPID" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$SPID" 2>/dev/null
}

req() { # key payload -> status
  curl -s -o /dev/null -w '%{http_code}' "$H/v1/rerank" \
    -H "x-api-key: $1" -H 'Content-Type: application/json' -d @"$2"
}

echo "=== PHASE 1: functional + permissions + quiet readable logs ==="
cat > config.yml <<'EOF'
network:
  host: 127.0.0.1
  port: 5001
logging:
  log_embedding_summary_interval: 3
  log_file: logs/server.log
model:
  model_dir: /home/westfox35/exl2work/models
embeddings:
  embedding_model_name: embeddinggemma-2
  embedding_model_dir: /home/westfox35/exl2work/models
rerank:
  rerank_model_name: mxbai-rerank-xsmall-v1
  rerank_model_dir: /home/westfox35/exl2work/models
EOF
start_server || { stop_server; exit 1; }

echo "alice rerank before grant (expect 403): $(req smoke-alice-key small.json)"
echo "grant: $(curl -s -X POST "$H/v1/auth/keys/rerank" -H 'x-admin-key: smoke-admin-key' -H 'Content-Type: application/json' -d '{"key":"smoke-alice-key","allowed":true}')"
echo "alice rerank after grant (expect 200): $(req smoke-alice-key small.json)"
echo "bob rerank (pre-granted, expect 200): $(req smoke-bob-key small.json)"
echo "legacy key rerank (expect 200): $(req smoke-legacy-key small.json)"
echo "/rerank alias (expect 200): $(curl -s -o /dev/null -w '%{http_code}' "$H/rerank" -H 'x-api-key: smoke-bob-key' -H 'Content-Type: application/json' -d @small.json)"
echo "revoke: $(curl -s -X POST "$H/v1/auth/keys/rerank" -H 'x-admin-key: smoke-admin-key' -H 'Content-Type: application/json' -d '{"key":"smoke-alice-key","allowed":false}')"
echo "alice rerank after revoke (expect 403): $(req smoke-alice-key small.json)"
curl -s -X POST "$H/v1/auth/keys/rerank" -H 'x-admin-key: smoke-admin-key' -H 'Content-Type: application/json' -d '{"key":"smoke-alice-key","allowed":true}' > /dev/null

echo "--- top_n + return_documents response: ---"
curl -s "$H/v1/rerank" -H 'x-api-key: smoke-bob-key' -H 'Content-Type: application/json' -d @topn.json
echo
echo "--- keys list shows allow_rerank: ---"
curl -s "$H/v1/auth/keys" -H 'x-admin-key: smoke-admin-key' | head -c 400
echo
echo "add carol with allow_rerank: $(curl -s -X POST "$H/v1/auth/keys/add" -H 'x-admin-key: smoke-admin-key' -H 'Content-Type: application/json' -d '{"user":"carol","key":"smoke-carol-key","allow_rerank":true}')"
echo "carol rerank (expect 200): $(req smoke-carol-key small.json)"
echo "embeddings regression alice (expect 200): $(curl -s -o /dev/null -w '%{http_code}' "$H/v1/embeddings" -H 'x-api-key: smoke-alice-key' -H 'Content-Type: application/json' -d '{"input":"hello world"}')"
echo "bad top_n (expect 400): $(curl -s -o /dev/null -w '%{http_code}' "$H/v1/rerank" -H 'x-api-key: smoke-bob-key' -H 'Content-Type: application/json' -d '{"query":"q","documents":["a"],"top_n":0}')"
echo "empty documents (expect 400): $(curl -s -o /dev/null -w '%{http_code}' "$H/v1/rerank" -H 'x-api-key: smoke-bob-key' -H 'Content-Type: application/json' -d '{"query":"q","documents":[]}')"

sleep 5
echo "--- per-request rerank spam (expect NONE): ---"
grep -aE "Received rerank|Finished rerank|POST /v1/rerank HTTP|POST /rerank HTTP" logs/server.log || echo "(none)"
echo "--- Rerank summary lines (expect user=alice/bob/carol counts): ---"
grep -a "Rerank (" logs/server.log || echo "(MISSING!)"
echo "--- Embeddings summary line: ---"
grep -a "Embeddings (" logs/server.log || echo "(MISSING!)"
echo "--- ANSI escapes in server.log (expect 0): ---"
grep -ac $'\x1b' logs/server.log || true
echo "--- long line intact past 80 cols (expect 1): ---"
grep -ac "cpu threads 16\.$" logs/server.log || true
stop_server

echo ""
echo "=== PHASE 2: concurrency caps (server 2, per-key 1) ==="
cat > config.yml <<'EOF'
network:
  host: 127.0.0.1
  port: 5001
logging:
  log_embedding_summary_interval: 0
model:
  model_dir: /home/westfox35/exl2work/models
rerank:
  rerank_model_name: mxbai-rerank-xsmall-v1
  rerank_model_dir: /home/westfox35/exl2work/models
  rerank_max_concurrent: 2
  rerank_max_concurrent_per_key: 1
EOF
start_server || { stop_server; exit 1; }

echo "--- same key x3 concurrent @per-key cap 1 (expect >=1x 429): ---"
# NOTE: wait on explicit curl PIDs only — a bare `wait` also waits on the
# never-exiting background SERVER job and hangs the script forever.
PIDS=()
for i in 1 2 3; do
  curl -s -o /dev/null -w '%{http_code}\n' "$H/v1/rerank" -H 'x-api-key: smoke-alice-key' -H 'Content-Type: application/json' -d @big.json &
  PIDS+=($!)
done > same_key_codes.txt
wait "${PIDS[@]}"
sort same_key_codes.txt | uniq -c
echo "--- 429 carries Retry-After (expect header): ---"
curl -s -o /dev/null "$H/v1/rerank" -H 'x-api-key: smoke-alice-key' -H 'Content-Type: application/json' -d @big.json &
BGPID=$!
sleep 0.3
curl -s -D - -o /dev/null "$H/v1/rerank" -H 'x-api-key: smoke-alice-key' -H 'Content-Type: application/json' -d @big.json | grep -iE "HTTP/|retry-after"
wait $BGPID
echo "--- 3 distinct keys @server cap 2 (expect >=1x 429): ---"
PIDS=()
for k in smoke-alice-key smoke-bob-key smoke-carol-key; do
  curl -s -o /dev/null -w '%{http_code}\n' "$H/v1/rerank" -H "x-api-key: $k" -H 'Content-Type: application/json' -d @big.json &
  PIDS+=($!)
done > multi_key_codes.txt
wait "${PIDS[@]}"
sort multi_key_codes.txt | uniq -c
stop_server

cd / && rm -rf "$D"
echo "SMOKE DONE"
