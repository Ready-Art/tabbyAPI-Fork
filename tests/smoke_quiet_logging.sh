#!/bin/bash
# Live smoke for quiet console logging + per-user embedding summaries.
# Embeddings-only server on port 5001 (CPU), temp CWD — never touches the
# user's running server. Run on westfox35: bash tests/smoke_quiet_logging.sh
set -u
# Wide console so rich doesn't wrap log lines (grep assertions need full lines).
export TABBY_LOG_CONSOLE_WIDTH=200
D=/tmp/logsmoke
V=$HOME/exl2work/venv/bin/python
T=$HOME/exl2work/tabbyAPI-Fork

rm -rf "$D" && mkdir -p "$D" && cd "$D" || exit 1

cat > api_tokens.yml <<'EOF'
api_key: smoke-legacy-key
admin_key: smoke-admin-key
user_keys:
  - key: smoke-alice-key
    user: alice
    allow_embeddings: true
  - key: smoke-bob-key
    user: bob
    allow_embeddings: true
EOF

start_server() {
  setsid nohup "$V" "$T/main.py" > server.log 2>&1 &
  SPID=$!
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:5001/v1/models -H 'x-api-key: smoke-admin-key' 2>/dev/null)
    [ "$code" = "200" ] && return 0
    sleep 1
  done
  echo "SERVER FAILED TO START"; tail -20 server.log; return 1
}

stop_server() {
  kill "$SPID" 2>/dev/null
  for i in $(seq 1 15); do kill -0 "$SPID" 2>/dev/null || return 0; sleep 1; done
  kill -9 "$SPID" 2>/dev/null
}

send_requests() {
  for i in 1 2 3; do
    curl -s -o /dev/null -w "alice req$i: %{http_code}\n" http://127.0.0.1:5001/v1/embeddings \
      -H 'x-api-key: smoke-alice-key' -H 'Content-Type: application/json' \
      -d '{"input": ["hello world", "another text"], "model": "embeddinggemma-2"}'
  done
  for i in 1 2; do
    curl -s -o /dev/null -w "bob req$i: %{http_code}\n" http://127.0.0.1:5001/v1/embeddings \
      -H 'x-api-key: smoke-bob-key' -H 'Content-Type: application/json' \
      -d '{"input": "quick test", "model": "embeddinggemma-2"}'
  done
}

echo "=== PHASE 1: defaults (access log off, 3s summary interval) ==="
cat > config.yml <<'EOF'
network:
  host: 127.0.0.1
  port: 5001
logging:
  log_embedding_summary_interval: 3
model:
  model_dir: /home/westfox35/exl2work/models
embeddings:
  embedding_model_name: embeddinggemma-2
  embedding_model_dir: /home/westfox35/exl2work/models
EOF
start_server || { stop_server; exit 1; }
send_requests
sleep 5
echo "--- per-request/access lines (expect NONE): ---"
grep -aE "Received embeddings|Finished embeddings|POST /v1/embeddings HTTP" server.log || echo "(none)"
echo "--- summary lines (expect user=alice 3 reqs / user=bob 2 reqs): ---"
grep -a "Embeddings (" server.log || echo "(MISSING!)"
stop_server

echo ""
echo "=== PHASE 2: log_http_access: true (access lines must return) ==="
cat > config.yml <<'EOF'
network:
  host: 127.0.0.1
  port: 5001
logging:
  log_embedding_summary_interval: 0
  log_http_access: true
model:
  model_dir: /home/westfox35/exl2work/models
embeddings:
  embedding_model_name: embeddinggemma-2
  embedding_model_dir: /home/westfox35/exl2work/models
EOF
start_server || { stop_server; exit 1; }
send_requests
sleep 2
echo "--- access lines (expect 5): ---"
grep -ac "POST /v1/embeddings HTTP" server.log
echo "--- summary lines (expect NONE, interval 0): ---"
grep -a "Embeddings (" server.log || echo "(none)"
stop_server

cd / && rm -rf "$D"
echo "SMOKE DONE"
