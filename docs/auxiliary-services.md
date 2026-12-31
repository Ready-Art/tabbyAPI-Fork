# Auxiliary Services

Services that run alongside (or behind) the main generation model: multi-user API keys, concurrent embeddings and reranking, the Gemma-4 vision tower, authenticated TTS and ComfyUI proxies, and the MCP bridge for agentic tool use. The auxiliary model containers are **CPU-first** with optional TP-sharded GPU offload; the proxies keep upstream servers internal — their URLs are never exposed in responses, errors, headers or websocket close reasons.

## Multi-user API keys

Beyond the legacy single `api_key`/`admin_key`, the fork supports **multiple user API keys**, each with an identifier (username/org/email) and a ban flag, managed **without restarting** — changes persist to `api_tokens.yml` and take effect on the next request.

```yaml
api_key: <legacy single key>
admin_key: <admin key>
user_keys:
  - key: <token>
    user: alice@example.com
    banned: false
    allow_embeddings: false
  - key: <token>
    user: bob
    banned: false
    allow_embeddings: true
```

Any non-banned user key is valid for general API calls; a banned key is rejected (401) immediately. Per-key feature gates (all default `false` for user keys; legacy api/admin keys always pass): `allow_embeddings`, `allow_rerank`, `allow_vision`, `allow_tts`, `allow_comfyui`, `allow_mcp`. Disallowed keys get 403 on the gated endpoints only.

Admin endpoints (all require the **admin key**):

| Endpoint | Body | Effect |
|---|---|---|
| `GET /v1/auth/keys` | — | List user keys (key, user, banned, feature grants). |
| `POST /v1/auth/keys/add` | `{user, key?, allow_*?}` | Add a key (generated if absent); returns the token. |
| `POST /v1/auth/keys/remove` | `{key}` | Remove a key. |
| `POST /v1/auth/keys/ban` | `{key, banned}` | Ban / unban. |
| `POST /v1/auth/keys/embeddings` | `{key, allowed}` | Grant/revoke `/v1/embeddings`. |
| `POST /v1/auth/keys/rerank` | `{key, allowed}` | Grant/revoke `/rerank` + `/v1/rerank`. |
| `POST /v1/auth/keys/vision` | `{key, allowed}` | Grant/revoke image input. |
| `POST /v1/auth/keys/tts` | `{key, allowed}` | Grant/revoke `/v1/audio/speech`. |
| `POST /v1/auth/keys/comfyui` | `{key, allowed}` | Grant/revoke `/v1/comfyui/*`. |
| `POST /v1/auth/keys/mcp` | `{key, allowed, allowed_urls?}` | Grant/revoke MCP + optional per-key URL narrowing. |
| `POST /v1/auth/keys/limits` | per-key limit fields | Abuse limits — [Web Frontend](web-frontend.md#per-key-abuse-limits-limits). |
| `POST /v1/auth/reload` | — | Re-read `api_tokens.yml` (manual file edits). |

Request-summary lines carry `user=<identifier>` for the authenticated key (legacy keys log `user=api`/`user=admin`). Each user key isolates its prompt cache by default (hashed-key `cache_salt` namespace) — [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md#per-tenant-isolation-cache_salt). Self-serve registration with manual approval: [Web Frontend](web-frontend.md#key-registration).

## EmbeddingGemma-2 — concurrent embeddings

`google/embeddinggemma-2` runs **at the same time as the main generation model** through a native CPU-first backend — no infinity-emb/extras required. The text tower (24 layers, SWA-512 + full attention, PLE gating) is a direct port of transformers' `modeling_embedding_gemma2.py`; only `language_model.*` weights load. Embeddings = mean pooling + L2 normalize (768-dim), with OpenAI-compatible `dimensions` (MRL truncation + re-normalize) and an optional `prompt_name` task prefix (from `config_sentence_transformers.json`, e.g. `SearchQuery`, `Document`). Other embedding models use infinity-emb (`pip install .[extras]`).

```yml
embeddings:
  embedding_model_name: embeddinggemma-2   # auto-loads at startup, alongside the main model
  embeddings_cpu_threads: 0                # 0 = auto (min(16, cores)); set per-forward
  embeddings_gpu_layers: 0                 # 0 = pure CPU/RAM; 24 = all layers on GPU
  embeddings_int8: false                   # weight-only INT8: ~4x less RAM/VRAM
```

- **CPU/RAM primary, multi-threaded:** fp32 compute (the model card forbids fp16). The embedding worker sets its own torch thread count around each forward and restores it, so generation dispatch is unaffected.
- **Optional VRAM offload, TP-sharded on MP:** `embeddings_gpu_layers: N` moves the trailing N layers (+ final norm/projection/pooling) to GPU, sharded across the main model's GPUs (attention heads + MLP intermediate split; KV heads replicated when world > KV heads). The embed table + PLE projection always stay in RAM. Footprint ~224 MiB bf16 total (~56 MiB/GPU at TP×4; ~28 MiB/GPU INT8) + a ~300 MiB CUDA context on each non-master GPU in the master process. `embeddings_device: cuda` = all layers.
- **INT8** (`embeddings_int8`): weight-only, per-output-channel symmetric scales, quantize-before-shard; compute stays fp32 (CPU) / bf16 (GPU).
- **Access:** user keys need `allow_embeddings` (hot grant). **Concurrency:** dedicated worker thread (sub-batched, padding-trimmed) — the event loop and generation workers are never blocked. In-flight caps `embeddings_max_concurrent` (server-wide) and `embeddings_max_concurrent_per_key` (0 = unlimited; auth-disabled traffic shares one anonymous bucket); over-cap requests get **429 + Retry-After**.
- Other keys: `embedding_model_dir`, `embedding_backend` (auto/native/infinity), `embeddings_max_seq_len` (default 2048; model supports 8192; longer inputs truncated). Usage aggregates into the `log_embedding_summary_interval` INFO lines.

## Cross-encoder reranking (DeBERTa-v2)

`mixedbread-ai/mxbai-rerank-xsmall-v1` (DeBERTa-v2-xsmall, 70.8M params) runs **concurrently with the main model AND the embedding model** — all three containers serve at once. Native CPU-first backend, a direct port of transformers' `modeling_deberta_v2.py` for `share_att_key=true`: disentangled attention, post-LN blocks, CLS ContextPooler and a 1-unit classifier whose raw logit is the relevance score. Serves `POST /rerank` and `POST /v1/rerank` (Jina/Cohere/infinity-compatible).

```yml
rerank:
  rerank_model_name: mxbai-rerank-xsmall-v1
  rerank_cpu_threads: 0        # 0 = auto (min(16, cores))
  rerank_gpu_layers: 0         # 0 = pure CPU/RAM; 12 = all layers on GPU
  rerank_int8: false
```

```json
{"query": "What is a reranker?", "documents": ["doc a", "doc b"], "top_n": 2, "return_documents": false}
→ {"id": "...", "model": "mxbai-rerank-xsmall-v1",
   "results": [{"index": 1, "relevance_score": 4.21}, {"index": 0, "relevance_score": -1.3}],
   "usage": {"prompt_tokens": 42, "total_tokens": 42}}
```

- The 128k-vocab word-embedding table (~49M of the 70.8M params) always stays in RAM: ~280 MB fp32 / ~75 MB INT8 total. Optional TP-sharded GPU offload (`rerank_gpu_layers`, `rerank_device: cuda` = all): ~85 MiB bf16 total for all 12 layers (~21 MiB/GPU at TP×4) + the ~300 MiB per-GPU CUDA context. GPU forwards hold the exllamav2 capture gate.
- INT8 weight-only like embeddings. Access: `allow_rerank` (hot grant). Caps: `rerank_max_concurrent` / `rerank_max_concurrent_per_key` (429 + Retry-After). `rerank_max_seq_len` default 512 (trained length; longer pairs truncated). Usage joins the aggregated summaries (`Rerank (60s): user=alice 12 reqs, 240 pairs, 96000 tok`).

## Vision

The native **Gemma-4 vision tower** loads a **separate mmproj-style vision weight artifact** alongside the main EXL2.5 text model (the text quant is never modified) and runs concurrently — like a GGUF `mmproj`. **Image input only**: video and audio content parts are rejected with 400. Muse-Glimmer towers dispatch to their own CPU-only container.

Build the mmproj from a full HF checkpoint (extracts only `vision_tower.*` + `embed_vision.*`, ~575M params for Gemma-4-31B):

```bash
python backends/vision/convert_mmproj.py \
    --model_dir models/gemma-4-31B-it \
    --output_dir models/gemma-4-31B-vision-mmproj
```

Then set `vision.vision_model_name: gemma-4-31B-vision-mmproj`. Images are sent as OpenAI `image_url` content parts on chat completions. Access: `allow_vision` (hot grant via `POST /v1/auth/keys/vision` or at key add); legacy api/admin keys always pass.

The tower is a bidirectional SigLIP-style encoder (axial 2-D RoPE, q/k/v RMSNorm, 3×3 spatial pooling). The **soft-token count per image is variable** — set by the aspect-ratio-preserving resize into the patch budget, capped by `vision_max_soft_tokens` (70/140/280/560/1120, default 280). CPU-first (fp32) with optional weight-only quantization (`vision_weights`: fp16/int8/q6/int4) and TP-sharded GPU layer offload (`vision_gpu_layers`, `vision_device: cuda` = all 27 layers), mirroring embeddings/rerank. **No KV cache** (single-pass encoder); flash SDPA bounds the per-image activation working set to a few hundred MB even at the 1120-token cap.

Abuse guards: `vision_max_images_per_prompt` (0 = unlimited; over-cap 400), `vision_max_concurrent[_per_key]` (429 + Retry-After), `vision_rate_limit[_per_key]` per rolling `vision_rate_window` (default 60 s). Usage aggregates per user (`Vision (60s): user=alice 3 reqs, 5 images, 1400 tok`).

## TTS proxy (faster-qwen3-tts)

`POST /v1/audio/speech` follows the OpenAI TTS contract and forwards to an internal [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) OpenAI server (`examples/openai_server.py`). **Off by default**; enabling requires a server restart, per-key grants are hot.

```yaml
proxy:
  tts:
    enable: true
    base_url: http://127.0.0.1:8000   # internal faster-qwen3-tts server
    api_key: null                     # upstream key (Bearer), null = no auth header
    default_voice: sohee
    default_model: tts-1
    # voices: [sohee, serena, ...]    # advertised by /v1/audio/voices
    timeout: 300
    max_input_chars: 0                # 0 = unlimited
```

```bash
curl http://<tabby>/v1/audio/speech -H "x-api-key: <key>" \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world.", "voice": "sohee", "response_format": "wav"}' \
  --output speech.wav
```

- Defaults: `model: tts-1`, `voice: sohee`, `response_format: wav`.
- **Upstream API key:** set `proxy.tts.api_key` when the internal server requires auth (current faster-qwen3-tts `openai_server.py` refuses to start without `--api-key` / `QWEN_TTS_API_KEY`). Sent upstream as `Authorization: Bearer <key>`; the client's tabbyAPI key is never forwarded and the upstream key never appears in responses or errors.
- **Voices are user-selectable** — any voice the upstream knows can be passed explicitly. `GET /v1/audio/voices` lists the advertised voices (default: the nine Qwen3-TTS CustomVoice speakers — sohee, serena, vivian, uncle_fu, dylan, eric, ryan, aiden, ono_anna) with descriptions. Informational only; set `proxy.tts.voices` to match your upstream (e.g. `voices.json` clone names). Unknown voices fall back to the upstream default.
- `wav`/`pcm` responses **stream** chunk-by-chunk as the upstream generates; `mp3` arrives complete (upstream contract). `speed` is forwarded (upstream currently accepts but does not apply it).
- `max_input_chars` caps input globally (400 before the upstream is touched); empty input → 400; upstream unreachable → generic 502.
- Access: `allow_tts` (hot grant). Per-key request rate limits apply to every proxy request (429 + Retry-After); token budgets do not (no tokenization in the proxy).

## ComfyUI proxy — per-key isolation

ComfyUI's native API is a workflow-graph API (queue a graph, poll history, fetch outputs). The proxy exposes it under `/v1/comfyui/*` with the multi-tenant layer ComfyUI itself lacks. **Off by default**; restart to enable, hot grants.

```yaml
proxy:
  comfyui:
    enable: true
    base_url: http://127.0.0.1:8188   # internal ComfyUI server
    timeout: 600
```

| tabbyAPI route | ComfyUI route | Notes |
|---|---|---|
| `POST /v1/comfyui/prompt` | `POST /prompt` | `{prompt: <API-format graph>, client_id?}` → `{prompt_id, number}` |
| `GET /v1/comfyui/history` | `GET /history` | filtered to the key's own prompts |
| `GET /v1/comfyui/history/{id}` | `GET /history/{id}` | 404 for other keys' prompts |
| `GET /v1/comfyui/view?filename=…` | `GET /view` | only files from the key's own history/uploads |
| `GET /v1/comfyui/queue` | `GET /queue` | filtered to the key's own prompts |
| `POST /v1/comfyui/upload/image` (`/mask`) | `POST /upload/image` (`/mask`) | multipart; uploaded file becomes visible to that key |
| `GET /v1/comfyui/system_stats`, `/object_info[/{node}]`, `/models/{folder}`, `/embeddings`, `/extensions`, `/features` | same | read-only info |
| `WS /v1/comfyui/ws?api_key=<key>&clientId=<id>` | `WS /ws` | execution events filtered by prompt ownership; browsers pass `?api_key=` (or `?token=`), header auth also works |

**Ownership isolation:** a user key only sees its own submissions — history/queue filtered, other keys' prompts/files answer 404. Output files become visible to a key when it fetches the history entries referencing them (or uploads them). Legacy api/admin keys see everything. Ownership records are in-memory (they mirror ComfyUI's queue/history lifetime); after a tabbyAPI restart earlier prompts are no longer visible (fail-closed).

**Never proxied:** `/free`, `/interrupt`, queue/history clears, `/userdata*`, `/users*`, the ComfyUI web UI — destructive/admin operations stay off the public surface.

**TabbyAPI-only access:** image generation is reachable only through the tabbyAPI backend with the full permission chain — valid tabby key + `allow_comfyui` grant + per-key rate limits, on every route including the websocket. BeaverNet and Custom API are browser-direct **text** endpoints with no image-generation path. Typical client flow: upload inputs → `POST /prompt` → poll `GET /history/{prompt_id}` (or watch `/ws`) → `GET /view?filename=…&type=output`.

## MCP bridge

Browsers cannot call arbitrary MCP servers directly (CORS), so tabbyAPI speaks the MCP protocol on the user's behalf: **`/v1/web/mcp/*`**, gated by the `mcp:` config section (`enable: true` default, `timeout: 120`, `max_servers_per_key: 10`, `session_idle: 600`). Users register their own remote MCP servers in the `/chat` Assistant → Tools panel; server configs (name, URL, auth headers) live **only in the browser** and ride each request — the server stores nothing persistent. Unlike BeaverNet, MCP credentials DO transit tabbyAPI (it must, to speak the protocol) — use HTTPS for remote servers.

- **Transports:** Streamable HTTP (2025-03-26 / 2025-06-18, JSON or SSE-framed responses, `Mcp-Session-Id` sessions) with a legacy HTTP+SSE (2024-11-05) fallback. Sessions cached per (key, URL, headers) with idle expiry; stale sessions re-initialize transparently. Redirects never followed; only http/https URLs without embedded credentials; responses capped at 8 MB.
- **Per-key gate:** user keys need `allow_mcp` (admin console Keys tab or `POST /v1/auth/keys/mcp`; legacy keys exempt; `disable_auth` → everyone). Per-key rate limits apply. Tool names are qualified `<server-slug>__<tool>` so multiple servers never collide.
- **URL allowlist (SSRF lockdown, two layers):** the bridge makes the LAN host issue requests to user-supplied URLs. **Global boundary:** `mcp.allowed_urls` (default empty = unrestricted); non-empty = default-deny — every URL must match an entry or the bridge refuses with 403 before connecting, binding ALL keys. **Per-key narrowing:** `UserKey.mcp_allowed_urls` intersects with the global list (`POST /v1/auth/keys/mcp {key, allowed, allowed_urls}`, hot; `[]` clears). Entry grammar: exact URL (query/fragment ignored), origin, hostname, IP literal, CIDR (v4/v6; IPv4-mapped IPv6 normalized); hostname URLs checked against IP/CIDR entries must resolve entirely inside the listed ranges. Enforcement covers the initial URL, the legacy-SSE `endpoint` event and every POST target. Malformed entries fail closed. Residual: DNS TOCTOU — prefer IP/CIDR/origin entries for anything sensitive.
- **TabbyAPI-only access:** the full permission chain (valid tabby key + `allow_mcp` + rate limits + allowlist) on every route. Under BeaverNet/Custom endpoints the assistant gets no tools and remote-emitted tool calls are never executed.

### Connecting Open Terminal

[Open Terminal](https://github.com/open-webui/open-terminal) is a self-hosted REST "computer for agents" (shell, files, git, browser, desktop) with Bearer API-key auth. Its MCP server exposes every REST endpoint as MCP tools:

```bash
pip install "open-terminal[mcp]"          # fastmcp extra (NOT in the default Docker image)
OPEN_TERMINAL_API_KEY='your-key' open-terminal mcp \
  --transport streamable-http --host 0.0.0.0 --port 8001
```

The MCP endpoint is **`http://<host>:8001/mcp`** (fastmcp's default path). In the chat: Assistant → ⚙ → Tools → Add MCP server with that URL and `Authorization: Bearer your-key`. The assistant can then run commands, read and edit files; the **Files panel (📂)** browses the sandbox filesystem directly and the model's `display_file` calls open there. Docker deployments: `docker exec <c> pip install fastmcp`, then `docker exec -d <c> open-terminal mcp --transport streamable-http --host 0.0.0.0 --port 8001` (publish 8001).

## Related

[Web Frontend](web-frontend.md) · [Server Options](server-options.md) · [Usage](usage.md) · [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md)
