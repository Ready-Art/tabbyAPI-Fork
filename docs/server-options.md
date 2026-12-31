# Server Options

TabbyAPI is configured through `config.yml`; **[`config_sample.yml`](../config_sample.yml) is the authoritative reference** — every key has a descriptive comment. This page tours the server-side blocks. CLI args override config values (booleans invert: `--gpu_split-auto False` turns a config `true` off). Model/draft/LoRA load keys are ephemeral unless listed in `use_as_default`.

Other blocks live on their own pages: [embeddings/rerank/vision/proxy/mcp](auxiliary-services.md), [web/limits](web-frontend.md), [beavernet](sharing.md), [sampling](sampling.md), [prompt-cache/scheduler model keys](prompt-cache-and-scheduler.md), [KV quantization](kv-and-quantization.md), [drafting](drafting.md).

## Authentication

Every endpoint requires a key. Two permission levels:

- **API key** — non-invasive endpoints (generation, model listing). List endpoints return only the currently loaded object.
- **Admin key** — protected resource endpoints (load/unload, downloads, key management). List endpoints return the whole directory.

Keep the admin key to yourself; share only the API key. Keys are generated on first start into `api_tokens.yml`. If a key is compromised: stop the server, delete `api_tokens.yml`, restart — new keys are generated. `network.disable_auth: true` bypasses checks entirely; only do this behind your own access control. Multi-user keys with per-key permissions and hot management: [Auxiliary Services](auxiliary-services.md#multi-user-api-keys).

## Networking (`network:`)

| Key | Type (default) | Effect |
|---|---|---|
| `host` | String (127.0.0.1) | Bind address. `0.0.0.0` accepts remote clients. |
| `port` | Int (5000) | TCP port. |
| `disable_auth` | Bool (false) | Disable API authentication. |
| `disable_fetch_requests` | Bool (false) | Reject request-driven external fetches (e.g. images from URLs) with 400. Inline `data:image/...;base64` still works. Does not gate the admin-key `/v1/download`. |
| `disable_text_completion` | Bool (false) | Fully disable `POST /v1/completions` (404 + explanatory error); the BeaverNet agent stops advertising the path. Chat completions keep working; Kobold routes are unaffected (disable via `api_servers`). |
| `sse_ping_interval` | Int (15) | Seconds between SSE keep-alive pings on streaming responses. Pings are SSE comments (ignored by compliant clients) that keep proxies/load balancers/clients from dropping an idle stream during a long prefill. `0` disables. Applies to chat, completions, Kobold and model-load streams. |
| `send_tracebacks` | Bool (false) | Send server tracebacks to clients. Not recommended when sharing the instance. |
| `api_servers` | List (["OAI"]) | API servers to enable: `"OAI"`, `"Kobold"`. |

There is no CORS allowlist knob: the built-in web pages are same-origin with strict CSP, and API clients authenticate with keys. Browser-direct chat endpoints (`/chat` Provider tab) widen only the chat page's `connect-src` — see [Web Frontend](web-frontend.md).

## Logging (`logging:`)

| Key | Type (default) | Effect |
|---|---|---|
| `log_request_summary` | Bool (true) | One summary line per generation request: source (**BeaverNET** via the built-in agent, or `direct(<client address>)`), route, model, kind (**chat**, **+tools**, **+reasoning** — from explicit signals like `tools`, tool-loop messages, `reasoning_effort`, `enable_thinking`, `reasoning_budget_tokens`), streaming, and `user=<identifier>` for authenticated keys. Example: `Request 3f9a2c1d: BeaverNET POST /v1/chat/completions model=my-model kind=chat+tools+reasoning stream=yes`. |
| `log_file` | String (None) | Tee ALL console output (stdout + stderr) to this file, including TP worker tracebacks and native CUDA/NCCL crash messages (workers inherit the tee'd descriptors). Appends, no rotation. The file copy is plain readable text: ANSI stripped, soft-wrap on — one log line = one file line, readable via `cat`/`less`/`grep`. |
| `log_http_access` | Bool (false) | uvicorn per-request HTTP access lines. Off by default to keep the console quiet under load. |
| `log_embedding_summary_interval` | Int (60) | Seconds between aggregated embedding/rerank/vision usage summaries attributed to API-key users (`0` = off). Example: `Embeddings (60s): user=alice 42 reqs, 128 inputs, 18432 tok`. Per-request lines remain at `TABBY_LOG_LEVEL=DEBUG`. |

**Privacy:** prompt, message and response content is **never** written to logs — there is no content-logging option. Summaries are metadata only.

## Sampling (`sampling:`)

Overrides, not samplers themselves — full detail in [Sampling](sampling.md).

| Key | Type (default) | Effect |
|---|---|---|
| `override_preset` | String (None) | Startup preset from `sampler_overrides/`. |
| `ban_regex` | List ([]) | Regex patterns hard-banned from generated text via proactive logit masking (no backtracking). Works with MP + MTP + multi-batch. Per-request override: `ban_regex` body field. Case-insensitive; 512-char enforcement window. |
| `ban_regex_file` | String (None) | YAML/JSON file of patterns merged at config parse. |
| `ban_slop` | List ([]) | Word/phrase list banned via proactive Aho-Corasick masking; exact, case-insensitive, word-boundary aware; per-position cost flat in list size. Per-request override: `ban_slop` body field. |
| `ban_slop_file` | String (None) | YAML/JSON phrase file merged at config parse (bare list, `ban_slop`/`phrases` mapping, or antislop-style `[[phrase, score], ...]`). |

## Developer (`developer:`)

Experimental flags; may be removed at any point.

| Key | Type (default) | Effect |
|---|---|---|
| `unsafe_launch` | Bool (false) | Skip dependency checks on startup. Debugging only. |
| `disable_request_streaming` | Bool (false) | Forcefully disable streaming requests. |
| `realtime_process_priority` | Bool (false) | Realtime process priority (admin/sudo required; otherwise highest userland priority). |
| `seqlog` | Bool (false) | Log to a Seq server. |
| `seqlog_server_url` | String (http://localhost:5341) | Seq URL. |
| `seqlog_api_key` | String (None) | Seq API key. |

## Model (`model:`)

Load-time options; most apply only at initial load unless added to `use_as_default`.

| Key | Type (default) | Effect |
|---|---|---|
| `model_dir` | String ("models") | Model directory (persisted across loads). |
| `model_name` | String (None) | Folder to load at startup. Required for startup load. |
| `model_alias` | String (None) | Public name reported by `/v1/models` + `/v1/model`; loading still uses the directory name. |
| `backend` | String (auto) | `exllamav2` or `exllamav3`; auto-detected when blank. |
| `inline_model_loading` | Bool (false) | Allow model switching via the request `model` field — see [Usage](usage.md#inline-loading). |
| `use_dummy_models` | Bool (false) | Serve dummy OAI model cards for clients that enforce specific model names. |
| `dummy_model_names` | List (["gpt-3.5-turbo"]) | Dummy names. |
| `use_as_default` | List ([]) | Keys to apply as fallback defaults on API loads (also applies to the `draft_model` sub-block). |
| `max_seq_len` | Int (from config.json) | Max context length. |
| `cache_size` | Int (max_seq_len) | Per-row KV depth; multiple of 256, ≥ max_seq_len. For CFG use 2 × max_seq_len. |
| `cache_mode` | String ("FP16") | Legacy KV mode: FP16/Q8/Q6/Q4 (exllamav2). The fork's per-side precision keys supersede it — see [KV & Weight Quantization](kv-and-quantization.md). |
| `chunk_size` | Int (2048) | Prefill chunk tokens. Lower = less VRAM, slower ingestion. Honored on MP; a larger chunk deepens the SWA ring (`window + chunk`), so give the master a slightly larger `gpu_split` share if it OOMs on load. |
| `tensor_parallel` | Bool (false) | Enable TP; falls back to autosplit without `gpu_split`. Ignores `gpu_split_auto`. |
| `tensor_parallel_backend` | String ("native") | `native` (paged dynamic generator, batching), `sp` (fork single-process streaming TP), `mp` (fork multiprocess TP, one worker per GPU; alias `nccl`). SWA models require `sp`/`mp`. |
| `tp_graphs` | Bool (true) | Whole-step TP CUDA graphs (fork sp/mp). Sets `EXL2_TP_GRAPHS`. |
| `flashinfer_plan_cache` | Bool (false) | Experimental FlashInfer plan cache (`EXLLAMA_FLASHINFER_PLAN_CACHE`); re-planning per call is the correctness-first default. |
| `gpu_split_auto` | Bool (true) | Autosplit across GPUs (ignored when `tensor_parallel` is on). |
| `autosplit_reserve` | List ([96]) | MB of VRAM to reserve per GPU under autosplit. |
| `gpu_split` | List ([]) | GiB per GPU for TP. |
| `rope_scale` / `rope_alpha` | Float (1.0 / None) | RoPE overrides; ignored for YaRN models (read from the checkpoint). |
| `max_batch_size` | Int (auto) | Max concurrent prompts. Fork TP paths force 1 except **mp + MTP**, where it is the experimental multi-batch opt-in — see [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md). |
| `prompt_template` | String (None) | Jinja template name from `templates/`. |
| `vision` | Bool (false) | Enable vision if the model supports it (auxiliary mmproj path: [Auxiliary Services](auxiliary-services.md#vision)). |
| `reasoning` / `reasoning_start_token` / `reasoning_end_token` / `reasoning_suppress_header` | | Reasoning parser — [Reasoning & Tool Calling](reasoning-and-tools.md). |
| `force_enable_thinking` / `force_thought_block` | Bool (false) | Thinking controls — [Reasoning & Tool Calling](reasoning-and-tools.md). |
| `reasoning_budget_tokens` / `reasoning_budget_message` | Int (0) / String ("") | Thought-token cap — [Reasoning & Tool Calling](reasoning-and-tools.md#reasoning-budget). |
| `tool_format` | String (None) | Tool-call parser — [Reasoning & Tool Calling](reasoning-and-tools.md#tool-calling). |
| `warmup` / `warmup_tokens` | Bool (false) / Int (32) | Load-time dummy generations so graphs capture and kernels JIT before the first real request; failure is logged, never blocks the load. |
| `kv_cache*`, `swa_kv_cache*`, `head_weights`, `requant_*`, `moe_offload_experts`, `unified_kv_cache` | | Quantization/offload — [KV & Weight Quantization](kv-and-quantization.md). |
| `prompt_cache_*`, `priority_queue`, `priority_preempt`, `max_reprocess_tokens`, `batch_window_*`, `reprocess_*` | | Cache tiers + scheduler — [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md). |
| `ngram_mode` / `ngram_hybrid_mb` | String ("disk") / Int (1024) | Engram n-gram table storage for models with hashed n-gram tables: `disk` (pread per lookup), `ram` (full table in host RAM), `hybrid` (disk + LRU row cache). Never VRAM-resident; on MP the lookup runs replicated per rank. |

## Draft model (`draft_model:`)

Sub-block of model options; same ephemeral rules. Full semantics in [Speculative Decoding](drafting.md).

| Key | Type (default) | Effect |
|---|---|---|
| `draft_mode` | String ("model") | `model`, `disabled`, `mtp`, `dflash`, `eagle`, `ngram`. `mtp` + empty `draft_model_name` = built-in MTP module (`mtp.*`) on Qwen3.8-27B; `mtp` auto-detects assistant/DFlash2/EAGLE checkpoints. `ngram` is exllamav3-only. |
| `draft_model_dir` | String ("models") | Drafter directory (persisted). |
| `draft_model_name` | String (None) | Drafter folder; empty for built-in MTP or Gemma-4 assistant auto-discovery. |
| `draft_rope_scale` / `draft_rope_alpha` | Float (1.0 / None) | Drafter RoPE overrides. |
| `draft_cache_mode` | String ("FP16") | Drafter cache mode (model-mode drafters). |
| `draft_gpu_split` | List ([]) | Drafter GPU split. |
| `draft_num_tokens` | Int (mode default) | Draft window width W. |
| `draft_device` | Int (0) | Device for the single-device MTP/DFlash drafter. On 2-GPU splits prefer `1` for DFlash — see [Model Support](model-support.md). |
| `mtp_draft_graph` | Bool (true) | Whole-window drafter CUDA graph (`EXL2_MTP_DRAFT_GRAPH`). |
| `mtp_tp` | Bool (true) | TP-sharded drafter vocab head (`EXL2_MTP_TP`), MP only. |
| `mtp_weights` / `mtp_int8_weights` | String (fp16) / Bool | Drafter weight precision fp16/int8/q6/int4 (bool = legacy int8 alias). |
| `mtp_int4_v2` | Bool (true) | INT4 GEMV v2 kernel (16-weight uint64 stripes, dual accumulators for m ≤ 4). |
| `sparse_draft_head` | Int (0) | Frequency-subset draft vocab columns (try 16384); 0 = full head. |
| `sparse_weights` | String (follow mtp_weights) | Subset precision, independent of drafter layers. |
| `mtp_int8_kv` | Bool (false) | INT8-primary gathered shadow / built-in own-KV. |
| `mtp_kv_cache[_k/_v]` | String (fp16) | EAGLE own-KV precision per side. |
| `eagle_verify` | Bool (unset) | Load-time EAGLE verify warmup (`EXL2_EAGLE_VERIFY`) — see [Drafting — EAGLE diagnostics](drafting.md#eagle). |
| `ngram_match_min` | Int (2) | exllamav3 n-gram minimum match. |

## LoRA (`lora:`)

| Key | Type (default) | Effect |
|---|---|---|
| `lora_dir` | String ("loras") | LoRA directory (persisted). |
| `loras` | List ([]) | `{name, scaling}` entries. **Combine mode (default):** all apply to the main model simultaneously at their scaling; the stack carries a generation identity, so load/unload invalidates cached prompt lineages. Replacement tables blend as `base + Σ scaling·(table − base)`. |
| `per_request_routing` | Bool (false) | Legacy mode: each adapter is a routable model name; the request `model` field selects one per job. |

LoRAs work on TP/MP including row-parallel `down_proj`; multi-batch applies per-row adapter masks (different slots, different adapters). Replacement `lm_head`s stay fp16. Muse-Glimmer's separate `gate_proj` is fused into `q_proj` at load and adapter deltas expand into the fused layout automatically.

## Memory (`memory:`)

| Key | Type (default) | Effect |
|---|---|---|
| `sysmem_recurrent_cache` | Int (4096) | Max recurrent-cache size in system RAM (MB). |
| `cuda_malloc_async` | Bool (true) | cudaMallocAsync torch allocator. **The fork TP backends force the native allocator regardless** — cudaMallocAsync corrupts TP graph replay and MP IPC pipes. Try `false` for intermittent OOM on non-fork paths. |

## Related

[Configuration](configuration.md) · [Usage](usage.md) · [Environment Variables](environment-variables.md) · [Troubleshooting](troubleshooting.md)
