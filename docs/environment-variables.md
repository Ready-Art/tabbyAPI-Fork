# Environment Variables

Fork features are exposed as `EXL2_*` environment variables; many `config.yml` keys map onto them. **The complete `EXL2_*` table — every knob across both forks, with code defaults — is canonical in the exllamav2 fork:**
[Ready-Art/exllamav2-Fork · docs/environment-variables.md](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/environment-variables.md).
This page covers the mapping rule, the tabby-side knobs and the most-used fork knobs.

## The mapping rule

- Config fields that map to an env var **default to `None` (unset)**. The mapping only writes an env var for a key **explicitly present** in config.yml — an explicit config value wins over a launch-time env var (*explicit-set-wins*).
- **When the config key is absent, the env var survives** — launch-time `EXL2_*` settings apply unchanged.

Set a knob in either place, not both; if both are set, the explicit config value wins. Example: `EXL2_KV=int8 python main.py` works without touching config.yml; adding `kv_cache: fp16` to config later overrides it. Full rule and examples: [Configuration](configuration.md#config--environment-mapping-rule).

**Allocator exception:** the fork TP backends (`sp`/`mp`) force `PYTORCH_CUDA_ALLOC_CONF=backend:native` regardless of presets — `cudaMallocAsync` corrupts TP CUDA-graph replay and MP IPC pipes. No action needed; do not force it back on.

## Tabby-side knobs (scheduler, prompt cache, diagnostics)

Set by tabbyAPI or read from the launch environment; defaults below.

### Scheduler / admission

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_MAX_REPROCESS_TOKENS` | config `max_reprocess_tokens` (0 = off) | Hard full-prefill cap override — over-cap from-scratch prefills get 400 `full_reprocess_disabled`. |
| `EXL2_ADMIT_VRAM_HEADROOM_MB` | 1500 | Batch-admission VRAM headroom gate; 0 disables. |
| `EXL2_OFFLOAD_RAM_MARGIN_MB` | 8192 | MemAvailable margin required before a prompt-cache offload. |
| `EXL2_PREFILL_DECODE_INTERLEAVE` | 0 | Legacy opt-in: >0 runs a decode round every N prefill tokens (starves active jobs); 0 = consolidated prefill phase. |
| `EXL2_SCHED_DEBUG` | 0 | Effective scheduler state, priority reorders, preemption admissions. |

### Batch / cloning

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_BATCH_KV_CLONE` | 1 | Cross-slot KV cloning; 0 disables. |
| `EXL2_BATCH_CLONE_MIN` | 512 | Min shared prefix for clone / partial / cold match. |
| `EXL2_BATCH_DRAFT_PERROW` | 0 | A/B: per-row batch draft FlashInfer wrappers. |
| `EXL2_BATCH_DRAFT_XCHECK` | 0 | Debug: batch vs scalar/target draft cross-check every 25 rounds. |
| `EXL2_BATCH_THINK_DBG` | 0 | Debug: batch think-channel state dumps. |

### Prompt cache tiers

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_PROMPT_REUSE` | 1 | 0 forces a full reset + re-prefill every turn (A/B isolation). |
| `EXL2_PROMPT_OFFLOAD` | 1 | 0 kills BOTH cold tiers (RAM + disk) and the V2 store. |
| `EXL2_PROMPT_DISK` | 1 | 0 kills the disk tier only. |
| `EXL2_PROMPT_DISK_PATH` | config `prompt_cache_disk_path` | Disk-tier directory override. |
| `EXL2_PROMPT_DISK_LIMIT_MB` | config `prompt_cache_disk_limit_mb` | Disk-tier hard cap override. |
| `EXL2_PROMPT_DISK_PERSIST` | config `prompt_cache_disk_persist` (default 1) | Disk tier survives restarts (shutdown flush + index restore; invalidated on model/setting change). 0 = ephemeral wipe. |
| `EXL2_PROMPT_RAM_LIMIT_MB` | config `prompt_cache_ram_limit_mb` | RAM-tier cap override (0 ⇒ VRAM+DISK). |
| `EXL2_PROMPT_V2` | 1 | 0 kills the V2 split store (falls back to the first system's tiers). |
| `EXL2_PROMPT_V2_META_PATH` | config `prompt_cache_v2_metadata_path` | V2 SSD/NVMe metadata-directory override. |
| `EXL2_PROMPT_V2_DATA_PATH` | config `prompt_cache_v2_data_path` | V2 HDD data-directory override. |
| `EXL2_PROMPT_V2_LIMIT_MB` | config `prompt_cache_v2_limit_mb` | V2 data-volume hard cap override. |
| `EXL2_PROMPT_CACHE_DEBUG` | 0 | Every prompt-cache decision (`[pcache]` branch + bookkeeping). |
| `EXL2_OFFLOAD_DEBUG` | 0 | Cold-match decision detail (match/boundary/ring origins). |

### VRAM accounting / debug dumps (diagnostics only)

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_VRAM_TRACE` | 1 | Load-time `[vram]` component accounting. |
| `EXL2_VRAM_WATCH` | 0 | Periodic per-device VRAM + graph/wrapper/cold-store accounting. |
| `EXL2_VRAM_CENSUS` | 0 | Live-tensor census with deltas (with VRAM_WATCH). |
| `EXL2_VRAM_REFS` | 0 | Reference chains for census deltas. |
| `EXL2_MTP_COST_TRACE` | 0 | MTP round-cost decomposition. |
| `EXL2_TP_DEBUG`, `EXL2_TP_DUMP`, `EXL2_TRACE_X`, `EXL2_ATTN_DBG`, `EXL2_MLP_DUMP`, `EXL2_L0_POST`, `EXL2_MOE_DBG`, `EXL2_P2P_DEBUG`, `EXL2_TP_GRAPH_DEBUG` | unset | Dev tensor/plan dumps + assertions (set to a path or `sd`). |

Usage: [Troubleshooting](troubleshooting.md).

## Most-used fork knobs (quick reference)

The full tables — TP collectives, MTP drafting, sparse head, attention/FlashInfer/KV, prefill — are in the [canonical env reference](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/environment-variables.md). The knobs users touch most:

| Variable | Default | Purpose |
|---|---|---|
| `NCCL_P2P_LEVEL` | (NCCL default) | PCIe P2P scope for the tested launch (`PXB`); value depends on topology. Not an `EXL2_*` knob — NCCL's own. |
| `EXL2_TP_P2P` | 1 | In-graph PCIe P2P kernels for small MP decode collectives; 0 = pure NCCL (works, lower throughput). |
| `EXL2_TP_GRAPHS` | via tabby `tp_graphs` (true) | Whole-step TP CUDA graphs. |
| `EXL2_TP_GRAPH_KV_ENVELOPE` | 512 | Graph-replay KV envelope (tokens); steps outside it recapture. |
| `EXL2_TP_SEQPAR` | 1 (**Muse-Glimmer: 0**) | Sequence-parallel prefill; 0 = replicated prefill. Default off on Muse; `=1` opts back in. |
| `EXL2_MTP_DRAFT_GRAPH` | via tabby `mtp_draft_graph` (true) | Whole-window drafter CUDA graph. |
| `EXL2_MTP_TP` | via tabby `mtp_tp` (true) | TP-sharded drafter vocab head (MP). |
| `EXL2_MTP_DIST_XATTN` | 1 | Distributed drafter cross-attn (local KV shard + NCCL partials); 0 = IPC peer-read. |
| `EXL2_MTP_WEIGHTS` | fp16 (tabby `mtp_weights`) | Drafter weight precision: fp16/int8/q6/int4. |
| `EXL2_MTP_INT8_KV` | 0 (tabby `mtp_int8_kv`) | INT8-primary gathered shadow / built-in own-KV. |
| `EXL2_EAGLE_KV[_K/_V]` | unset (tabby `mtp_kv_cache[_k/_v]`) | EAGLE own-KV precision per side. |
| `EXL2_SPARSE_DRAFT_HEAD` | 0 (tabby `sparse_draft_head`) | Sparse vocab-subset size for the draft head. |
| `EXL2_SPARSE_WEIGHTS` | follow `EXL2_MTP_WEIGHTS` (tabby `sparse_weights`) | Sparse-head subset precision, independent. |
| `EXL2_KV` / `EXL2_KV_K` / `EXL2_KV_V` | unset (tabby `kv_cache[_k/_v]`) | Full-attention KV precision: fp16/int8/q6/int4. |
| `EXL2_KV_SWA[_K/_V]` | unset (tabby `swa_kv_cache[_k/_v]`) | Sliding-window ring precision (default fp16). |
| `EXL2_KV_INT8` | 0 (tabby `kv_cache_int8`) | Legacy INT8-primary target KV alias. |
| `EXL2_HEAD_WEIGHTS` | fp16 (tabby `head_weights`) | lm_head weight precision (HB16): fp16/int8/q6/int4. |
| `EXL2_REQUANT_WEIGHTS` / `EXL2_REQUANT_MAP` | off / unset (tabby `requant_weights` / `requant_map`) | Per-layer EXL2.5 requantization (never-upcast guard). |
| `EXL2_MOE_OFFLOAD` | 0 (tabby `moe_offload_experts`) | Last-N-experts pinned-host offload (`none`/N/`all`). |
| `EXL2_MOE_TP_SHARD` | 0 | MoE expert TP sharding — experimental, opt-in. |
| `EXL2_KV_POOL` / `EXL2_KV_POOL_IDLE` | 0 / 2 (tabby `unified_kv_cache`) | Unified paged KV pool (MP-only) + idle lineages per rank. |
| `EXL2_EXL25` | 1 | A/B kill switch for plain-uniform EXL2.5 tensors only (not had/awq). |
| `EXL2_PREFILL_TRACE` | 1 | Per-chunk `[prefill]` coll/attn/gemm trace — [Troubleshooting](troubleshooting.md#prefill-transfer-bound-vs-stall-bound-exl2_prefill_trace-default-on). |
| `EXL2_NGRAM_MODE` / `EXL2_NGRAM_HYBRID_MB` | disk / 1024 (tabby `ngram_mode` / `ngram_hybrid_mb`) | Engram n-gram table storage. |

## TabbyAPI's own variables

| Variable | Purpose |
|---|---|
| `TABBY_LOG_LEVEL` | Console log level; `DEBUG` restores per-request Received/Finished lines. |
| `PYTORCH_CUDA_ALLOC_CONF` | Forced to `backend:native` on fork TP backends (see above). |
| `TORCH_CUDA_ARCH_LIST` | Build-time: target GPU arch for the fork's CUDA extension (`8.6` = RTX 3090). |

## Related

[Configuration](configuration.md) · [Server Options](server-options.md) · [Troubleshooting](troubleshooting.md) · [Canonical EXL2_* table](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/environment-variables.md)
