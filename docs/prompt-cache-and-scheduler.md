# Prompt Cache & Scheduler

How the fork keeps conversations warm and shared-API serving fair: multi-batch slots with an append-only prompt cache, cross-slot cloning, cold tiers (host RAM → disk → a split SSD/HDD store), and a priority scheduler with preemption and abuse guards. All of it lives on the **MP + MTP** path; the cold tiers and scheduler are opt-in.

## Multi-batch (experimental, MP + MTP)

`model.max_batch_size` is honored as an experimental multi-batch opt-in on `mp` + MTP (default 1; `sp` and mp-without-MTP force 1). Validated under concurrent load at `max_batch_size: 4` — mixed context lengths, greedy and sampled, shared-prefix cloning, per-slot continuations.

```yml
model:
  tensor_parallel_backend: mp
  max_batch_size: 4          # experimental; VRAM scales per concurrent slot
  cache_size: 32768          # per-slot depth; reduce for more slots / fewer GPUs
draft_model:
  draft_mode: mtp            # multi-batch requires MTP
```

How it works:

- Each concurrent job owns one **cache row (slot)**. Verify rounds are batched CUDA graphs (`(B, W+1)` rows, one graph per batch size) with per-row acceptance, rewind and sampling — every emitted token still comes from the target's verified logits. Each scheduler step drains every active row's decided tokens, so rounds run at the full active batch size instead of desynchronizing into solo rounds.
- **Per-slot append-only prompt caching:** a continuation reuses a slot's K/V when its prompt strictly extends that slot's own history, restores its prompt-boundary ring snapshot, or shares a long prefix with it (edited/regenerated turns rewind to the divergence point — a position truncation, no copies); otherwise the row resets. Only the edited/new tail prefills. Edits deep inside the SWA ring's overwritten history still re-prefill from the divergence point (the ring cannot rewind below its fill).
- **Shared-prefix cloning:** a new job sharing a long prefix with another slot's lineage (same system prompt / few-shot / document, or a continuation whose own slot is busy) copies that slot's committed K/V instead of re-prefilling. Copies, never aliases — slots cannot cross-contaminate. Logged as `MP MTP prompt cache clone (slot r <- slot i): reusing N shared-prefix tokens`. `EXL2_BATCH_KV_CLONE=0` disables; `EXL2_BATCH_CLONE_MIN` (default 512) sets the minimum prefix worth cloning.
- The **sparse draft head** and the **whole-window draft CUDA graph** both work on the batch path.
- **Logprobs** work on the batch path: per emitted token, the top-k of the exact distribution it was decided from (accepted draft → target probs at that verify row; rejection bonus → residual distribution; full-accept bonus → last verify row). Reasoning-budget-forced tokens carry no sampling distribution and are skipped. Requests without logprobs pay zero extra compute.
- **Consolidated prefill phase:** queued prompts are admitted back-to-back (serialized per slot, full chunks, no decode rounds between admissions); prompts arriving mid-phase join it. Active decode jobs pause for the phase and resume at full speed when it ends — one bounded pause instead of a per-chunk trickle. The legacy per-chunk decode interleave is opt-in via `EXL2_PREFILL_DECODE_INTERLEAVE` (a decode round every N prefill tokens); it starves active jobs and is not the default.
- Requests with sampling **filters or banned strings** are not MTP-eligible: they wait for the active batch to drain, then run solo on their own row. (Proactive `ban_regex`/`ban_slop` masks DO ride MTP — [Sampling](sampling.md).)
- Generation is capped so the verify window fits the cache depth (`max_seq_len − prompt − draft window`); a logged `capping max_new_tokens` line means the request asked for more tokens than the remaining cache could hold.
- Judge batching speed by **total** tokens/s across streams — per-stream rates divide that by the number of active jobs. Acceptance-dependent.

**VRAM per slot:** the KV cache and MTP K/V shadow are allocated per slot (~5 GB/slot at 160k context for Gemma-4-31B on 4 GPUs, ~1.2 GB/slot at 32k). On 24 GB cards, `max_batch_size: 4` fits with `cache_size: 32768` on 4 GPUs (master ~18.5 GB including the draft graph's GPU embed table). **On 2 GPUs each rank holds twice the KV heads** — halve the per-slot budget again (`cache_size: 8192–16384` for batch 4) and/or use a lower-bpw quant (6.0 bpw weights alone are ~11.7 GB/rank on 2 GPUs; 4 bpw is the realistic 2-GPU choice).

**Exact-match reuse:** an exact-match prompt (new prompt equals the cached lineage, e.g. a trimmed or re-sent history) is supported on every reuse path — the last token is re-prefilled as an idempotent K/V rewrite to obtain fresh base logits, and the rewind lands at the actual prefill start position. If the rewrite position falls below the SWA ring origin, the row falls back to a full reset + re-prefill.

## Prompt-cache RAM offload (experimental)

Opt-in tiering of idle lineages to host RAM, so the VRAM context budget is not a hard cap on how many conversations stay cached — useful when sharing the API. Works on single-job and multi-batch MP + MTP, including the built-in Qwen3.5/Qwen3.8 drafter (its own-KV row and the hybrid GDN recurrent state travel with the lineage; hybrid lineages restore at their full committed position or rewind to the prompt-boundary GDN snapshot — prompts diverging inside the cached prompt reset and re-prefill). **DFlash is not supported** (it keeps its own draft K/V); the option is ignored there.

```yml
model:
  prompt_cache_offload: true        # opt-in (default false)
  prompt_cache_ram_limit_mb: 16384  # host-RAM cap for cold lineages (default 8192)
```

- The VRAM tier is the `max_batch_size` preallocated rows (**hot** lineages). When a new job needs a row whose idle lineage is not reused, that lineage is copied to a host-RAM **cold store** instead of discarded (oldest/least-used first). A later matching request restores its K/V + MTP shadow in milliseconds (`MP MTP prompt cache cold restore …`) instead of re-prefilling. Each rank keeps its own K/V slice in its own process; nothing large crosses the process pipe.
- **Thought-stripped / re-rendered continuations:** a continuation whose client re-rendered the assistant turn restores the prompt-boundary ring snapshot and rewinds to it — only the re-rendered tail re-prefills, even after a long generation shifted the SWA ring past the original boundary (`cold restore + boundary rewind`).
- `cache_size` remains the **per-row VRAM depth**. RAM extends the *number* of cached conversations, not a single conversation's attendable depth — full-attention layers need their whole K/V prefix resident in VRAM during attention. The GPU allocation never grows; offload/restore only copy into preallocated buffers, so the cache system **cannot OOM VRAM**.
- **The RAM cap is global — whole server, not per GPU.** One cold store in the parent process sums every rank's stored slice per lineage (master K/V + worker slices + detached ring snapshots + MTP shadow). Before each offload, the oldest/least-used entries are evicted until the new one fits; an entry larger than the whole cap is skipped. Per-process RSS is larger than `cap / num_gpus` because each process also holds uncapped working buffers (hot-row ring snapshots, pack staging, CUDA context, the master's drafter host embedding copy).
- **Sizing:** a Gemma-4-31B lineage at `chunk_size: 2048` costs roughly 3–3.5 GB *globally* (the fixed-size SWA ring snapshot + ring K/V dominate, largely independent of conversation length) — 16384 MB holds ~4–5 cold lineages server-wide.
- **Failure-soft:** a failed restore drops the entry and re-prefills; a failed host allocation skips the offload. A job never fails because of the offload system. `EXL2_PROMPT_OFFLOAD=0` kills both cold tiers; `EXL2_OFFLOAD_DEBUG=1` logs cold-match decisions. `EXL2_OFFLOAD_RAM_MARGIN_MB` (default 8192) is the MemAvailable margin required before an offload.

**Duplicate-lineage suppression (both cold tiers):** an offload whose lineage is identical to one already stored — same token ids, LoRA identity, committed position, ring origin, prompt boundary and boundary snapshot — is skipped (`[prompt-offload] duplicate lineage skipped ...`), the new bundle is freed and the existing entry's LRU clock refreshed. Greedy retries and identical concurrent prompts never burn 2× RAM/disk, and a duplicate never evicts a cold entry. A same prompt with a *different* generation is a distinct lineage and is kept.

## Prompt-cache DISK tier (experimental)

An NVMe/SSD tier under the RAM cold store, in a **user-configured directory**. Two modes:

- **VRAM + DISK:** `prompt_cache_disk_path` set, `prompt_cache_offload: false` (or `EXL2_PROMPT_RAM_LIMIT_MB=0`). Evicted VRAM lineages go straight to disk.
- **VRAM + RAM + DISK:** both enabled. RAM-cap evictions tier the coldest RAM lineage to disk; disk-cap evictions delete files.

```yml
model:
  prompt_cache_offload: true            # RAM tier (false for VRAM+DISK)
  prompt_cache_ram_limit_mb: 16384
  prompt_cache_disk_path: /mnt/nvme/tabby-pcache   # user-chosen directory
  prompt_cache_disk_limit_mb: 102400    # hard disk cap (default 100 GB)
  prompt_cache_disk_persist: true       # survive restarts (default); false = ephemeral
```

- **Per-rank shard files, parallel I/O:** one file set per lineage — `<eid>.r<dev>.pt` per rank (that rank's K/V slice + detached ring/GDN snapshots), `<eid>.m.pt` (master slice + MTP shadow + built-in drafter row), plus a tiny `<eid>.meta.json` + `<eid>.ids` index. Every rank writes/reads its OWN files concurrently; the KV never crosses the process pipes; restores read all shards in parallel.
- **Index-only identification:** matching uses only the in-RAM index (token ids + metadata) — multi-GB payloads are never read to decide whether a prompt matches.
- **Same LRU semantics as RAM** (oldest `last_used`, then fewest hits); the hard byte cap is enforced before every write; an entry larger than the cap is skipped.
- **Persistent across restarts (default):** at shutdown the ENTIRE live prompt cache (every valid VRAM row + the RAM tier) is flushed to disk within the cap; at startup the index is rebuilt from the previous session's files. A lineage is invalidated ONLY by a **model change** or a **setting change that alters the K/V meaning** (KV precisions/groups, geometry, rope scale/alpha, chunk size, TP layout/world size, drafter identity/precision) — captured in a per-lineage cache fingerprint. Corrupt/orphaned files are cleaned at init; foreign files untouched. `prompt_cache_disk_persist: false` (or `EXL2_PROMPT_DISK_PERSIST=0`) restores ephemeral wipe-at-init.
- Failure-soft like the RAM tier (subject to `max_reprocess_tokens`, which polices full re-prefills). Env overrides: `EXL2_PROMPT_DISK_PATH`, `EXL2_PROMPT_DISK_LIMIT_MB`, `EXL2_PROMPT_RAM_LIMIT_MB`; kill switch `EXL2_PROMPT_DISK=0`. DFlash not supported.

## Prompt-cache V2 split store (experimental)

A second, optional system for machines with a fast SSD/NVMe **and** a separate high-bandwidth, low-IOPS bulk volume (e.g. a **RAID0 HDD array**). When enabled it **disables the first system entirely** (RAM tier + disk tier). **No prompt cache is stored in RAM** — only the tiny lookup index is held in memory while serving.

```yml
model:
  prompt_cache_v2_metadata_path: /mnt/nvme/tabby-pcache-meta   # SSD/NVMe: lookup index
  prompt_cache_v2_data_path: /mnt/raid0/tabby-pcache           # HDD array: K/V payloads
  prompt_cache_v2_limit_mb: 512000        # hard data cap (default 500 GB)
```

- **Split I/O patterns:** the METADATA path holds one consolidated `index.json` plus one tiny raw-int64 `<eid>.ids` file per lineage — small high-IOPS reads/writes, cheap on flash. The DATA path holds only the multi-GB K/V payloads (one large shard per rank per lineage), written/read **sequentially with all ranks in parallel** — the pattern a RAID0 HDD array is fast at; no small random writes ever touch the array.
- **Fast lookup without payload reads:** matching reads only the in-RAM index (token ids + pos/wb/boundary/snapshot origin/adapter id/salt), rebuilt from SSD metadata at startup. HDD payloads are read only when a lineage actually restores.
- **No RAM tier:** offloaded lineages are written straight to the data volume and host copies freed immediately (transient H2D/D2H staging is inherent, never a persistent cache).
- **Survives restarts AND reboots:** payload shards fsynced after write; SSD index replaced atomically (tmp + rename + fsync). Shutdown flushes the entire live VRAM cache within the cap; startup restores the index and validates every lineage's shard files (presence + recorded sizes). A torn write degrades to a dropped lineage (re-prefill), never a failed job.
- **Cleared only on model change** or a K/V-meaning setting change (same fingerprint as the first system). Restart/reboot alone never clears it.
- **Same LRU + duplicate suppression**; per-tenant `cache_salt` and LoRA isolation apply unchanged. Env: `EXL2_PROMPT_V2_META_PATH`, `EXL2_PROMPT_V2_DATA_PATH`, `EXL2_PROMPT_V2_LIMIT_MB`; kill switch `EXL2_PROMPT_V2=0` (falls back to the first system's tiers); `EXL2_PROMPT_OFFLOAD=0` kills both systems. DFlash not supported. The web console shows the HDD-store fill when V2 is active.

## Priority scheduler (opt-in, MP + MTP multi-batch)

`model.priority_queue: true` enables shortest-prompt-first admission with a small micro-batch window so short requests are not stuck behind multi-second long prefills. Requires `max_batch_size > 1`.

| Key | Default | Effect |
|---|---|---|
| `batch_window_ms` | 50 | Idle batch waits this long for more arrivals (0 = pure shortest-first). |
| `batch_window_max_tokens` | 4096 | Prompts at/below this length are "short". |
| `priority_max_wait_ms` | 30000 | Starvation guard — aged prompts promote ahead of shorter ones. |

**Reprocess-abuse penalty** (active with `priority_queue`): long prompts (`reprocess_min_tokens`, default 8192) that FULLY re-prefill from scratch are tracked by prompt fingerprint — a **256-token prefix hash only**, so a growing conversation and edited variants of the same document count together across turns; new documents with a different prefix do not; no API-key tracking. Re-rendered last replies take the partial-reuse/restore paths and never count; in paged pool mode a full re-prefill sharing a long common prefix with the slot's lineage is likewise exempt (a tail re-render diverging below the prompt boundary is not cache-dodging). Only near-from-scratch re-prefills strike. After `reprocess_strikes` (2) within `reprocess_window_s` (300 s), repeats rank last and are held `reprocess_hold_ms` (5 s); `reprocess_max_wait_ms` (120 s) bounds starvation. Each new full re-prefill refreshes the window, so the penalty persists while the abuse continues. Flagged arrivals log `reprocess abuser flagged`; strikes log `reprocess strike N`.

**Mid-prefill preemption** — `priority_preempt` (alias `prompt_preempt`; **default off, opt-in**): admits newly arrived single-chunk short jobs between the chunks of a long prefill, so shorts decode while the long prompt is still prefilling. A slot is free only when it holds no job, so a nested admission can never reset the prefilling row. Also works on the hybrid Qwen3.8-27B backbone with built-in MTP (per-row GDN staging). Without it, shorts still go ahead of PENDING long prompts.

**Hard full-prefill cap** — `model.max_reprocess_tokens` (default 0 = off; env `EXL2_MAX_REPROCESS_TOKENS`): ANY prompt longer than the cap that would prefill from scratch — a brand-new prompt or a full re-process of cached context — is rejected with **HTTP 400** (OpenAI error shape, code `full_reprocess_disabled`) before any prefill runs, on both the scalar and multi-batch prompt-cache paths. **Partial re-processing is never gated:** conversations may grow naturally past the cap through continuations, boundary restores, shared-prefix rewinds, clones and cold restores, so edits to recent history keep working. A rejected request leaves the cached lineage intact — an identical retry is rejected again, a corrected continuation still reuses the cache. The rejection is fully isolated: it does not recreate the generator, cancel other jobs, or touch any slot's lineage / the cold store. Streaming requests receive the error as an SSE chunk followed by `[DONE]`. BeaverNet-routed requests can carry their own cap (`beavernet.max_reprocess_tokens`).

## Per-tenant isolation (`cache_salt`)

Multi-tenant serving must not let one tenant probe another's cached prompts: a cached prefix prefills far faster (lower TTFT), so sharing K/V across tenants leaks a timing side-channel. Send a per-request **`cache_salt`** string (vLLM-compatible body field on OAI chat/completion and Kobold endpoints) to namespace the prompt cache:

- Requests share cached K/V — hot-slot reuse, cross-slot clone, cold RAM/disk restore (including hybrid GDN state) — **only** with the same effective salt. A different salt never matches: the request full-prefills, so its TTFT is independent of any other tenant's cache state. Same salt = same tenant; users within a tenant still share prefixes normally.
- **Effective salt resolution:** an explicit `cache_salt` wins; when absent it **defaults to the authenticated API key (hashed)** — each key isolates automatically. Users who share a key can isolate with distinct explicit salts. With auth disabled the default is the shared namespace `""` (single-tenant deployments unchanged).
- The key is **hashed** (sha256, 128-bit prefix) before use — the raw secret is never persisted into cache metadata, disk index files or logs. The salt travels with the lineage identity (alongside LoRA id) through the reuse/clone/restore guards and cold-store match/dedup keys; it is master-side metadata, so per-rank K/V shards and worker code are unchanged.
- **Cross-tenant eviction tiers, never drops:** when a different tenant takes an idle slot, the previous tenant's lineage is offloaded to the cold store *before* the slot is invalidated, so its next turn cold-restores (RAM/disk) instead of full re-prefilling. A pre-pack dedup skips the D2H pack when that exact lineage is already stored, so frequent tenant churn does not re-pack it on every eviction.
- **BeaverNet remote tenants isolate individually:** the built-in agent authenticates every remote request with one local key; a per-remote-tenant token (derived from the forwarded remote credential) is mixed into the salt, so remote tenants share neither each other's cache nor the local key's. See [Sharing](sharing.md).

## Related

[Configuration](configuration.md) · [Speculative Decoding](drafting.md) · [KV & Weight Quantization](kv-and-quantization.md) · [Server Options](server-options.md) · [Environment Variables](environment-variables.md)
