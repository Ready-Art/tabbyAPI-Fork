# Scheduler and prompt cache (fork_generator.py)

`backends/exllamav2/fork_generator.py` is the serving core (~5000 lines).
Everything here runs on the scheduler thread; engine forwards fan out to the
MP workers.

## Contents
- [Class map](#class-map)
- [Job lifecycle](#job-lifecycle)
- [Batch scheduler](#batch-scheduler)
- [Prompt cache](#prompt-cache)
- [Reprocess gate](#reprocess-gate)
- [Stop matching / thought phase](#stop-matching)
- [Invariants / classic bugs](#invariants)

## Class map

| Symbol | Responsibility |
|--------|----------------|
| `ExLlamaV2ForkGeneratorAsync` | The generator: enqueue, scheduler, slots, decode rounds, finish/abort, LoRA MP load, VRAM watch, stats. |
| `ExLlamaV2ForkJobAsync` | One request: settings, prompt ids, streaming queue, result, metrics. |
| `_Slot` / `_BatchJobState` | Per-cache-row slot state (lineage, boundary, restored flags) / per-job batch bookkeeping. |
| `_ColdPromptStore` | RAM (+disk) lineage store: `match`/`put`/`consume`/`touch`/`make_room`/eviction, fingerprint, disk persist/index. |
| `_SplitPromptStore(_ColdPromptStore)` | V2 split store: SSD metadata + separate payload dir (RAID0 HDD), fsync'd index, `tier_all_to_disk`. |
| `_MPModelAdapter(Row)` / `_MPCacheProxy(Row)` | Present the TPProcessGroup as model/cache (whole-batch or one row) to engine drivers. |
| `_ThoughtPhaseGate` / `_StopStringMatcher` | Thought-aware stop-string matching (stop strings must not fire inside an open thought channel). |

Helpers: `_cache_fingerprint` (KV layout + LoRA salt + model key),
`_estimate_offload_bytes`, `_prefix_match_len`, `_pending_discard`,
`_tensor_census` / `_worker_vram_stats` (VRAM diagnostics), `_is_greedy`.

## Job lifecycle

1. `enqueue(job)` → reservations / concurrency caps (`try_reserve`).
2. `_batch_scheduler` picks jobs → `_choose_slot` (free slot or preempt/evict;
   `_clone_source` may clone a matching lineage into a free row).
3. `_admit_job`: `begin_row` → prompt-cache decision:
   - **hot reuse**: strict prefix extension of the slot's OWN lineage; trim to
     the common prefix; SWA coverage gate `max(0, clen - sw) >= window_beg`
     (ALL reuse/restore paths — scalar, batch, prediction); prefill only the
     new suffix.
   - **cold restore**: `_ColdPromptStore.match` → restore bundle (pack/restore
     workers), rewind to prompt boundary, prefill re-rendered/new tokens.
   - **miss**: full prefill (`_batched_prefill`, chunked, progress logged).
4. Decode: `_batch_decode_round` → engine `MTPMPBatchDriver` round (draft W,
   verify W+1, accept); `_consume_token` → stop matching / streaming;
   `_finish_slot` / `_finish` → metrics, lineage `put` (offload decision).
5. `_run_job_mp_mtp_impl` is the single-job MP MTP path (reuse gates, drafter
   seed floor, hybrid trim overshoot, offload).

## Batch scheduler

- `priority_queue` + `prompt_preempt`: `_pq_key/_pq_tag` order jobs; `_pq_held`
  holds jobs (penalties, reservations); preemption frees a slot for a higher
  priority job (free-slot invariant: never admit without a truly free row).
- VRAM admission: `_vram_admit_ok` / `_effective_free_vram_mib` /
  `_slot_kv_bytes_per_rank` — a slot costs KV bytes × ranks; B>1 scales.
- `_offload_slot` / `_offload_scalar_lineage`: evict idle lineages to host/disk
  (batched gather/scatter — per-page launches were the 6-22 s stall class).
- **Offload-before-invalidate (cross-tenant):** on a tenant-mismatch admission
  (`cached_salt`/`cached_lora` differs), tier the slot's lineage BEFORE clearing
  `cache_valid`/`cached_ids` — `_offload_slot` early-returns on `not cache_valid`,
  so invalidating first DISCARDS the evicted tenant's lineage and its next turn
  full re-prefills (the multi-tenant cache-miss bug, fixed a4465f0). The engine
  still holds the old pages then (`pool_set_identity` only sets pending tags; the
  bind happens at prefill). Pre-pack dedup (`cold_store.find_identical`, key ==
  `put`'s duplicate key incl. snap_wb) skips the D2H pack when the lineage is
  already cold-stored, so churn does not re-pack every eviction.
- Grammar/banned-string jobs run SOLO between batches.
- `_batch_decode_round_safe` wraps round failures (abort the row, not the batch).

## Prompt cache

- Lineage = per-layer K/V (+ recurrent/indexer state for hybrids) + window_beg
  + prompt boundary + drafter state; fingerprinted by `_cache_fingerprint`
  (per-rank KV layout, precision, LoRA id/salt, model key).
- Stores: RAM tier + disk tier (`prompt_cache_offload`, `prompt_cache_disk_persist`);
  V2 split store (`prompt_cache_v2_metadata_path` / `_data_path` / `_limit_mb`):
  metadata on SSD, payloads on the data dir; coldest eviction both tiers.
- `match` requires strict prefix + fingerprint + LoRA salt; `consume`/`touch`
  track usage; `put` estimates bytes (`_estimate_offload_bytes`) and makes room.
- Restore mechanics: ring rotation, quantized snapshot shapes (3-4 tensors),
  fp16 staging invalidation, drafter ring trim + aux_p0 = true prefill start.
- **Slots never share K/V** — cloning copies; cross-contamination is a bug.

## Reprocess gate

`_reprocess_gate(n_prompt, why, job)`: penalizes from-scratch re-prefills over
`reprocess_min_tokens` (abuse protection), capped by `max_reprocess_tokens`
(hard full-prefill cap; BeaverNet has its own). **Auxiliary passes
(`aux_pass=True` — reputation/bookkeeping/embeddings-style side calls) are
EXEMPT**: a false positive here holds/depriorizes the whole chat ("slow after
5-10 replies" class). Partial reuse / continuations are never gated.

## Stop matching

`_StopStringMatcher.feed(text, full)` with `_ThoughtPhaseGate`: stop strings
and bans apply to the ANSWER channel, not inside an open thought block;
`answer_start` marks the transition. UTF-8 emission: rstrip trailing U+FFFD
before `startswith(emitted)` checks (split multi-byte chars froze the stream
while tokens kept burning); final flush untrimmed.

## Invariants

- Every rewind/restore path needs the SWA full-window coverage check — the hot
  reuse gate was once the lone weaker check (copy/paste, late onset).
- Metrics: `Generate T/s` excludes queue/prefill; aux passes must not halve
  bookkept gen t/s (serialize vs the interactive stream).
- Lineage save latency shows up as QUEUE time, not gen t/s — diagnose the right
  metric before "fixing" decode.
- Scheduler-thread tensors mutated outside the loader's InferenceMode must be
  NORMAL tensors (allocated with `inference_mode(False)`), not inference
  tensors (inplace-update crash class).
- Duplicate paths (scalar vs batch, master vs worker) need the same fix on
  every side.

## Tasks touching these files

| Task | Start at |
|------|----------|
| "Slow after N replies" | reprocess gate aux exemptions, queue vs gen metrics, lineage save stalls |
| Copy/paste / stale context | coverage gates, drafter ring trim, restore shapes |
| Cache miss storms | fingerprint components, match strictness, eviction pressure |
| Preemption / admission bugs | _batch_scheduler free-slot invariant, VRAM math |
| Stop string fires in thought | _ThoughtPhaseGate phase tracking |
| Disk cache corruption | _SplitPromptStore index fsync, payload sizing |
