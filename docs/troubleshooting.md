# Troubleshooting

Common issues, VRAM diagnostics and the fork's opt-in debug tracing. Debug flags are off by default and cost nothing when disabled; enable them only while diagnosing. The complete `EXL2_*` reference lives in the [exllamav2-Fork docs](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/environment-variables.md); tabby-side knobs: [Environment Variables](environment-variables.md).

## Common issues

**`ImportError: DLL load failed while importing exllamav2_ext` (Windows)**
Check that the wheel matches your Python and CUDA versions and that you are inside a venv/conda environment. If those are correct, clear the torch extension cache — a mismatching `exllamav2_ext` build may be cached: find `torch_extensions` under `%LOCALAPPDATA%` (Windows) or `~/.cache/torch_extensions` (Linux), delete any `exllamav2_ext` folders in the Python subdirectories, and restart.

**A dependency fails to build on Windows**
Install Visual Studio Build Tools (C++ workload) and build the wheel locally; open an issue naming the package. Do not install Python from the Microsoft Store.

**Gibberish / corrupted output under sampling on the fork TP path**
The fork TP backends require PyTorch's **native** caching allocator — `cudaMallocAsync` corrupts whole-step CUDA-graph replay and breaks MP's IPC worker pipes. TabbyAPI forces `PYTORCH_CUDA_ALLOC_CONF=backend:native` for `sp`/`mp` even if preset; do not force `cudaMallocAsync` back on. If long-context output degrades between graph recaptures, lower `EXL2_TP_GRAPH_KV_ENVELOPE` (default 512 tokens).

**OOM on load or first prefill**
- Give the master GPU a slightly larger `gpu_split` share — a larger `chunk_size` deepens the SWA ring (`window + chunk`) per rank.
- Lower `cache_size` (per-row KV depth) and/or `max_batch_size` (KV + MTP shadow are allocated per slot).
- On 2-GPU splits with DFlash, set `draft_device: 1` — the master's doubled weight shard plus the drafter stack otherwise fills GPU0. A load-time `[dflash] WARNING` names the freest device.
- Use the VRAM levers: quantized KV, `head_weights`, drafter quantization, MoE offload — [KV & Weight Quantization](kv-and-quantization.md).
- MP requires an HB16 (fp16 head) quant; HB8/HB6 heads fail at load.

**Stream drops before the first token on long prefills**
A long prefill emits no tokens for many seconds; proxies/load balancers/clients may time out. `network.sse_ping_interval` (default 15 s) sends SSE comment pings to keep the stream alive; `0` disables. Applies to chat, completions, Kobold and model-load streams.

**MTP slower than plain decode**
Expected in two regimes: short context (per-round fixed costs dominate — a few hundred tokens) and SP sampled generation at high temperature (every deviation costs a rewind-and-recommit). MP uses probabilistic acceptance without that cost. Acceptance-dependent workloads vary — judge by total emitted tokens/s. [Speculative Decoding](drafting.md#the-mtp-protocol).

**EXL2.5 checkpoint fails to load or produces garbage**
The fork extension must be built from the `ReadyArt` branch and rebuilt after fork updates (a running server keeps the old extension until restarted). Hadamard/AWQ tensors cannot run on the legacy kernel — the loader aborts loudly. Use a fresh work dir per conversion; early EXL2.5 checkpoints (pre-final-format) should be re-converted. `EXL2_EXL25=0` only A/B-tests plain uniform tensors; it is not a fix for a broken checkpoint. [Configuration — EXL2.5](configuration.md#exl25-models).

**Requests rejected with 400 `full_reprocess_disabled`**
`model.max_reprocess_tokens` caps from-scratch prefills. Continuations and edits keep working — only brand-new prompts or full re-processes over the cap are rejected. Raise or disable the cap (0 = off) if the policy is too strict. [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md#priority-scheduler-opt-in-mp--mtp-multi-batch).

**429 + Retry-After**
Per-key rate/budget limits or auxiliary-service concurrency caps. Check `limits:` defaults and per-key overrides ([Web Frontend](web-frontend.md#per-key-abuse-limits-limits)).

**What OS / models are supported?**
Windows (single-GPU) and Linux (multi-GPU). Model statuses: [Model Support](model-support.md). Built and tested on RTX 3090 (sm86); other GPUs are untested.

## VRAM watch & census (opt-in)

- **`EXL2_VRAM_TRACE=1`** (default on): load-time `[vram]` component accounting.
- **`EXL2_VRAM_WATCH=1`**: periodic per-GPU VRAM accounting — every 100 multi-batch decode rounds and at each job admission (every 256 tokens single-job). Each snapshot reports device-wide usage per GPU, per-rank allocator allocated/reserved (distinguishes a true leak from allocator fragmentation), live TP graph keys, FlashInfer wrapper counts, drafter graph state and cold-store size. Use it to localize steady VRAM growth under load.
- **`EXL2_VRAM_CENSUS=1`** (with WATCH): a live-tensor census per snapshot — every CUDA storage on master and each rank, deduped by storage, grouped by (dtype, bytes) with a representative shape, plus `[census-delta]` lines for categories that changed. A leak shows up as a growing `x<count>` of same-sized storages; a grow-only buffer as growing storage bytes.
- **`EXL2_VRAM_REFS=1`** (with CENSUS): gc-referrer chains (`[census-refs]`) for the largest growing categories, naming the exact dict/module holding them. The gc walk costs ~1 s per snapshot — enable only while diagnosing.

## Prefill: transfer-bound vs stall-bound (`EXL2_PREFILL_TRACE`, default on)

Prefill on PCIe TP is collective-dominated, but **a large "coll" number is not proof of a bandwidth bottleneck**: a NCCL kernel's duration includes time spent spinning for peers to arrive, so rank imbalance and rendezvous stalls masquerade as collective time. Every rank prints two lines per chunk:

```
[prefill] <done>/<total> (<ms> ms/chunk; coll <ms> attn <ms> gemm+other <ms>)
[prefill-coll] rank <r> n=<calls> min <ms> max <ms> payload <MB> MB rate <GB/s> GB/s | ag:<ms>/<MB> rs:<ms>/<MB> ar_hidden:<ms>/<MB>
```

Read it as:

- **`rate` near the PCIe floor on every rank** → genuinely transfer-bound; a faster transport (P2P reduce-scatter/allgather) pays.
- **`rate` far below the floor**, or a large spread between ranks → wait, not wire. Fix the imbalance/stall; new transport kernels will not help. Compare per-rank lines to find which rank is late (`min`/`max` are the least/most-contended single calls in the chunk).
- **The per-kind split names the collective to attack:** `ag` allgather, `ag_pad` padded/uneven allgather, `rs` reduce-scatter, `ar_rs` its allreduce fallback, `ar_hidden` the row-parallel allreduce.

`payload` is per-rank bytes the calls operate on (local shard for an allgather, full partial for a reduce-scatter/all-reduce), not the raw ring wire volume — compare like with like across ranks.

## Debug tracing flags (opt-in)

| Flag | Effect |
|---|---|
| `EXL2_SCHED_DEBUG=1` | Effective priority-queue/preemption state at init (both gated by `max_batch > 1`), priority reorders, mid-prefill preemption admissions. |
| `EXL2_PROMPT_CACHE_DEBUG=1` | Every prompt-cache decision (`[pcache]`): branch (reuse/restore/cold/partial/reset) + KV/ring/snapshot bookkeeping (`start`, `window_beg`, `prompt_boundary`, `snap_seq`); flags skipped boundary restores. |
| `EXL2_OFFLOAD_DEBUG=1` | Cold-match decision detail (match/boundary/ring origins). |
| `EXL2_PROMPT_REUSE=0` | Isolation switch: forces a full reset + re-prefill every turn, bypassing hot reuse/boundary restore/partial/cold restore. A/B tool to determine whether multi-turn degeneration lives in the reuse path. |
| `EXL2_MTP_COST_TRACE=1` | MTP round-cost decomposition. |
| `EXL2_EAGLE_VERIFY=1`, `EXL2_EAGLE_DEBUG_TOKENS=1`, `EXL2_EAGLE_TORCH_ATTN=1`, `EXL2_EAGLE_HEAD_CHECK=1` | EAGLE diagnostics — [Drafting](drafting.md#eagle). |
| `TABBY_LOG_LEVEL=DEBUG` | Per-request "Received/Finished" lines (chat, completions, Kobold, embeddings, rerank) that are DEBUG-level by default. |
| `logging.log_file` | Tee all console output (incl. TP worker tracebacks and native CUDA/NCCL crash messages) to a plain-text file — [Server Options](server-options.md#logging-logging). |

Dev-level tensor/plan dumps (`EXL2_TP_DEBUG`, `EXL2_TP_DUMP`, `EXL2_TRACE_X`, `EXL2_ATTN_DBG`, `EXL2_MLP_DUMP`, `EXL2_L0_POST`, `EXL2_MOE_DBG`, `EXL2_P2P_DEBUG`, `EXL2_TP_GRAPH_DEBUG`) exist for fork development; see the canonical env table.

## Where to ask

Open an issue on [tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork/issues) (API integration) or [exllamav2-Fork](https://github.com/Ready-Art/exllamav2-Fork/issues) (kernels/drivers) against the `ReadyArt` branch — describe the issue in detail, with config, launch command and the relevant log lines. Upstream TabbyAPI's [Discord](https://discord.gg/sYQxnuD7Fj) is also a place to ask questions; please be nice.

## Related

[Installation](installation.md) · [Configuration](configuration.md) · [Environment Variables](environment-variables.md) · [KV & Weight Quantization](kv-and-quantization.md)
