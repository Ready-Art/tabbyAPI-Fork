# Speculative Decoding (Drafting)

The fork supports four drafter families on the TP paths: **MTP** (Gemma-4 assistant + built-in Qwen modules), **DFlash/DFlash2** (block diffusion), and **EAGLE** (Mistral-native). All of them share one correctness contract: **every emitted token comes from the target's verified logits — the output distribution is exactly target-autoregressive.** Quantization and draft tricks can move the *acceptance rate* (and thus speed), never the output distribution.

Configure drafters under `draft_model:` in config.yml ([Server Options — draft table](server-options.md#draft-model-draft_model)). VRAM note: drafting always adds VRAM — the drafter weights, its KV (own or gathered shadow), and optionally a GPU embedding table for the draft graph.

## The MTP protocol

Multi-token prediction drafts a window of `draft_num_tokens` (W) tokens, then the target verifies all W+1 positions in one batched forward:

- **Greedy:** accepted draft tokens are emitted directly; the first mismatch is replaced by the target's argmax and the window rewinds.
- **Sampled (MP):** probabilistic speculative acceptance — accepted drafts keep the correct target probability, deviations resample from the target's residual distribution. No rewind-and-recommit cost. Exotic sampler modifiers fall back to the exact full-distribution path.
- **Sampled (SP):** every sampled deviation from the draft forces a cache rewind + recommit. Corruption-free, but it costs throughput: at temperature 1.0 expect MTP at or below plain decode speed at short context. MTP pays off most on greedy / low-temperature requests.
- **Acceptance-dependence:** speed scales with how many drafted tokens the target accepts. Predictable content, structured prompts and low temperature run faster; diverse prose runs slower. Judge MTP by **total emitted tokens/s**, not base decode speed.
- **Short-context caveat:** at a few hundred tokens of context, MP MTP greedy can run slower than plain MP decode — the per-round fixed costs (worker-pipe K/V gather/rewind, hd512 verify-window attention) dominate when there is little context to amortize them over. This is fork-inherent, not API overhead.
- **Token healing** works on both SP and MP. **Grammar / JSON-schema filters and banned strings work on the MP + MTP path** — the mask applies to the target's verified logits ([Reasoning & Tool Calling](reasoning-and-tools.md#structured-output), [Sampling](sampling.md)).
- The **append-only prompt cache** applies: continuations reuse live K/V; divergent prompts re-prefill ([Prompt Cache & Scheduler](prompt-cache-and-scheduler.md)).

### Gemma-4 assistant setup

The [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant) drafter cross-attends to the target's K/V — no draft cache, no draft prefill — and runs on a single device even when the target is TP.

```bash
hf download google/gemma-4-31B-it-assistant --local-dir models/gemma-4-31B-it-assistant
```

```yml
draft_model:
  draft_mode: mtp
  draft_model_name: gemma-4-31B-it-assistant
  draft_num_tokens: 3           # verify window width (good default for prose)
  draft_device: 0
```

Works on `sp` and `mp`. Launch recipe and target-side config: [Configuration](configuration.md#recommended-launch).

## Draft CUDA graphs

`draft_model.mtp_draft_graph: true` (**default on**, sets `EXL2_MTP_DRAFT_GRAPH`) captures the **whole draft window** into one CUDA graph: the drafter blocks plus a GPU-resident embedding table (**+2.7 GB on the draft device**), with draft steps chained entirely on-device (no per-step host round trips). Covers **scalar B=1 as well as batch**. With distributed cross-attention (the default) the graphed attention reads each rank's **native** target-KV shard — kvq split-KV for the full layer, a graph-mode FlashInfer wrap for the SWA ring — so it works with **fp16 and quantized KV alike, no gathered shadow**. (The older shadow-based path graphs FlashInfer paged-decode over persistent MTP K/V shadows planned per round outside the graph.) Eager drafting remains the fallback and is used automatically if capture fails. Windows-only limitation: no draft graphs (MTP runs eagerly).

TP decode/verify steps are graphed separately via `model.tp_graphs: true` (`EXL2_TP_GRAPHS`). A captured graph is valid within a KV-length window of its capture point; beyond it the step recaptures at the current length (graphs stay enabled). `EXL2_TP_GRAPH_KV_ENVELOPE` sets that window in tokens (default **512**). Raise it to reduce recapture frequency on workloads you have verified coherent at a wider window; lower it if long-context output degrades between recaptures.

## Distributed MTP head + cross-attention (default ON)

- **`draft_model.mtp_tp: true`** (default on, sets `EXL2_MTP_TP`, MP only) shards the drafter's full vocab head across the TP ranks instead of keeping a full lm_head copy on the master GPU (~0.8 GB reclaimed for the Gemma-4 assistant, ~3.6 GB for the Qwen3.8 built-in). The hot draft path keeps the sparse subset on the master (speed unchanged); rare full-head uses (sparse-head probe / rebuild / fallback) fan out via the worker collective, eager outside the draft graph.
- **Distributed drafter cross-attention** (`EXL2_MTP_DIST_XATTN`, **default 1**): each rank attends its LOCAL target-KV shard and NCCL combines tiny head-partitioned partials on a dedicated draft process group, instead of reading peer KV over P2P — much faster at long context than the peer-read path. `=0` restores the IPC peer-read path.

## Drafter weight + KV quantization

All opt-in, default fp16; custom CUDA GEMV kernels (no Triton). Speculative acceptance keeps the output distribution exact — only the acceptance rate can move, so A/B coarser precisions on your workload.

| Key | Env | Effect |
|---|---|---|
| `draft_model.mtp_weights: int8\|q6\|int4` | `EXL2_MTP_WEIGHTS` | Drafter GEMV weights. INT8: per-output-row fp16 scales (assistant/built-in), per-group(128) on EAGLE; ~−50% weight VRAM. Q6: per-group(32), 4 weights / 3 bytes (~−62%). INT4: per-group(32) packed nibbles (~−72%, ~4× less weight traffic). Legacy alias `mtp_int8_weights: true` = int8. Applies to assistant, EAGLE, DFlash and built-in drafters. |
| `draft_model.sparse_weights: fp16\|int8\|q6\|int4` | `EXL2_SPARSE_WEIGHTS` | Sparse-head subset precision, **independent** of `mtp_weights` (unset follows it). Re-quantized from fp16 head rows on every rebuild, so any combination is legal — e.g. drafter int8 + subset fp16 for maximum draft fidelity. |
| `draft_model.mtp_int8_kv: true` | `EXL2_MTP_INT8_KV` | INT8-primary gathered full-layer K/V shadow (fp16 copy dropped, **~−40% shadow VRAM**); gather deltas quantize through a small staging buffer; clone/offload/restore move INT8. Read by the INT8 split-KV flash-decode kernel (graph-safe, batch row maps). For the **built-in** drafter the same flag quantizes its OWN KV (adds ~50% of own-KV VRAM; T=1 draft steps read INT8, multi-token prefill/commit stays fp16). |
| `draft_model.mtp_kv_cache[_k/_v]` | `EXL2_EAGLE_KV[_K/_V]` | EAGLE own-KV precision per side — see below. |

Assistant/built-in drafters keep fp16 originals for prefill passes (>8 rows) and sparse-head rebuild; EAGLE drops them (quantization runs on CPU at load — the 128B target leaves no GPU room for both; m≤16 runs the weight-only kernel, prefill block-dequantizes to fp16 + cuBLAS). `mtp_int4_v2` (default true) selects the 16-weight-stripe INT4 GEMV v2 kernel for m ≤ 4.

With target MTP, symmetric-int8 full layers + fp16 SWA rings pipe INT8 directly to the drafter shadow (half the pipe bytes); any other target combination gathers as fp16 — correct, but more pipe bytes.

### Sparse draft head

`draft_model.sparse_draft_head: N` (e.g. 16384; `EXL2_SPARSE_DRAFT_HEAD`) drafts through a dynamic frequency-subset of N vocab columns instead of the full head — cuts draft latency for MTP/DFlash drafters that read a full-vocab head per step. Verification keeps the full head, so output is unaffected; a probe-based miss gate falls back to the full head if the subset misses too often. The column set follows token frequencies seen in prompts and generations (saved per model under `~/.cache/exllamav2-fork/token_stats`). Activates after **256** observed tokens (`EXL2_SPARSE_MIN_OBSERVED`); a miss-gate-disabled head re-enables after **8192** new tokens (`EXL2_SPARSE_REENABLE_TOKENS`); rebuilds trigger on ≥2% subset change (`EXL2_SPARSE_REBUILD_MIN_CHANGE`). Works scalar + batch on the built-in drafter; assistant/DFlash use it single-sequence.

## DFlash / DFlash2

[DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) (z-lab, [paper](https://arxiv.org/abs/2602.06036)) drafts a whole block — one anchor token plus up to 15 masks — in **one parallel pass** (block diffusion), conditioned on the target's hidden states at six layers; attention is FlashInfer. Draft cost is ~flat in window width, so DFlash favors **larger windows** (`draft_num_tokens: 12`–`15`; default is the checkpoint's `block_size - 1`). Acceptance uses the same target-distribution protocol as MP MTP (greedy + full sampler); the append-only prompt cache applies. **Experimental.** Requires the **mp** backend and `max_batch_size: 1` (enforced at load). Linux-only.

```bash
hf download z-lab/gemma-4-31B-it-DFlash --local-dir models/gemma-4-31B-it-DFlash
```

```yml
draft_model:
  draft_mode: dflash            # a DFlash checkpoint is also auto-detected under 'mtp'
  draft_model_name: gemma-4-31B-it-DFlash
  draft_num_tokens: 15          # optional; default block_size - 1. Try 12-15.
  draft_device: 0
```

**VRAM:** the drafter adds a full fp16 lm_head copy plus its own draft K/V cache on `draft_device` (~6.6 GB at `cache_size: 32768`, ~9.2 GB at 160k). On 24 GB cards prefer `cache_size: 32768` unless you need the depth. **On 2-GPU splits (`gpu_split: [22, 22]`) set `draft_device: 1`** — the master's doubled weight shard plus the drafter stack otherwise fills GPU0 and the first prefill chunk OOMs; a load-time `[dflash] WARNING` names the freest device when placement is tight. DFlash does not support the prompt-cache cold tiers (it keeps its own draft K/V).

**DFlash2** is the Muse-Glimmer assistant variant (`Muse-Glimmer-1.5-30B-assistant`): block diffusion with a two-tap dynamic grouped conv around each sublayer and a low-rank pairwise candidate selector. Auto-detected from the checkpoint's `dflash_config` under `draft_mode: mtp`, or explicit `draft_mode: dflash`. `EXL2_DFLASH_TP` (default on) shards the drafter across ranks to cut master-GPU VRAM. [Model Support — Muse](model-support.md#muse-glimmer-15-30b--fully-supported).

## EAGLE

`draft_mode: eagle` loads a Mistral-native fp8 EAGLE checkpoint (e.g. [mistralai/Mistral-Medium-3.5-128B-EAGLE](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B-EAGLE)): `eagle_linear` (`fc(cat([embed, hidden]))`) + decoder layers with own per-row KV, shifted EAGLE pairing, shared target embed/lm_head. **EAGLE-1** semantics: single final hidden state, feature recurrence, chain drafts. Supports the MP backend with multi-batch (B=1–4), INT8/Q6/INT4 weights, draft graphs, sparse head and the prompt-cache cold tiers; auto-detected under `draft_mode: mtp` (params.json + consolidated.safetensors). Fully supported on Mistral-Medium-3.5-128B — [Model Support](model-support.md#mistral-medium-35-128b--fully-supported-with-eagle).

**Own-KV precision:** `draft_model.mtp_kv_cache` / `mtp_kv_cache_k` / `mtp_kv_cache_v` (`EXL2_EAGLE_KV` / `_K` / `_V`) — same fp16/int8/q6/int4 options as the target cache, K and V independent, quantized copy primary. `int8` keeps `EXL2_EAGLE_KV_GROUP` (default **32** — EAGLE's `fc_in` amplifies activation outliers, so one per-head scale over 128 dims saturates attention and collapses drafts); q6/int4 use `EXL2_EAGLE_KV_Q_GROUP` (default 32). Legacy `mtp_int8_kv: true` = int8/int8. The Gemma-4 **assistant** has no own KV (it cross-attends to the target's live KV) — for it the target's `kv_cache` / `swa_kv_cache` settings apply.

**EAGLE diagnostics** (default off):

| Env | Effect |
|---|---|
| `EXL2_EAGLE_VERIFY=1` (config `eagle_verify`) | Load-time verify warmup: (1) drafter head(normed(target_states)) vs the target's own logits — localizes implementation faults; (2) drafter drafts vs the target's own greedy continuation — the acceptance signal. (1) pass + (2) zero = correct drafter mismatched to this target (e.g. base-trained head on a finetune). Look for `[eagle-verify]` log lines. |
| `EXL2_EAGLE_DEBUG_TOKENS=1` | Per-round draft-vs-target token log + prefill state / own-KV RMS fingerprints. |
| `EXL2_EAGLE_TORCH_ATTN=1` | A/B: torch-reference draft attention instead of the INT8 decode kernel. |
| `EXL2_EAGLE_HEAD_CHECK=1` | Periodic draft/head top-5 + own-KV RMS dump. |

## Built-in MTP (Qwen3.8-27B / Qwen3.5)

Models whose checkpoint ships an `mtp.*` module draft without a separate model: `draft_mode: mtp` with **empty `draft_model_name`**. The drafter is a single decoder layer inside the checkpoint; it runs on the master rank behind `BuiltinMTPMPAdapter` with its own one-layer draft KV.

- **Semantics:** greedy draft chain; sampled acceptance still resamples from the verified target logits. The target's GDN/PLE recurrent state is staged during the verify window and restored exactly by the distributed rewind — rejected drafts never corrupt the backbone state.
- **Batch 1–4** on Qwen3.8-27B: per-row draft KV, per-row GDN staging/rewind, one batched FlashInfer decode per draft step across all rows. Honors `sparse_draft_head` (scalar + batch), `mtp_weights`, `sparse_weights`, `mtp_int8_kv`.
- **Prompt-cache offload** carries the drafter's own-KV row and the hybrid GDN recurrent state. Flash-Next (hyper-connections/PLE) stays single-sequence without offload.
- **Limitations:** greedy-only draft chain means the reasoning budget is skipped here (it cannot rewind GDN state across a forced deviation). Performance is below the assistant-drafter models — the verify forward dominates at long context ([Model Support](model-support.md#qwen38-27b--working-and-coherent-but-not-fast)).
- `EXL2_MTP_TARGET_NORM` (default 1) applies the target's final norm to piped states; `EXL2_MTP_BONUS_ELIM` (default 1) eliminates the separate 1-token bonus forward; `EXL2_MTP_WARMUP` (default 1) pre-compiles FlashInfer kernels at load.

## Related

[Model Support](model-support.md) · [Configuration](configuration.md) · [KV & Weight Quantization](kv-and-quantization.md) · [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md) · [Environment Variables](environment-variables.md)
