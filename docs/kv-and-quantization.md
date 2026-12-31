# KV Cache & Weight Quantization

Opt-in VRAM levers, all default off (fp16 paths unchanged when disabled) and independent of each other. The fork serves quantized copies as **primary storage — no fp16 shadow alongside** — so the VRAM saving is real. Served on the TP/MP path; the single-process scalar forward still reads fp16 rings.

## Quantized KV cache — per side + separate SWA rings

K/V can be quantized to **fp16 / int8 (`q8`) / q6 / int4**, with **K and V chosen independently** and the **sliding-window layers configured separately** from the full-attention layers.

| `model:` key | Env | Scope |
|---|---|---|
| `kv_cache` | `EXL2_KV` | full-attention layers, both K and V |
| `kv_cache_k` / `kv_cache_v` | `EXL2_KV_K` / `EXL2_KV_V` | one side; overrides `kv_cache` |
| `swa_kv_cache` | `EXL2_KV_SWA` | sliding-window rings, both sides (default fp16) |
| `swa_kv_cache_k` / `swa_kv_cache_v` | `EXL2_KV_SWA_K` / `EXL2_KV_SWA_V` | one side of the rings |
| `kv_cache_int8: true` | `EXL2_KV_INT8=1` | legacy alias for `kv_cache: int8` |

```yaml
model:
  kv_cache_k: fp16      # K exact — it carries most of the attention-logit error
  kv_cache_v: q6        # V compressed (~62% less V VRAM)
  swa_kv_cache: int4    # sliding-window rings on their own budget
```

| Precision | Storage | KV VRAM vs fp16 |
|---|---|---:|
| `fp16` | 16-bit | — |
| `int8` / `q8` | 1 byte/value | ~−50% |
| `q6` | 4 values / 3 bytes | ~−62% |
| `int4` / `q4` | 2 nibbles / byte | ~−75% |

**Scale granularity:** `int8` defaults to per-(token, head) (`EXL2_KV_INT8_GROUP=0`); q6/int4 default to **per-group(32)** along head_dim (`EXL2_KV_Q_GROUP`) — a ±31 / ±7 range needs a finer scale than a whole head. The group must divide head_dim and be a multiple of `head_dim/32`; illegal values fall back to per-head. An explicit `kv_cache*` key overrides the legacy `kv_cache_int8` bool; a launch-time `EXL2_KV*` env var survives when the config key is absent ([mapping rule](configuration.md#config--environment-mapping-rule)).

**Why SWA is separate:** on Gemma-4-31B, 50 of 60 layers slide, so the rings are the majority of layers and quantizing them is often the bigger VRAM win. Their error is bounded by the window — it cannot accumulate over the context — so they tolerate coarse precision better than full-attention layers. Rings are depth-bounded, so at long context the full layers still dominate total bytes.

**Kernel dispatch — the caveat that matters:** symmetric `int8`/`int8` keeps the verified kernels: a multi-warp CUDA-core kernel for **decode**, and an FA2-style pipelined **tensor-core** kernel (`mma.m16n8k16` + `cp.async` double-buffered INT8 tiles, dequant in registers, balanced QK/PV across all warps) for **MTP verify** on hd512 windows (Gemma-4 W=1/W=3); other verify geometries use the warp kernel. `EXL2_INT8_FA2=0` falls back to the older HD-split HMMA kernel, `EXL2_INT8_HMMA=0` then to the warp kernel (A/B switches). **Every other combination — q6, int4, mixed K/V, quantized SWA rings — is served by the generic `kvq_attn` CUDA-core kernel. q6/int4 verify therefore runs on CUDA cores, not the tensor-core path: measure total MTP tok/s on your workload, not just VRAM, before choosing them at hd512.**

**Lifecycle:** prefill attention kernels read fp16, so full-depth fp16 buffers exist only as **transient prefill staging** — allocated when a prefill begins (sized to the prompt, not the whole cache), each chunk quantized into the primary as it lands, staging freed when prefill ends. Continuation prefills dequantize the committed prefix back into staging. A **fp16 side of a mixed-precision layer is persistent storage**, not staging. Quantized SWA rings shift page-aligned over the packed stripes *and* their scales. Steady-state decode/verify KV VRAM is quantized-only.

With MTP, symmetric-int8 full layers + fp16 SWA rings pipe INT8 directly to the drafter shadow (half the pipe bytes); any other combination gathers as fp16 — correct, but more pipe bytes. Batch-safe; row clone, ring snapshot/restore and the RAM/disk offload tiers are precision-agnostic (packed width, dtype and scale rank travel with the tensors). Supported head_dim: **64 / 128 / 256 / 512** per layer; models with logit softcapping stay fp16.

fp16 KV decode/verify additionally routes through the fork's kvq split-KV flash-decoding kernels (`EXL2_KV_FP16_KVQ`, default on) so attention keeps near-peak bandwidth as the prefix grows.

## Weight-only lm_head precision

`model.head_weights: int8|q6|int4` (`EXL2_HEAD_WEIGHTS`; legacy `head_int8: true` = int8) quantizes the **fp16 (HB16) lm_head** at load to symmetric per-group weight-only quant with fp16 scales and **drops the fp16 copy**.

| Precision | Group | Head VRAM (4-way vocab-parallel Gemma-4-31B, 262144×5376) |
|---|---|---|
| fp16 | — | 672 MB/rank |
| int8 | 128 | 336 MB/rank (~−50%, ~−1.34 GB rig-wide) |
| q6 | 32 | ~252 MB/rank (~−62%) |
| int4 | 32 | ~189 MB/rank (~−72%) |

Decode, MTP verify (B×(W+1) rows) and prefill last-token logits all run the weight-only GEMV kernel (fp32 accumulate, graph-capturable) — the head GEMV is bandwidth-bound, so INT8 halves and INT4 quarters the logits weight traffic. Built-in MTP draft-head logits and the sparse-head row gather use the same shard. Requires an HB16 checkpoint (quantized HB8/HB6 heads are untouched and remain unsupported on MP); LoRA replacement heads stay fp16. Logits are slightly perturbed vs fp16; greedy argmax is preserved in practice at INT8. INT4 is coarser — MTP/EAGLE acceptance can drop more than INT8; A/B on your workload. Default fp16.

## Per-layer on-demand requantization (EXL2.5)

Re-quantize individual EXL2.5 target layers to a LOWER precision on demand, trading quality for VRAM. Both options default **off**:

- **Simple:** `model.requant_weights: off|int4|q6|int8|fp16` (`EXL2_REQUANT_WEIGHTS`), applied at LOAD to every eligible linear.
- **Complex:** `model.requant_map` — module-key fnmatch pattern (e.g. `"model.language_model.layers.10.*"`) or decimal layer index → target (`EXL2_REQUANT_MAP` as JSON). Overrides `requant_weights` for matched layers. Plus a **runtime hot swap**: `POST /v1/model/requant` (admin key) with `{"target": "int4"}` and/or `{"map": {...}}`. Requires the model to be **idle**; it releases + recaptures the CUDA graphs (weight addresses are graph-baked) and applies the identical decision on every MP rank.

**HARD never-upcast guard:** a layer may only keep or LOWER precision — lost bits cannot be recovered. The guard compares the target's nominal bits against the layer's source `q_uniform_bits`: an 8-bpw layer can go int8/q6/int4, but a 4-bpw layer can ONLY go int4; `fp16` is legal only for an already-fp16 (≥16-bpw) source. Scale overhead is ignored by design (int8 grp128 ≈ 8.06 bpw, q6 ≈ 6.5 bpw). Lower-bpw layers are skipped with a clear error on explicit map / hot swap.

**Mechanic ("keep rotated space"):** EXL2.5 stores Hadamard/AWQ-rotated weights and `reconstruct()` does not invert the transform, so the layer is dequantized to the rotated-space fp16 weight, weight-only quantized as-is, and the forward keeps applying the EXL2.5 activation transform + weight-only matmul (m≤16; dequant + cuBLAS for larger m). The EXL2.5 storage is freed (the VRAM win). **v1 boundary:** column-parallel + single-device scalar shards are requantized; row-parallel shards (o_proj/down_proj) and in-process-TP list shards stay EXL2.5. `lm_head` is excluded (use `head_weights`). The vision tower honors the same guard; MTP/EAGLE heads use their existing fp16-source knobs.

## MoE expert CPU/RAM offload

`model.moe_offload_experts` (`EXL2_MOE_OFFLOAD`) keeps the last N experts of every MoE layer in pinned host RAM: `0`/`none` = all resident (default), integer `N` = last N per layer, `all` (or N ≥ expert count) = every expert. One shared GPU staging slot per projection is H2D-filled on demand when routing picks a cold expert — VRAM holds one expert, not N. Forces the per-expert torch loop (slower decode, much lower VRAM): the trade-off for fitting large MoE models on small cards. Applies to Qwen3/Qwen4-Exp MoE, Gemma-4 MoE and NemoChonk's latent MoE.

On MP: replicated-expert MoE offloads per rank; sharded-expert MoE (NemoChonk always; `EXL2_MOE_TP_SHARD=1` elsewhere) offloads each rank's own SHARD of the last N experts (~world× less RAM and PCIe traffic). Resident experts keep TP graphs; offloaded MoE runs eager (data-dependent routing/staging is not graph-capturable) — on NemoChonk this also drops the fused decode kernel, which needs every expert resident.

**Expert TP sharding (EXPERIMENTAL):** `EXL2_MOE_TP_SHARD=1` (default 0 = replicate) splits each expert's FFN across ranks (column-parallel w1/w3, row-parallel w2) like a dense MLP — ~world× less expert VRAM/RAM per rank, 2/3/4 GPUs. Caveat: a Qwen3-family MP attention parity issue is still open, so sharded Qwen3 output is not yet verified coherent — opt-in only until fixed. Gemma-4 unaffected.

## Unified paged KV pool

`model.unified_kv_cache: true` (`EXL2_KV_POOL=1`, **MP-only**, default off) replaces the static per-slot full-depth K/V rows with a vLLM-style shared page arena per rank: slots take only the pages they need, freed capacity holds salt-tagged idle lineages, and every page carries the tenant identity (`cache_salt` + LoRA) — no cross-tenant reads or dedup. `EXL2_KV_POOL_IDLE` (default 2) sets retained idle lineages per rank.

**Hybrid backbones (NemoChonk, Qwen3.8-Flash-Next / Qwen4-Exp):** supported via `ExLlamaV2Cache_PagedHybrid`. Only the full-attention DSA/QSA layers' per-token K/V is pooled; the GDN/GDP recurrent state, indexer keys and PLE conv stay per-slot (recurrent state is not per-token poolable). **FP16 KV only** for pooled hybrids, and **eager** — TP graph capture is disabled for a hybrid on the pool (the DSA/QSA page gather/scatter is host page-table work). The row-path hybrid keeps its fused kernels + graphs unchanged. SWA hybrids (e.g. Muse-Glimmer) are not yet pooled.

**Prompt-cache parity:** the cold tiers (RAM + disk + V2) carry the hybrid per-slot state too — row-path pack/restore/clone includes the indexer raw-key history; paged-path pack/restore carries the recurrent state + indexer keys alongside the gathered K/V.

## Quick configuration

All opt-in, default off, independent; fp16 paths unchanged when disabled.

| Feature | TabbyAPI option | Env var | VRAM |
|---|---|---|---|
| Target KV INT8 primary (decode + verify) | `model.kv_cache_int8: true` or `kv_cache: int8` | `EXL2_KV_INT8=1` / `EXL2_KV=int8` | −~50% KV |
| Target KV q6 / int4 | `model.kv_cache: q6` \| `int4` | `EXL2_KV=q6` \| `int4` | −~62% / −~75% KV |
| Per-side K/V precision | `model.kv_cache_k: fp16` + `kv_cache_v: q6` | `EXL2_KV_K` / `EXL2_KV_V` | mixed |
| SWA-ring precision (separate) | `model.swa_kv_cache[_k\|_v]` | `EXL2_KV_SWA[_K\|_V]` | −50…75% ring KV |
| INT8 weight-only lm_head (HB16) | `model.head_weights: int8` | `EXL2_HEAD_WEIGHTS=int8` | −~50% head |
| Q6 weight-only lm_head (HB16) | `model.head_weights: q6` | `EXL2_HEAD_WEIGHTS=q6` | −~62% head |
| INT4 weight-only lm_head (HB16) | `model.head_weights: int4` | `EXL2_HEAD_WEIGHTS=int4` | −~72% head |
| MTP drafter INT8 weights | `draft_model.mtp_weights: int8` | `EXL2_MTP_WEIGHTS=int8` | ~−50% drafter weights |
| MTP drafter Q6/INT4 weights | `draft_model.mtp_weights: q6` \| `int4` | `EXL2_MTP_WEIGHTS=q6` \| `int4` | −~62% / −~72% |
| Sparse-head subset precision (independent) | `draft_model.sparse_weights` | `EXL2_SPARSE_WEIGHTS` | subset GEMV size/fidelity trade |
| MTP KV INT8 primary | `draft_model.mtp_int8_kv: true` | `EXL2_MTP_INT8_KV=1` | −~40% MTP shadow |
| EAGLE own-KV precision | `draft_model.mtp_kv_cache[_k\|_v]` | `EXL2_EAGLE_KV[_K\|_V]` | −50…75% own KV |
| MoE expert offload | `model.moe_offload_experts: N` \| `all` | `EXL2_MOE_OFFLOAD=N` \| `all` | experts → RAM |

```yaml
model:
  kv_cache_int8: true          # target INT8-primary KV (decode + verify; −KV VRAM)
  # kv_cache_k: fp16           # or per-side: K exact, V compressed
  # kv_cache_v: q6
  # swa_kv_cache: int4         # sliding-window rings on their own budget
  head_weights: int8           # INT8 weight-only lm_head (HB16; −head VRAM, faster logits)
  # moe_offload_experts: 8     # MoE models: last 8 experts/layer -> pinned RAM
draft_model:
  draft_mode: mtp
  mtp_draft_graph: true
  mtp_weights: int8            # drafter INT8 GEMVs (q6/int4 = more VRAM savings, A/B acceptance)
  mtp_int8_kv: true            # drafter INT8-primary KV shadow
  # mtp_kv_cache: q6           # EAGLE own-KV precision (draft_mode: eagle)
```

## EXL2.5 weight format

EXL2.5 checkpoints (uniform-bit fast path + optional Hadamard/AWQ) load with no config switch — [Configuration — EXL2.5](configuration.md#exl25-models). Format rules and conversion flags: the [exllamav2-Fork README](https://github.com/Ready-Art/exllamav2-Fork#exl25-quantization-format).

## Related

[Speculative Decoding](drafting.md) · [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md) · [Configuration](configuration.md) · [Environment Variables](environment-variables.md)
