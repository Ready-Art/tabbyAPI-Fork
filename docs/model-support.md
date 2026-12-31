# Model Support

Built and tested on RTX 3090 (sm86); other GPUs are untested. The primary optimized path is **MP + CUDA graphs + MTP**; `sp`, the `native` paged backend and non-MTP decoding work but are secondary. Statuses below are the maintainer's current serving verdicts — this is a rolling-release hobby project, not a production-hardened server.

| Model | Status | Drafter | Notes |
|---|---|---|---|
| **Gemma-4-31B-IT** | **Fully supported** | MTP assistant (`google/gemma-4-31B-it-assistant`) | EXL2 / EXL2.5; MP + MTP; daily-driven |
| **Muse-Glimmer-1.5-30B** | **Fully supported** | DFlash2 assistant (auto-detected) | EXL2.5; MP; Muse thinking/tool protocol |
| **Mistral-Medium-3.5-128B** | **Fully supported, with EAGLE** | EAGLE (Mistral-native fp8) | EXL2.5; dense 128B; YaRN; INT8 KV |
| Qwen3.8-27B | Working and coherent — **not fast** | Built-in MTP (batch 1–4) | hybrid GDN backbone |
| Qwen3.8-Flash-Next | Experimental — not finished | Built-in MTP | hyper-connections + QSA + MoE + PLE |
| Gemma-4-26B-A4B-it | Experimental — not finished | — | Gemma-4 attention + parallel MoE block |
| NemoChonk-Nano-95B | Experimental — not finished | Built-in MTP | DSA/GDP hybrid + latent MoE |
| Qwen4-Exp and other architectures | Experimental — not finished | — | implemented paths vary |
| Other EXL2 models | Should work — untested | — | verify correctness yourself |

## Gemma-4-31B-IT — fully supported

`Gemma4ForConditionalGeneration`, text-only on the generation path (vision runs through the separate mmproj tower — [Auxiliary Services](auxiliary-services.md#vision)). Pre-quantized weights: [ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16); drafter: [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant).

The model mixes two attention geometries — which is why several internals are per-layer:

| | sliding layers (50) | full layers (10) |
|---|---|---|
| `head_dim` | 256 | 512 |
| KV heads | 16 | 4 |
| RoPE | default, theta 10000 | proportional, 0.25, theta 1e6 |
| `v_proj` | present | absent (`attention_k_eq_v`: V is K) |
| KV cache | ring buffer (window 1024) | full `max_seq_len` |

Serving notes:

- **Drafter:** the MTP assistant cross-attends to the target's live K/V (no draft cache, no draft prefill) and runs on a single device even when the target is TP. `draft_num_tokens: 3` is a good default window for prose. Setup: [Speculative Decoding](drafting.md); a full config example: [Configuration](configuration.md#example-multi-gpu--mtp-gemma-4).
- **Thinking + tools are auto-detected:** `tool_format: gemma4`, thought-channel reasoning tags (`<|channel>` / `<channel|>` with header `thought\n` suppressed), stop on `<turn|>`. `reasoning_effort` maps `none`/`minimal` → thinking off, `low`/`medium`/`high` → on (no graded budget). [Reasoning & Tool Calling](reasoning-and-tools.md).
- **Untied-head finetunes are supported:** the loader prefers a distinct `lm_head.weight` over the tied embedding fallback and remaps bare-key head shards. An fp16 untied head costs the same VRAM as a tied one — both tensors are stored separately and vocab-sharded; budget ~2.8 GB extra *total across ranks* vs a quantized head (not per GPU).
- **GPU count:** 2 / 3 / 4 GPUs validated (uneven KV-head splits work, e.g. 3 GPUs → full-attention KV 2/1/1, sliding 6/5/5). **5+ GPUs are limited by the 4 KV heads on the full layers** — a fifth rank would hold zero heads. Models with ≥ world_size KV heads on every layer can use 5+.
- **MP requires an HB16 (fp16 head) quant** — see [Configuration](configuration.md#example-multi-gpu--mtp-gemma-4).
- Sliding-window models must use the `sp` or `mp` TP backend (the paged `native` kernel has no SWA support).

## Muse-Glimmer-1.5-30B — fully supported

Text-only port of `MuseGlimmerForConditionalGeneration` (vision tower skipped). Gemma-style sandwich norms + SWA-2048 in a 3:1 sliding:full pattern, with Muse twists: scaleless QK-norm + `qk_scale_factor`, a sigmoid output gate from a separate `gate_proj` (fused into `q_proj` at load), NoPE full-attention layers, a weightless embedding RMSNorm, and softcap-20 logits.

- **MP tensor parallel with replicated attention** (2 KV heads). **Sequence-parallel prefill defaults OFF on Muse** (`EXL2_TP_SEQPAR=1` opts back in) — the replicated residual path is the faster one here.
- **DFlash2 assistant** (`Muse-Glimmer-1.5-30B-assistant`) via `draft_mode: dflash` — also **auto-detected** from the checkpoint's `dflash_config` under `draft_mode: mtp`. Block-diffusion drafting with a two-tap dynamic grouped conv around each sublayer and a low-rank pairwise candidate selector. `EXL2_DFLASH_TP` (default on) shards the drafter across ranks to cut master-GPU VRAM. [Speculative Decoding — DFlash](drafting.md#dflash--dflash2).
- **Muse thinking/tool protocol:** reasoning is a `to=self` recipient channel (`<|start|>assistant to=self<|message|> … <|eom|>`), answers are `to=user`, tool calls are `to=<tool>` channels carrying an `<atem:function_calls>` XML block — the auto-detected `muse` tool format. The template accepts only `low/medium/high/xhigh` effort tiers; OAI `high` aliases to `xhigh`, `none`/`minimal` to `low`. [Reasoning & Tool Calling](reasoning-and-tools.md).
- **LoRAs:** adapter deltas for `q_proj` and/or the separate `gate_proj` expand into the fused layout automatically — gate-only or q/k/v/o-only adapters load unchanged.
- **2-GPU splits:** as with DFlash on Gemma-4, prefer `draft_device: 1` — the master's doubled weight shard plus the drafter stack otherwise fills GPU0.
- SWA hybrids (Muse) are not yet supported by the unified paged KV pool — [KV & Weight Quantization](kv-and-quantization.md#unified-paged-kv-pool).

## Mistral-Medium-3.5-128B — fully supported, with EAGLE

Official base: [mistralai/Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B). Dense 128B `MistralForCausalLM`, text-only: **88 layers, 96 query / 8 KV heads, head_dim 128, vocab 131072, hidden 12288**, **YaRN** rope read from transformers-5.x `rope_parameters` (factor 64, original context 4096, beta_fast 4, beta_slow 1).

- **EXL2.5 conversion** (including the `-x25u` uniform fast lane), **MP tensor parallel** and **INT8 KV cache at head_dim 128** are supported. `rope_scale`/`rope_alpha` config overrides do not apply — YaRN is read from the checkpoint.
- **EAGLE speculative decoding works:** `draft_mode: eagle` with the Mistral-native fp8 EAGLE checkpoint ([mistralai/Mistral-Medium-3.5-128B-EAGLE](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B-EAGLE)) — `eagle_linear` + 2 decoder layers, shared target embed/head. EAGLE-1 feature-recurrence drafting on MP with INT8/Q6/INT4 drafter weights, per-side own-KV precision, draft graphs, sparse head and the prompt-cache cold tiers. Also auto-detected under `draft_mode: mtp`. [Speculative Decoding — EAGLE](drafting.md#eagle).
- **Reasoning/tools:** the template emits `[THINK]…[/THINK]` reasoning and `[TOOL_CALLS]name[ARGS]{…}` calls (the auto-detected `mistral` format); its `reasoning_effort` gate accepts only `none`/`high`, so OAI levels alias onto those two tiers.
- Text-only community finetunes of this base (e.g. TheDrummer/Behemoth-128B-v3) share the geometry and load through the same path. The earlier Behemoth-R1-123B-v2 lineage (vocab 32768, no YaRN) is **not** compatible with this EAGLE drafter.

## Qwen3.8-27B — working and coherent, but not fast

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`Qwen3_5ForConditionalGeneration`, text-only) is a **hybrid linear-attention backbone**: 64 layers in a 3× gated-delta-net + 1× output-gated full-attention pattern (16 full layers). Delta-net layers carry no K/V cache — a depthwise short-conv state plus fp32 recurrent state per value head; decode/verify runs a fused CUDA delta-scan kernel (no Triton), chunked torch handles long prefill.

Everything is functional and the output is coherent: hybrid MP CUDA graphs, **built-in MTP with batch 1–4**, INT8 KV (target + drafter), INT8/Q6/INT4 drafter weights, sparse draft head, prompt-cache RAM offload (the GDN state travels with the lineage), and the priority scheduler with mid-prefill preemption.

**Performance is below the fully supported models — it is not fast.** The verify forward (quant GEMM + collectives + attention) dominates the MTP round, and long-context speed has not received the same optimization pass. Expect correct output, not class-leading tok/s.

```yaml
model:
  model_name: Qwen3.8-27B-EXL25-6U-HAD-AWQ-HB16
  tensor_parallel: true
  tensor_parallel_backend: mp
  max_batch_size: 4           # 1..4
  kv_cache_int8: true         # optional: target INT8-primary KV
  prompt_cache_offload: true  # optional: GDN state travels with the lineage
  priority_queue: true        # optional
  prompt_preempt: true        # optional (alias of priority_preempt)
draft_model:
  draft_mode: mtp             # NO draft_model_name -> built-in drafter
  draft_num_tokens: 3
  sparse_draft_head: 16384    # optional
  mtp_weights: int8           # optional
  mtp_int8_kv: true           # optional
```

Quantize the HF checkpoint with the fork's converter (EXL2.5 uniform bits recommended, fp16 head; `mtp.*` drafter tensors copy through unquantized). Full-attention layers have 4 KV heads → up to 4 GPUs. Single-GPU/autosplit and `mp` are wired; SP is not wired for hybrids. The recurrent state cannot be truncated — prompts diverging *inside* a cached prompt reset and re-prefill. The reasoning budget is skipped on built-in MTP (greedy-only). Vision tensors are skipped.

## Experimental models — not finished

These architectures are **implemented in code** but experimental and not finished: expect rough edges, missing optimizations and open validation items. Do not rely on them for serving yet.

- **Qwen3.8-Flash-Next** (`Qwen4ExpForConditionalGeneration`): 125B total / ~6B active + a 51B hashed n-gram table + 4B built-in MTP. 4-stream hyper-connections, GDN hybrid, QSA indexed sparse attention, 512-expert MoE + sigmoid shared expert, PLE n-gram embeddings (disk/RAM/hybrid host storage — never VRAM, `model.ngram_mode`). Single-sequence on MP (`max_batch_size` forced to 1), no prompt-cache offload.
- **Gemma-4-26B-A4B-it** (`Gemma4ForConditionalGeneration` with `enable_moe_block`): Gemma-4 attention plus a parallel per-layer 128-expert MoE block (top-8 + dense MLP branch). CUDA graphs are disabled for the MoE block (data-dependent routing).
- **NemoChonk-Nano-95B**: DSA indexed attention + GDP linear layers + latent MoE, built-in MTP, Pixtral-style vision. Shares the Mistral `[THINK]`/`[TOOL_CALLS]` template family (not Muse's recipient channels); its effort tiers are `low/high/max`. Long-context behavior and paged-hybrid eager performance are open work items.
- **Qwen4-Exp** and other in-progress architectures: same caveat — implemented paths exist, validation is ongoing.

Other EXL2 models (Llama, Qwen, Mistral families, …) should work through the standard exllamav2 paths but are untested on this fork — verify correctness yourself before relying on them.

## Related

[Configuration](configuration.md) · [Speculative Decoding](drafting.md) · [KV & Weight Quantization](kv-and-quantization.md) · [Reasoning & Tool Calling](reasoning-and-tools.md) · [exllamav2-Fork model support](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/model-support.md)
