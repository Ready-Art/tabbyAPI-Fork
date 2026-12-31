# Backend: exllamav2 container

## Contents
- [File map](#file-map)
- [Load flow](#load-flow)
- [Config → env mapping](#config--env-mapping)
- [Cache creation](#cache-creation)
- [Params, grammar, vision](#params-grammar-vision)
- [Invariants / classic bugs](#invariants)

## File map

| File | Responsibility |
|------|----------------|
| `backends/exllamav2/model.py` | `ExllamaV2Container(BaseModelContainer)`: `load_model_sync`, `adjust_cache_size` / `adjust_max_seq_len`, `get_cache_class` / `create_cache`, `model_info`, `assign_gen_params`, `check_unsupported_settings`, `get_logprobs`, `handle_logprobs` / `handle_finish_chunk`, LoRA load (`get_loras`, MP LoRA), encode/decode/special tokens, `validate_context_length`. |
| `backends/exllamav2/fork_generator.py` | The serving core — see [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md). |
| `backends/exllamav2/grammar.py` | kbnf / JSON-schema grammar filters (Muse-aware), schema relaxation/complexity gates. |
| `backends/exllamav2/vision.py` | mmproj / vision tower wiring (soft-token budget, CPU device option). |
| `backends/exllamav2/utils.py` | Backend helpers. |

## Load flow

`load_model_sync`:
1. Read `ModelConfig` (common/config_models.py) → apply env mappings (below).
2. Build `ExLlamaV2Config`; **`config.prepare()` overwrites `max_seq_len` from
   the checkpoint** — apply the user's configured value AFTER prepare
   (`adjust_max_seq_len`), and compare against cache_size only after that.
3. TP load (`tensor_parallel` + `tensor_parallel_backend: mp` →
   `TPProcessGroup`), `gpu_split`, `tp_graphs`, draft model setup
   (`draft_mode: mtp`/dflash/eagle, `draft_num_tokens`, drafter precision/KV).
4. Cache: `create_cache` (paged pool when `unified_kv_cache`), `cache_size`,
   warmup.
5. LoRAs, vision, embeddings/rerank containers (separate limiters).

## Config → env mapping

`ModelConfig` fields map to `EXL2_*` env vars the engine reads at load/forward.
**The clobber class (two-stage fix history):**
- An unconditional `os.environ[...] = str(config_value)` overwrites launch-time
  flags (`EXL2_X=1 python main.py` silently became 0).
- `Field(False)` + an `is None` guard STILL clobbers: pydantic fills the default,
  so "unset" is indistinguishable from "explicit false".
- **Correct pattern**: field default `None`; write the env only when explicitly
  set; otherwise `setdefault`. Apply this to every NEW mapping.

Key groups: `kv_cache[_k|_v]` / `swa_kv_cache[_k|_v]` → `EXL2_KV*`;
`unified_kv_cache` → `EXL2_KV_POOL`; `head_weights` → `EXL2_HEAD_WEIGHTS`;
`mtp_*` draft keys → `EXL2_MTP_*` / `EXL2_EAGLE_*`; `moe_offload_experts` →
`EXL2_MOE_OFFLOAD`; `tp_graphs` → `EXL2_TP_GRAPHS`. Some legacy mappings still
write unconditionally — check before assuming a launch flag survives.

## Cache creation

`get_cache_class(cache_mode)` / `create_cache`:
- `unified_kv_cache: true` → engine `tp_rank_cache` pool routing
  (`ExLlamaV2Cache_Paged` / `_PagedHybrid`); `cache_size` becomes pool tokens.
- Else SWA/Hybrid base per arch.
- **Ordering bug class**: the paged branch once adjusted cache BEFORE applying
  the user's max_seq_len → warnings compared the CHECKPOINT limit (1M) instead
  of the configured value. Effective behavior was right; messages were wrong.
  Keep `adjust_max_seq_len` authoritative and first.
- Cache fingerprint (prompt-cache compatibility) includes the per-rank KV
  layout — a precision/layout change invalidates old lineages (by design).

## Params, grammar, vision

- `assign_gen_params`: request sampler settings → engine `Settings`; forced
  overrides (`sampler_overrides/`), ban/slop lists, DRY defaults, grammar
  filters (`_build_grammar_filters`), logprobs.
- `check_unsupported_settings`: reject/warn combos the fork path can't serve.
- Grammar jobs run SOLO between batches (data-dependent masking); JSON-schema
  mode + inner-quote repair live in grammar.py / chat_completion utils.
- Vision: `vision_device: cpu` keeps packed rigs alive; mmproj dir must exist
  (missing dir = config item, non-fatal warning).

## Invariants

- `max_seq_len` reads at load time BEFORE the user override see the checkpoint
  limit — never trust them (warning class).
- `disable_auth: false` means requests need the configured key — never flip
  auth yourself for testing; ask.
- Embeddings/rerank have their own concurrency limiters (`common/*_limiter.py`)
  — don't route them through the generation scheduler.
- The container presents model/cache to `fork_generator` via adapters; engine
  internals (graphs, KV kernels) are NOT this repo's code — fixes there go to
  the exllamav2 fork.

## Tasks touching these files

| Task | Start at |
|------|----------|
| New model.* config key | ModelConfig + env mapping (None pattern) + config_sample + docs/configuration.md |
| Load OOM / VRAM | create_cache sizing, gpu_split, draft device, offload tiers |
| Wrong max_seq_len warning | adjust ordering vs config.prepare |
| Grammar/JSON freeze | grammar.py complexity gates + solo-job scheduling |
| Sampler param not applied | assign_gen_params + overrides + engine Settings field |
