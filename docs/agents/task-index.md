# Task index — what you want to change → where to go

Find the row, open the topic file, then the files. Symbol names are the stable
anchors (line numbers drift).

| Task | Files | Topic |
|------|-------|-------|
| Model load / VRAM / cache sizing | `backends/exllamav2/model.py` (`load_model_sync`, `create_cache`, `adjust_*`) | [backend-exllamav2](backend-exllamav2.md) |
| New config key / env flag | `common/config_models.py` (`ModelConfig`), `config_sample.yml`, backend env mapping | [config-and-web](config-and-web.md), [backend-exllamav2](backend-exllamav2.md) |
| KV precision / paged pool config | `ModelConfig` kv keys → `EXL2_KV*` / `EXL2_KV_POOL`, `create_cache` | [backend-exllamav2](backend-exllamav2.md) |
| Slow generation / t/s reports | `fork_generator.py` (`_batch_decode_round`, reprocess gate, aux passes), engine ladder (exl2 AGENTS.md) | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Prompt-cache miss / reuse / restore bugs | `fork_generator.py` (`_run_job_mp_mtp_impl`, `_clone_source`, coverage gates), `_ColdPromptStore`/`_SplitPromptStore` | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Prompt-cache disk tiers / persistence | `_SplitPromptStore` (V2 metadata/data paths), `_offload_slot`, `_offload_scalar_lineage` | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Queue / priority / preemption | `_batch_scheduler`, `_pq_key/_pq_tag/_pq_held`, `_choose_slot`, `_vram_admit_ok` | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Reprocess penalty false positives | `_reprocess_gate` (+ `aux_pass` exemptions) | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Stop strings / thought-aware stopping | `_ThoughtPhaseGate`, `_StopStringMatcher` | [scheduler-and-prompt-cache](scheduler-and-prompt-cache.md) |
| Chat template rendering / continuation | `endpoints/OAI/utils/chat_completion.py`, `common/templating.py` | [endpoints-and-parsing](endpoints-and-parsing.md) |
| Muse/NemoChonk reasoning + tool parsing | `chat_completion.py` (is_muse channel parser), `toolcall_formats/muse.py` | [endpoints-and-parsing](endpoints-and-parsing.md) |
| Gemma-4 / other tool formats | `endpoints/OAI/utils/toolcall_formats/*` | [endpoints-and-parsing](endpoints-and-parsing.md) |
| Reasoning effort / budget plumbing | `chat_completion.py` (effort aliases, force notice), backend params | [endpoints-and-parsing](endpoints-and-parsing.md) |
| Sampler request schema / overrides | `common/sampling.py` (`BaseSamplerRequest`), `sampler_overrides/` | [config-and-web](config-and-web.md) |
| /chat frontend (static mirror) | `endpoints/web/static/`, `endpoints/web/router.py` (cache-bust!) | [config-and-web](config-and-web.md) |
| MCP / open-terminal bridge | `endpoints/web/mcp.py`, `common/mcp_client.py` | [config-and-web](config-and-web.md) |
| Auth / API keys / limits | `common/auth.py`, `key_*.py`, `endpoints/core/` | [config-and-web](config-and-web.md) |
| Grammar / JSON schema | `backends/exllamav2/grammar.py` | [backend-exllamav2](backend-exllamav2.md) |
| Vision / embeddings / rerank | `backends/exllamav2/vision.py`, `endpoints/OAI/utils/embeddings.py`, `rerank.py`, limiters | [backend-exllamav2](backend-exllamav2.md), [endpoints-and-parsing](endpoints-and-parsing.md) |
| Verify a change | `tests/` (python + .mjs) | [tests](tests.md) |

## Cross-cutting invariants

- The user's `config.yml`: never commit, never modify, test with it EXACTLY.
- Config→env: default `None` + explicit-set-wins (clobber class).
- Prompt-cache: strict-prefix own-lineage reuse + SWA coverage gate on EVERY
  path; fingerprint includes per-rank KV layout + LoRA salt.
- Aux passes (`aux_pass`) are exempt from the reprocess penalty.
- Frontend deploys bump the cache version; static-only, no restart needed.
- Engine-side fixes live in the exllamav2 fork (see its AGENTS.md); this repo
  is the serving glue — know which side a bug is on before editing.
