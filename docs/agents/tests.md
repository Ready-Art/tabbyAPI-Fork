# Tests — verifying a change

## Contents
- [Layout](#layout)
- [CPU python tests by area](#cpu-python-tests-by-area)
- [Frontend (.mjs) tests](#frontend-mjs-tests)
- [Live-server probes](#live-server-probes)
- [Verification discipline](#verification-discipline)

## Layout

`tests/` — python tests run standalone from the repo root
(`python -B tests/test_x.py`, exit non-zero on failure; `_common.py` holds
shared stubs/helpers, `fixtures/` test data). Frontend logic tests are
`.mjs` (run with `node tests/test_x.mjs`). `*_live.py`, `req_*.py`,
`smoke_*`, `parity_*`, `degen_*_repro.py` need a RUNNING server (the
maintainer's exact config.yml) and usually GPUs.

## CPU python tests by area

| Area | Tests |
|------|-------|
| Scheduler / admission | `test_batch_scheduler_pending.py`, `test_prefill_phase.py`, `test_fork_enqueue_closed.py`, `test_fork_generator.py`, `test_offload_ram_budget.py` |
| Reprocess gate | `test_reprocess_penalty.py`, `test_full_reprocess_gate.py`, `test_reprocess_gate_live.py` (live) |
| Prompt cache | `test_prompt_cache_match_window.py`, `test_prompt_disk_cache.py`, `test_prompt_disk_persist.py`, `test_prompt_v2_store.py`, `test_prompt_v2_wiring.py`, `test_disk_cache_live.py` (live), `test_cache_salt_auth.py` |
| Muse / reasoning | `test_muse_channel_parser.py`, `test_muse_thinking.py`, `test_muse_thought_gate.py`, `test_muse_empty_thought.py`, `test_muse_eot_gate_protocol.py`, `test_muse_eot_gate_sampler.py`, `test_force_thought_block.py`, `test_stop_string_thought_gate.py`, `test_thought_grammar_gate.py`, `test_loop_detect_window.py` |
| Model support | `test_gemma4_support.py`, `test_mistral3_5_support.py`, `test_qwen3_5_support.py`, `test_max_seq_len_resolution.py`, `test_context_length_errors.py`, `test_lora_mp.py`, `test_requant.py` |
| Sampling / bans | `test_ban_slop.py`, `test_logprobs_content.py`, `test_max_tokens_sse.py`, `test_sse_error_done.py` |
| Endpoints / admin | `test_admin_extras.py`, `test_key_limits.py`, `test_key_usage.py`, `test_multi_api_keys.py`, `test_model_vote.py`, `test_token_encode_endpoint.py`, `test_request_summary.py`, `test_no_content_logging.py`, `test_webstats.py`, `test_web_registration.py`, `test_web_chat_page.py` |
| Aux services | `test_embedding_concurrency.py`, `test_embedding_gemma.py`, `test_embedding_stats.py`, `test_rerank.py`, `test_vision.py`, `test_vision_tokenize.py`, `test_mcp_bridge.py`, `test_beavernet_agent.py`, `test_proxy_tts.py`, `test_proxy_comfyui.py`, `test_sync_server.py` |

## Frontend (.mjs) tests

Pure-logic tests for the served chat mirror (no browser): `test_chat_fork`,
`test_assistant`, `test_subagents`, `test_openterminal`, `test_terminal_browser`,
`test_reputation`, `test_scenario`, `test_chargen`, `test_bookgen`, `test_rpg`,
`test_gamer`, `test_isekai`, `test_patron`, `test_dice`, `test_tags`,
`test_knowledge(_export)`, `test_scene_cast(_autotrack)`, `test_story_continuation`,
`test_sync`, `test_theme`, `test_markdown`, `test_macros`, `test_commands`,
`test_choices`, `test_ban_presets`, `test_slop_list`, `test_chat_seed/title`,
`test_card_detail_fields`, `test_custom_login/provider`, `test_global_backup`,
`test_image_style`, `test_persona_breakthrough`, `test_top_system`,
`test_transcript`. Frontend SOURCE changes belong in the Chat-Frontend repo;
mirror deploys bump the cache version.

## Live-server probes

Need the maintainer's server (exact config.yml, his auth) and free GPUs:
`req_completion.py`, `req_long.py`, `req_logprob.py`, `req_tool_calls.py`,
`smoke_vision.py`, `smoke_rerank.sh`, `smoke_quiet_logging.sh`,
`parity_vision.py`, `parity_nemo_vision.py`, `parity_embedding_gemma.py`,
`parity_rerank.py`, `parity_capture_gate.py`, `degen_chat_repro.py`,
`degen_vram_repro.py`, `lora_leak_probe.py`, `wheel_test.py`.
`maxtok_config_b1/b4.yml` are probe configs — NOT replacements for the user's
config.yml in validation runs.

## Verification discipline

- Match the user's request shape: streaming, his max_tokens, his concurrency.
  A passing synthetic test does not validate his workload.
- He stops his own servers / edits his own config — halt runs and hand off
  when he does; never flip auth or kill his server.
- Conversational bugs need MULTI-TURN repros (~50 replies); late-onset issues
  don't appear in 5.
- Judge perf by same-session A/B; check log provenance (build md5/timestamps)
  before declaring a deployed fix failed — he restarts himself.
- Python-only changes load on RESTART; static frontend changes need a
  cache-bust + hard refresh, no restart.
- Run the matching test above after a change; broaden only on failure or a
  cross-cutting change. Report which tests ran and their results.

## Tasks touching these files

| Task | Start at |
|------|----------|
| Add a regression test | tests/ mirror the area table; CPU stubs via _common.py |
| Frontend logic test | .mjs pattern (pure logic, no browser) |
| Live repro | req_*/smoke_* patterns + the user's exact config |
