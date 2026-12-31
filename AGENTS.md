# AGENTS.md — Codebase cheat sheet (hub)

This is the **entry point** for agents working on the ReadyArt tabbyAPI fork
(the serving layer over the ReadyArt ExLlamaV2 fork). It stays short on
purpose: universal rules + a map. Per-area reference lives in small topic
files under `docs/agents/` — open only the one that matches your task.

## How to use this doc set

1. Read this file first.
2. Know the task but not the files? Open [`docs/agents/task-index.md`](docs/agents/task-index.md).
3. Open the ONE topic file that matches what you are editing.
4. Only open a second topic file when a change genuinely spans two areas.
5. End-user docs: `README.md` (master index) + flat topic pages under `docs/`
   (configuration, model-support, drafting, kv-and-quantization,
   prompt-cache-and-scheduler, …); `config_sample.yml` is the authoritative config sample.

## What this fork is

tabbyAPI (FastAPI, OAI/Kobold-compatible) wired to the **exllamav2 fork's
MP tensor-parallel engine** with speculative decoding:

- `backends/exllamav2/model.py` — model container: load, config→`EXL2_*` env
  mapping, cache creation, sampler params, grammar, vision.
- `backends/exllamav2/fork_generator.py` — THE serving core: async batch
  scheduler (priority/preemption), per-slot prompt cache (reuse/restore/
  offload, RAM+disk tiers), MP MTP job execution, thought-aware stop matching.
- `endpoints/` — OAI chat/completions (+ Muse/Gemma-4 tool & reasoning
  parsing), Kobold, core admin, and the `/chat` web frontend (static mirror).
- `common/` — config models, sampling request schema, auth/keys, templating,
  concurrency, stats.

```
HTTP request → endpoints/OAI/utils/chat_completion.py (render/parse)
            → ExLlamaV2ForkGeneratorAsync (fork_generator.py)
               _batch_scheduler → _admit_job → prefill/restore → decode rounds
            → ExLlamaV2Container (backends/exllamav2/model.py)
            → exllamav2 fork: TPProcessGroup / MTPMPBatchDriver / CUDA graphs
```

## Universal rules (apply to every change)

- **The user's `config.yml` is sacred**: never commit it, never modify it,
  never test with a modified copy (even port/auth changes). Tests use his
  exact config and request shape (streaming, his max_tokens). He stops his own
  servers and edits his own config — halt and hand off when he does.
- **Config→env mapping**: new `EXL2_*` mappings use field default `None` +
  explicit-set-wins + `setdefault`. An unconditional write clobbers launch-time
  env flags; `Field(False)` defeats an `is None` guard (pydantic fills it).
- **Don't change feature defaults or gates** beyond the requested fix.
- **No secrets/PII in tracked files**: no API keys, tokens, internal hostnames,
  IPs, user paths. `config_sample.yml` ships empty keys; `api_tokens_sample.yml`
  is a sample only.
- **Scheduler/cache invariants**: prompt-cache reuse only on strict prefix
  extension of a slot's OWN lineage; SWA coverage gate
  `max(0, clen - sw) >= window_beg` on EVERY reuse/restore path; slots never
  share K/V. The reprocess-abuse penalty must exempt auxiliary passes
  (`aux_pass`) — bookkeeping passes are not user reprocessing.
- **Frontend changes are static**: bump the service-worker/chat.html cache
  version on every deploy; the served mirror lives in `endpoints/web/static/`.
- Public repo: `Ready-Art/tabbyAPI-Fork`, branch **`ReadyArt`**. Push only on
  the maintainer's confirmation or an explicit push order. Stage by name.

## Topic files

| Topic file | Read it when |
|------------|--------------|
| [`task-index.md`](docs/agents/task-index.md) | you know WHAT to change and need the files. |
| [`backend-exllamav2.md`](docs/agents/backend-exllamav2.md) | touching `backends/exllamav2/model.py`, `vision.py`, `grammar.py`, `utils.py` — load, env mapping, cache creation, params. |
| [`scheduler-and-prompt-cache.md`](docs/agents/scheduler-and-prompt-cache.md) | touching `fork_generator.py` — batch scheduler, slots, prompt cache stores, reuse/restore/offload, reprocess gate, MP MTP job loop. |
| [`endpoints-and-parsing.md`](docs/agents/endpoints-and-parsing.md) | touching `endpoints/OAI/*` (chat render, Muse/Gemma-4 parsers, tool formats), Kobold, core admin. |
| [`config-and-web.md`](docs/agents/config-and-web.md) | touching `common/config_models.py`, `tabby_config.py`, `config_sample.yml`, `endpoints/web/` (chat frontend, MCP bridge, sync), templating, sampler overrides. |
| [`tests.md`](docs/agents/tests.md) | you need to verify a change — python + .mjs tests, live-server probes. |

## Setup and tests (quick reference)

```sh
pip install -r requirements.txt          # base (NOT the cu12/cu13 extras —
                                         # those pin upstream exllamav2)
# the exllamav2 fork is editable-installed separately (see its AGENTS.md)
python main.py                           # serves with config.yml
python -B tests/test_batch_scheduler_pending.py   # example CPU test
node tests/test_chat_fork.mjs                     # example frontend test
```

Python 3.12; the engine stack (torch/FlashInfer/FA2) comes from the exllamav2
fork's environment. GPUs are serialized on the maintainer's rig — never launch
a second server while one is running, and never kill the maintainer's server.

## Maintaining this doc set

When a change touches a module, update the topic file that owns it (and only
that file). Add a row to `task-index.md` when a new kind of task becomes
possible. Keep this hub under ~10,000 characters and topic files under ~24,000;
split along module lines rather than appending prose. Do not re-merge into one
big document.
