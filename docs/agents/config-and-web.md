# Config, web frontend, auxiliary services

## Contents
- [Config system](#config-system)
- [Web frontend (/chat)](#web-frontend)
- [MCP / sync / auxiliary](#mcp--sync--auxiliary)
- [Common modules](#common-modules)
- [Invariants](#invariants)

## Config system

| File | Responsibility |
|------|----------------|
| `common/config_models.py` | Pydantic models: `NetworkConfig`, `ModelConfig` (ALL model.* keys: KV precision, paged pool, TP, draft, reasoning, prompt cache, priority, reprocess, offload, vision, moe_offload…), `TabbyConfigModel`. Field defaults matter — see the env-clobber pattern in [backend-exllamav2](backend-exllamav2.md). |
| `common/tabby_config.py` | `TabbyConfig`: load/validate config.yml, env interpolation. |
| `config_sample.yml` | Authoritative sample — new keys MUST be added here with comments. |
| `api_tokens_sample.yml` | API key sample (empty). |
| `sampler_overrides/` | Forced sampler override presets (`common/sampling.py` applies). |
| `templates/` | Extra jinja templates (alpaca, chatml; drop-in dir). |
| `common/templating.py` | Jinja render env, template resolution (model dir chat_template.jinja first). |
| `common/sampling.py` | `BaseSamplerRequest` (every sampler knob), `SamplerOverridesContainer`, presets, forced overrides, ban/slop config hooks. |

**The user's `config.yml` is never committed and never modified by agents.**
Read it to debug; test with it exactly (same port/auth/request shape).

## Web frontend

`endpoints/web/`:
- `router.py` — serves the `/chat` page + static mirror from `static/`
  (`_STATIC_DIR`), service worker with lifted scope, CSP connect-src allowances,
  cache-bust version strings. The frontend source of truth is the separate
  **Chat-Frontend** repo (branch main); this directory is its served mirror.
- `static/` — chat.html, JS bundles, service worker. **Every deploy bumps the
  cache version** (chat.html + SW VERSION) or clients keep stale code.
- Frontend features (roleplay builder, reputation, tags, generator, agentic
  mode, terminal/browser panels) live in the Chat-Frontend repo; server-side
  glue (auth cookies, image sync, MCP allowlist) lives here.
- `mcp.py` — open-terminal MCP bridge (REST + WebSocket terminal); allowlist
  enforced at BOTH layers (server config + bridge).
- `sync.py` — per-record image sync (fault-tolerant; one bad record must not
  abort the batch).

## MCP / sync / auxiliary

| File | Responsibility |
|------|----------------|
| `common/mcp_client.py` | MCP server connections (allowlisted URLs, timeouts, session idle). |
| `common/beavernet.py` | BeaverNet routing (own reprocess cap, registration). |
| `common/auth.py`, `key_registration.py`, `key_limits.py`, `key_usage.py` | API key auth, per-key limits/usage. |
| `common/concurrency.py` | Request concurrency / reservations. |
| `common/embedding_limiter.py`, `rerank_limiter.py`, `vision_limiter.py` | Per-service concurrency caps (NOT the gen scheduler). |
| `common/webstats.py` | Server stats / metrics surface (cache state, t/s bookkeeping). |
| `common/gen_logging.py`, `logger.py` | Request/gen logging (opt-in diagnostics). |
| `common/hot_reload.py` | Developer hot-reload (method-level Python edits without restart; load-time changes still need restart). |
| `common/downloader.py`, `model_vote.py`, `actions.py` | Model download / admin actions. |
| `common/multimodal.py`, `image_util.py` | Image fetch/processing for vision. |
| `common/hardware.py` | GPU detection / split suggestions. |

## Common modules

`common/utils.py`, `errors.py`, `networking.py`, `signals.py`, `args.py`,
`optional_dependencies.py`, `transformers_utils.py`, `health.py`,
`request_summary.py`, `embedding_stats.py` — supporting plumbing; check here
before adding a new helper (reuse first).

## Invariants

- New config key: ModelConfig field (default None for env-mapped flags) +
  config_sample.yml comment + docs/configuration.md + backend mapping (explicit-set-wins).
- Frontend deploy = static-only + cache-bust; no server restart needed.
- MCP allowlist: both layers, always; never widen silently.
- Per-key limits and aux services have their own limiters — don't couple them
  to generation admission.
- No secrets/PII in tracked files; samples ship empty.

## Tasks touching these files

| Task | Start at |
|------|----------|
| New model.* / network.* key | config_models.py + config_sample.yml + docs/configuration.md |
| /chat stale after deploy | cache version bump (chat.html + SW) |
| MCP tool blocked / allowed | mcp.py allowlist + config mcp block |
| Sampler override not applying | sampling.py forced overrides + presets |
| Auth/limit behavior | auth.py + key_limits.py + concurrency.py |
| Template render differences | templating.py + model dir chat_template.jinja |
