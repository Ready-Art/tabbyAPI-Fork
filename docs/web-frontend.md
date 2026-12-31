# Web Frontend

The fork ships a public web surface, all served by the same FastAPI process: a landing page at `/` (default ON) with live statistics and self-serve API-key registration, an admin console at `/admin` (admin key), and the `/chat` browser app. All page URLs are relative, so the site works via domain name, direct IP or behind a reverse proxy unchanged. Pages/assets carry strict security headers (CSP `default-src 'self'`, no cookies, no external assets). Disable everything with `web.enable: false`.

## Landing page & live stats

The landing page shows the loaded model card, serving policies and plain-language feature info, plus live statistics/graphs: CPU, GPUs, combined generation/prefill tok/s, slot activity, queue wait, KV-cache fill and RAM/disk prompt-cache fill (including the V2 HDD store when active). `web.show_stats: false` hides the graphs and makes `/v1/web/stats` answer 404.

## Key registration

Visitors can request an API key; registration is **always manually approved** by an admin at `/admin`. Anti-bot measures: hashcash **proof-of-work** (`sha256(seed:nonce)` leading zero bits, `web.pow_bits` default 18, range 8–26), a honeypot field, minimum form-fill time (`min_fill_ms`, default 3000), a per-IP daily cap (`registrations_per_ip_per_day`, default 3) and a global pending cap (`max_pending_registrations`, default 25; 429 while full).

Approved keys are **text-only** — embeddings/rerank/vision/TTS/ComfyUI/MCP access must be granted per key by an admin ([Auxiliary Services](auxiliary-services.md#multi-user-api-keys)). The registrant's IP is stored on the key once at approval, never modified by any key mutation, and appended to an append-only `key_ip_audit.jsonl` that survives key removal. Usage is timestamped per key (`key_usage.yml`, hashed key ids); unused keys auto-expire after `web.unused_key_days` (default 14, 0 = off; legacy api/admin keys never auto-remove).

Admin API (admin key): `GET /v1/web/admin/registrations`, `POST /v1/web/admin/registrations/approve|deny`, `GET /v1/web/admin/usage` (keys + usage + effective limits + registrant IP), `POST /v1/web/admin/login` (rate-limited key check for the console). Key mutations reuse `/v1/auth/keys/*`.

### Per-key abuse limits (`limits:`)

Defaults apply to user keys; each key overrides them via `POST /v1/auth/keys/limits` (stored in `api_tokens.yml`, hot-effective) or the admin console. The legacy `api_key`/`admin_key` are exempt. Rate/budget violations answer **429 + Retry-After**; size-cap violations answer **400** with OpenAI-style code `key_limit_exceeded`. Token budgets count **uncached** prompt tokens only — prompt-cache hits are free — charged at request completion when the hit count is known. Counters persist to `key_limits.yml` (60 s flush), so restarts do not reset budgets.

| Config key | Default | Per-key field | Meaning |
|---|---|---|---|
| `default_max_tokens` | 0 | `max_tokens` | Cap on generated tokens; explicit larger values rejected, auto-fill clamped. |
| `default_max_prompt_tokens` | 0 | `max_prompt_tokens` | Cap on prompt context size; larger prompts 400. |
| `default_token_budget_per_min` | 0 | `token_budget_per_min` | Uncached input tokens per rolling minute. |
| `default_token_budget_per_hour` | 0 | `token_budget_per_hour` | Uncached input tokens per rolling hour. |
| `default_rate_per_sec` | 0 | `rate_per_sec` | Generation requests per second. |
| `default_rate_per_min` | 0 | `rate_per_min` | Generation requests per minute. |
| `default_rate_per_hour` | 0 | `rate_per_hour` | Generation requests per hour. |

`0` = unlimited; `null` = fall back to the config default.

## `/chat` — the browser app

`/chat` is a fully browser-based chat client with **two modes** switched in the top bar: 🎭 **Roleplay** (characters, lorebooks, scenes) and 🤖 **Assistant** (questions, code, agentic tasks). It is a **static mirror of the [Chat-Frontend repo](https://github.com/Ready-Art/Chat-Frontend)** — frontend source changes belong there; this directory serves the built copy. Deep feature documentation lives with that repo; this is the overview.

- **Storage:** chats, characters, personas, lorebooks and generated images live **only in the browser** (IndexedDB), namespaced by a SHA-256 hash of the API key — other users cannot see them and the server stores no chat content. Optional encrypted server sync (below) is the exception.
- **Cache-optimal prompts:** stable system block (universe, narrator prompt, persona, character cards, constant lore) + append-only history. Lorebook activations insert once as permanent inline messages; dice results, cast notes and other mutable state ride ephemeral depth-0 notes appended to the final user message — never persisted — so normal turns are strict prefix extensions and reuse cached K/V. Prompt compaction is user-enabled (off by default); story continuation auto-runs at 75% context into a chained sub-chat carrying a summary + the last messages.
- **Roleplay features:** multi-character chats with dynamic emotion tags, editable narrator/system prompts, user personas, world/character/chat lorebooks (keyword + optional semantic activation), all samplers with local presets, per-chat sampling seed, thinking toggle + reasoning budget, logprob inspector, per-request `ban_regex`/`ban_slop` with opt-in presets, DnD dice rolls with binding outcomes, a knowledge base (full-context or semantic-RAG retrieval over uploaded files/directories), vision attachments, per-character TTS voices, and ComfyUI image generation (portraits/emotions, scenes, backgrounds, auto avatars, opt-in per-reply scene images; line-art style by default).
- **Worldbuilding generators:** one-shot Generate Character / Persona / Lorebook and a Scenario Builder that turns one idea into a ready-to-play chat (world + opening + optional lorebook and cast), with an optional Chaos Gacha rarity-tiered random pull as the seed. Optional structured layers: Scene Cast (client-owned join/leave schedule), RPG/Isekai/Gamer system sheets, reputation tracking — all cache-contract-safe.
- **Assistant mode:** separate workspace with markdown rendering (syntax-highlighted code, escape-first), an **agentic MCP tool loop** (tools as OAI `tools`, tool cards, append-only tool history, configurable max rounds), live tool-call progress streaming, and a read-only file viewer over MCP filesystem tools. Tools run only on the local fork endpoint. [Auxiliary Services — MCP](auxiliary-services.md#mcp-bridge).
- **Export/import:** full JSON bundles, SillyTavern-compatible character cards (JSON + PNG `chara`) and lorebooks (world-info), plus a global backup/restore of the entire app state with merge/replace and consistent id remapping. The API-key vault is never exported.
- **External chat endpoints (text only):** a Provider tab switches chat replies between **Local** (this server, all features), **BeaverNet** (`net.beaverai.org/v1`, user's own `bn-` key) and **Custom API** (any OpenAI-compatible endpoint). External options route browser-direct — this server never sees that chat text; fork-specific fields are stripped unless the endpoint is detected as the TabbyAPI fork. Embeddings/rerank/TTS/vision/image-gen always stay on this server. A standalone static deploy can log into a remote server with no same-origin backend ("Connect to server").
- **PWA:** installable on Android and iOS (manifest + service worker; API requests are never intercepted or cached; offline launch after first visit). iOS standalone storage is separate from Safari — log in once inside the installed app.
- **Themes:** dark (default), light and winter, selectable per device and shared across landing/admin/chat.

### Community model switching

Users can change the served model **without a server restart**: the switch drains jobs, unloads the current container (TP workers included) and loads the new one in-process; a failed load rolls back automatically. Every switch loads with the **live server config as baseline** plus the target model dir's `tabby_config.yml` overrides (`model:`/`draft_model:` sections; `null` values win, so a model can disable drafting).

- **Admin** (`/admin` → Model switching card, `POST /v1/web/admin/switch`): switch at any time; can cancel an open vote. **Per-model load configs:** a YAML editor per model (start-from-server-config, validation, effective-settings summary) saved as `tabby_config.yml` — `GET/POST /v1/web/admin/model_config`.
- **Community gate:** users may only propose/vote models that have a saved per-model config — unprepared models (wrong split/cache/drafter → OOM) stay out of community reach until an admin prepares them.
- **Users:** propose once per `web.vote_cooldown` (default 1 h). If no other user is active (any API request within `web.vote_active_window`, default 10 min) the proposal applies immediately; otherwise a vote opens and a **strict majority** of the active-user snapshot (proposer auto-yes) must agree within `web.vote_duration` (default 5 min). Only snapshot-active users may vote; anonymous visitors watch but never propose/vote. Both pages poll `GET /v1/web/vote` and show banners while a vote is open, the switch runs, and when it resolves. `web.vote_enable` (default true); state is in-memory (restart resets it).

### Encrypted server sync (optional)

An optional login mode keeps an **end-to-end-encrypted** copy of the full library on the server and auto-syncs across devices. Login needs API key + a **mandatory passphrase, entered each session and never stored**. Crypto is a post-quantum hybrid: a random 256-bit DEK encrypts every record with **AES-256-GCM**, hybrid-wrapped under both an **Argon2id** passphrase KEK (64 MiB / 3 passes / 1 lane) and **ML-KEM-1024** (FIPS 203). The server stores only opaque ciphertext + a public salt under `<web.sync_dir>/<sha256(key)>/`; it sees blob counts/sizes, not content or structure. Sync is last-write-wins per record with tombstones; credentials-bearing prefs are never synced. **Forgotten passphrase = cloud data unrecoverable** (admin sync-reset to re-enroll).

- Config: `web.sync_enable` (default true), `web.sync_dir` (default `sync_store`), `web.sync_default_quota_mb` (default 1024). Per-key quota via `POST /v1/auth/keys/sync-quota` (0 = unlimited); over-quota PUTs answer 507. Requires `web.enable` and a secure context (HTTPS/localhost).
- Admin maintenance (hot): `POST /v1/auth/keys/sync-clear` deletes cloud data but keeps salt + keyring; `POST /v1/auth/keys/sync-reset` deletes data **and** salt + keyring so a forgotten passphrase can be re-enrolled. Both irreversible.
- A banned key cannot log in (clear 403) until the ban is lifted.

## `web:` customization keys

| Key | Default | Effect |
|---|---|---|
| `enable` | true | Serve `/` and the `/v1/web/*` endpoints. |
| `title` | TabbyAPI | Page title (header + browser tab). |
| `tagline` | "" | Short tagline under the title. |
| `announcement` | "" | Announcement banner (plain text, never HTML). |
| `discord_url` | "" | Discord invite on the registration card (https only). |
| `accent_color` | #e8a33d | Theme accent, hex #rrggbb. |
| `background_video` | "" | Landing background video: empty = bundled loop, `off` = none (poster shows), or a same-origin path/URL. |
| `background_poster` | "" | Poster/fallback still (same-origin); also the static background when video is `off`. |
| `logo` | "" | Landing logo + favicon (same-origin); empty = bundled mark. |
| `footer` | "" | Footer text. |
| `show_stats` | true | Live statistics; false → `/v1/web/stats` 404. |
| `registration_enable` | true | Registration form + submit/challenge endpoints. |
| `pow_bits` | 18 | PoW difficulty (leading zero bits, 8–26). |
| `max_pending_registrations` | 25 | Global unreviewed cap (429 while full). |
| `registrations_per_ip_per_day` | 3 | Submissions per IP per 24 h. |
| `min_fill_ms` | 3000 | Minimum form-fill time; faster = bot. |
| `unused_key_days` | 14 | Auto-remove unused user keys (0 = off). |
| `trust_proxy` | false | Trust X-Forwarded-For for IP rate limits. ONLY behind a trusted proxy that overwrites the header. |
| `regex_descriptions` | [] | Owner-written summaries for `sampling.ban_regex`, shown instead of raw patterns. |
| `vote_enable` / `vote_active_window` / `vote_duration` / `vote_cooldown` | true / 600 / 300 / 3600 | Community model switching (above). |
| `sync_enable` / `sync_dir` / `sync_default_quota_mb` | true / sync_store / 1024 | Encrypted sync (above). |

## Related

[Server Options](server-options.md) · [Auxiliary Services](auxiliary-services.md) · [Sharing — BeaverNet](sharing.md) · [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md) · [Chat-Frontend repo](https://github.com/Ready-Art/Chat-Frontend)
