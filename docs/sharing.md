# Sharing Your Instance

Three ways to expose a local instance without paying for a domain and a complicated reverse proxy: the built-in **BeaverNet** agent (no tunnel at all), classic tunnels (**ngrok**, **cloudflared**), and a private mesh (**Tailscale**). Plus **AI Horde** for crowdsourced compute.

## BeaverNet (built-in, opt-in, no tunnel needed)

[BeaverNet](https://net.beaverai.org) is a community pool of LLM compute: people with spare GPUs serve models, and callers use them through one OpenAI-compatible API. This fork has the provider agent **built in** — the server connects *out* to BeaverNet over one WebSocket (`wss://net.beaverai.org/v1/agent`, subprotocol `beavernet-agent.1`) and answers requests locally through the same ASGI app uvicorn serves. Nothing on your machine listens for connections; **no public URL, tunnel or open port is needed**.

> **Status: untested against the live BeaverNet service.** The agent is implemented against BeaverNet agent protocol v1 and verified with a local mock-server test suite (handshake, framing, streaming, cancel, drain, reconnect, close codes, registration). It should be wired in correctly, but the first live connection is the real validation — **run it with an unlisted model first**.

To enable:

1. Create an account at [net.beaverai.org/account](https://net.beaverai.org/account) and copy your API key (`bn-…`). Treat it like a password: anyone holding it can use your account.
2. Add to `config.yml`:

   ```yaml
   beavernet:
     enable: true
     api_key: bn-your-key-here
   ```

3. Restart the server. On connect, the agent creates (or reattaches to) an *upstream* in your account and, with `auto_register: true` (default), selects the loaded model on it **unlisted** — private, nobody can call it yet. The upstream id is remembered in `beavernet_state.json` next to config.yml.
4. Open the [dashboard](https://net.beaverai.org/dashboard) to see the connection, run a **capability check** (a few dozen short test generations — uses your GPU), and flip **Listed** when you want the model public. Listed models are callable by anyone as `<your-account-name>/<model>`.

Options (all under `beavernet:`):

| Key | Default | Effect |
|---|---|---|
| `enable` | false | Sharing on/off. Off = no connection is made. |
| `api_key` | — | Your account key. Only ever sent in the connection handshake, never in a URL. |
| `url` | `wss://net.beaverai.org/v1/agent` | Agent endpoint (override for testing only). |
| `max_inflight` | 8 | Requests BeaverNet may have in flight (1–64). Enforced **locally** as a BeaverNet-only admission cap: agent-routed jobs are limited to `min(max_inflight, max_batch_size-1)` concurrent, so at least one batch slot is always free for your local requests — public BeaverNet traffic can't starve you (needs `max_batch_size>=2` to serve BeaverNet alongside local). Beyond capacity, requests queue inside tabbyAPI as usual. |
| `auto_register` | true | Select the loaded model automatically; re-checks every 60 s so model swaps stay in step. |
| `listed` | false | Register as publicly callable. Leave off while developing; listing is your choice. |
| `max_reprocess_tokens` | 0 | BeaverNet-only full-reprocess cap (0 = fall back to `model.max_reprocess_tokens`). From-scratch prefills over the cap are rejected for agent-routed requests only; partial reuse/continuations never gated. |
| `max_seq_len` | 0 | BeaverNet-only total-context limit (prompt + generation), **unified K/V cache only** (`model.unified_kv_cache`). 0 = use `model.max_seq_len`. When > 0, agent-routed lineages draw from the *same* shared pool but are capped at this depth — they allocate fewer pages and can't crowd out your main slots' full context (no extra VRAM). Over-cap prompts are rejected (HTTP 400 `context_length_exceeded`); generation is clamped to fit. Main slots keep `model.max_seq_len`. |
| `new_upstream` | false | Always create a new upstream instead of reattaching (use if the upstream is connected from another machine). |

How it works and what it can touch:

- Served paths: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /v1/model`, `GET /props`, `POST /v1/token/encode` — the same handlers uvicorn serves, routed in-process. Streaming passes through chunk by chunk; a caller disconnect aborts generation exactly like a local client hangup.
- **The admin key is never used.** The agent authenticates with the regular **API key**, and the path whitelist above is all BeaverNet can ask for — model load/unload, downloads and other admin routes are unreachable through the connection (even with `disable_auth: true`).
- **Every request is attributable in the log:** with `logging.log_request_summary` (default on), agent-routed requests log source `BeaverNET`, local clients `direct(<address>)`, plus tool/reasoning/chat kind. [Server Options — logging](server-options.md#logging-logging).
- **Per-remote-tenant cache isolation:** the agent authenticates every remote request with the one local API key, but each remote tenant gets its own prompt-cache namespace — a token derived from the forwarded remote credential is mixed into the `cache_salt`. Remote tenants therefore share neither each other's cached prefixes nor the local key's, and a cross-tenant slot eviction tiers the previous lineage to the cold store (its next turn cold-restores instead of re-prefilling). [Prompt Cache — per-tenant isolation](prompt-cache-and-scheduler.md#per-tenant-isolation-cache_salt).
- **Chat-only sharing:** `network.disable_text_completion: true` fully disables `POST /v1/completions`; the agent stops advertising that path too.
- Reconnects are automatic (1 s backoff doubling to 30 s). BeaverNet deploys drain the connection gracefully; in-flight generations finish first. Stopping the server (or `enable: false`) disconnects the upstream; it shows as down after ~30 s and comes back on the next start.
- No new dependencies (aiohttp). The `/chat` app can also *consume* BeaverNet as a browser-direct text endpoint — that is the reverse direction, unrelated to this agent ([Web Frontend](web-frontend.md)).

Troubleshooting (log lines start with `BeaverNet:`):

- *key invalid or replaced* — get a new key from the account page and update `api_key`.
- *connected from another machine* — one upstream serves from one machine at a time; stop the other agent or set `new_upstream: true`.
- *upstream is gone* — the agent forgets the saved id and creates a fresh upstream automatically.

Protocol reference: [agent protocol](https://net.beaverai.org/docs/providers/agent-protocol), [embedding the agent](https://net.beaverai.org/docs/providers/embedding-the-agent).

## AI Horde

The [AI Horde](https://aihorde.net/) is a FOSS crowdsourced compute pool. The LLM branch uses **KoboldAI's API**, not OpenAI. Configure TabbyAPI for hosting:

1. `network.api_servers` must include `"Kobold"`.
2. Horde does not support API-key auth — set `network.disable_auth: true`.
3. Launch as normal.

Then run a worker between the Horde and your backend:

1. `git clone https://github.com/Haidra-Org/AI-Horde-Worker`
2. Copy `bridgeData_template.yaml` to `bridgeData.yaml` and adjust:
   - `api_key` — your Horde key ([register](https://stablehorde.net/register)).
   - `max_threads` — concurrent requests; higher values want a higher batch/cache size in Tabby.
   - `scribe_name` — your worker's display name.
   - `kai_url` — your TabbyAPI URL, usually `http://localhost:5000`.
   - `max_length` — max tokens per request (512 recommended).
   - `max_context_length` — set to the model's `max_seq_len`.
3. Launch `horde-scribe-bridge.bat` / `.sh`.

## Ngrok

Recommended classic tunnel — faster throughput than the alternatives, with free-tier limits.

1. Sign up and install [ngrok](https://ngrok.com/docs/getting-started/). On Windows prefer winget over chocolatey: `winget install --id=Ngrok.Ngrok -e`.
2. Start TabbyAPI.
3. In a separate terminal: `ngrok http 5000` (or your port).
4. Share the public URL it prints.

## Cloudflared

Free Cloudflare tunnel; unrestricted free URLs, slower client throughput.

1. Download the binary from [cloudflared releases](https://github.com/cloudflare/cloudflared/releases).
2. Start TabbyAPI, then `./cloudflared tunnel --url 127.0.0.1:5000`.
3. Share the provided HTTPS URL.

## Tailscale

A WireGuard-based mesh VPN — a private LAN accessible from anywhere. **Not a method for exposing your instance to the world**; use the tunnels for that.

1. Set `network.host: 0.0.0.0` (otherwise the instance is unreachable outside localhost).
2. Install the [Tailscale](https://tailscale.com/) client on host and client machines and join the same tailnet.
3. Access `http://<tailscale-ip>:5000` from any connected device.

## Related

[Server Options](server-options.md) · [Web Frontend](web-frontend.md) · [Usage](usage.md)
