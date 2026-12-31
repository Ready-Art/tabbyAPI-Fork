# ReadyArt TabbyAPI

The serving layer for the [ReadyArt ExLlamaV2 fork](https://github.com/Ready-Art/exllamav2-Fork) — an OpenAI- and Kobold-compatible FastAPI server built on upstream TabbyAPI. It loads EXL2 and EXL2.5 quantized checkpoints, serves chat completions, completions, embeddings and reranking, and exposes the fork's multi-GPU and speculative-decoding paths through a stable API: any OpenAI-compatible client works unchanged.

The fork integration is the point of this branch. Multiprocess tensor parallelism (`mp`) runs one worker process per GPU with custom PCIe P2P collectives; MTP, DFlash/DFlash2 and EAGLE speculative decoding ride on top, with whole-step TP CUDA graphs and a whole-window drafter graph. Quantized KV caches (fp16/int8/q6/int4, per side, separate sliding-window rings), weight-only lm_head and drafter quantization, MoE expert offload and a multi-tier prompt cache (VRAM rows → host RAM → SSD/HDD) fit long contexts and concurrent conversations into modest VRAM. A priority scheduler with shortest-first admission, mid-prefill preemption and reprocess-abuse penalties keeps shared-API serving fair. Reasoning and tool parsing is built in for the Gemma-4, Muse, Mistral and Qwen families — no modified Jinja templates — alongside JSON-schema/regex/EBNF structured output, a reasoning budget with a thought-loop guard, and proactive sampler bans (`ban_regex`, `ban_slop`) that work on the speculative path.

Around the API sit a public landing page with live statistics and self-serve API-key registration (proof-of-work, manual admin approval, per-key abuse limits), the `/chat` browser app (roleplay + assistant modes, a static mirror of the Chat-Frontend repo), authenticated TTS and ComfyUI proxies, an MCP bridge for agentic tool use, and opt-in BeaverNet sharing over one outgoing WebSocket — no open port, no tunnel.

Model status: **Gemma-4-31B-IT**, **Muse-Glimmer-1.5-30B** and **Mistral-Medium-3.5-128B** (with EAGLE speculative decoding) are fully supported. **Qwen3.8-27B** works and is coherent, but it is not fast — its hybrid verify forward dominates the MTP round. All other architectures (Qwen3.8-Flash-Next, Gemma-4-26B-A4B-it, NemoChonk-Nano-95B, Qwen4-Exp, …) are experimental and not finished; other EXL2 models should work but are untested. Built and tested on RTX 3090 (sm86); other GPUs are untested. The primary optimized path is MP + CUDA graphs + MTP; `sp`, `native` and non-MTP decoding are secondary.

This project is rolling release — a hobby project, not production-hardened. Expect bugs and breaking changes; dependencies may need reinstalling down the line.

**LICENSE:** all code in this repository is **AGPLv3**. See [License & Credits](docs/license-and-credits.md).

---

## 🚀 Quick Start

1. **Install** — Python 3.12 via uv, a CUDA torch build, this repo, the exllamav2 fork built from source, FlashInfer and Flash-Attention 2:

   ```bash
   uv venv venv --python 3.12 && source venv/bin/activate
   uv pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132
   git clone https://github.com/Ready-Art/tabbyAPI-Fork && cd tabbyAPI-Fork
   uv pip install -e .
   ```

   The fork build, FlashInfer kernels and the FA2 wheel are mandatory — full commands (Linux and Windows single-GPU) in [Installation](docs/installation.md).
2. **Configure** — copy `config_sample.yml` to `config.yml`, set `model.model_name` to a directory under `models/`, and pick a drafter. The [Configuration](docs/configuration.md) page has a working multi-GPU example; [Model Support](docs/model-support.md) lists what to run and how.
3. **Run** — launch with P2P and the drafter graph enabled:

   ```bash
   NCCL_P2P_LEVEL=PXB EXL2_MTP_DRAFT_GRAPH=1 python main.py
   ```

   The `NCCL_P2P_LEVEL` value depends on your GPU topology — see the recommended-launch notes in [Configuration](docs/configuration.md).
4. **Use** — point any OpenAI-compatible client at `http://localhost:5000/v1`, or open `/` for the landing page and `/chat` for the browser app. [Usage](docs/usage.md) covers the endpoints, authentication, model loading and thinking controls; [Web Frontend](docs/web-frontend.md) covers the pages and key registration.

---

## 📚 Documentation Map

The README is a master index: each topic lives in its own file under [`docs/`](docs/), so you can read only the page you need.

### Getting started

| Page | What it covers |
|------|----------------|
| [Installation](docs/installation.md) | Linux uv/torch/fork/FlashInfer/FA2 install, the tested software combination, Windows single-GPU install and its limits, model downloads, first run, updating |
| [Configuration](docs/configuration.md) | The `config.yml` blocks, a working multi-GPU + MTP example, the recommended launch, EXL2.5 auto-detection, the config→env mapping rule |
| [Usage](docs/usage.md) | OpenAI/Kobold API usage, authentication, model load/unload and inline loading, chat templates, `enable_thinking`/`reasoning_effort`, HuggingFace downloads, clients |
| [Model Support](docs/model-support.md) | The support matrix and per-model serving notes: Gemma-4-31B, Muse-Glimmer, Mistral-Medium-3.5-128B, Qwen3.8-27B, experimental architectures |
| [Web Frontend](docs/web-frontend.md) | Landing page, live stats, key registration and per-key limits, the `/chat` app, community model switching, encrypted sync, `web:` customization |

### Serving features

| Page | What it covers |
|------|----------------|
| [Speculative Decoding](docs/drafting.md) | The MTP verify/accept protocol, draft CUDA graphs, distributed drafter head + cross-attention, INT8/Q6/INT4 drafter weights and KV, sparse draft head, DFlash/DFlash2, EAGLE, built-in MTP |
| [KV & Weight Quantization](docs/kv-and-quantization.md) | Quantized KV per side + separate SWA rings, weight-only lm_head, per-layer requantization, MoE expert offload, the unified paged KV pool, quick-config table |
| [Prompt Cache & Scheduler](docs/prompt-cache-and-scheduler.md) | Multi-batch slots, append-only reuse and cross-slot cloning, RAM/DISK/V2 cold tiers, duplicate suppression, priority admission, preemption, the full-prefill cap, `cache_salt` isolation |
| [Reasoning & Tool Calling](docs/reasoning-and-tools.md) | `reasoning_content` parsing, `reasoning_effort` aliases, the reasoning budget and thought-loop guard, tool formats (gemma4/muse/mistral/…), structured output on MP + MTP |
| [Sampling](docs/sampling.md) | Sampler overrides, `ban_regex` proactive masking, `ban_slop` Aho-Corasick lists, DRY, the full sampler list, sampling seed |
| [Auxiliary Services](docs/auxiliary-services.md) | Multi-user API keys, EmbeddingGemma-2 embeddings, cross-encoder rerank, Gemma-4 vision, TTS and ComfyUI proxies, the MCP bridge and Open Terminal |

### Operations

| Page | What it covers |
|------|----------------|
| [Server Options](docs/server-options.md) | Network/auth/logging/developer option tables, model/draft/LoRA load options, memory options, SSE keep-alive, request-source logging |
| [Sharing](docs/sharing.md) | BeaverNet (built-in, opt-in, outgoing WebSocket), AI Horde, ngrok/cloudflared/Tailscale |
| [Troubleshooting](docs/troubleshooting.md) | Common issues, VRAM watch/census diagnostics, prefill transfer-vs-stall tracing, debug flags |
| [Environment Variables](docs/environment-variables.md) | The config→env mapping, tabby-side `EXL2_*` knobs; the complete fork table lives in the exllamav2-Fork repo |

### Project

| Page | What it covers |
|------|----------------|
| [License & Credits](docs/license-and-credits.md) | AGPLv3, upstream TabbyAPI credits, third-party projects |

---

## 🏗 At a Glance

One FastAPI process owns the HTTP surface and the scheduler; on the `mp` backend each GPU additionally runs a worker process holding its weight shard and KV slice. Generation requests flow through the async fork generator — prompt-cache reuse, priority admission and the MTP accept walk happen there — before reaching the container and the fork's tensor-parallel runtime.

```
HTTP clients (OpenAI / Kobold / browser)
        │
        ▼
FastAPI endpoints ─ /v1/chat/completions, /v1/completions,
        │           /v1/embeddings, /rerank, /v1/model/*, / + /chat
        ▼
ExLlamaV2ForkGeneratorAsync ─ async scheduler + prompt cache
        │                     (VRAM rows → RAM → disk tiers),
        │                     priority admission, MTP accept walk
        ▼
ExllamaV2Container ─ model load, TP layout, LoRA, sampling
        │
        ▼
ReadyArt exllamav2 fork
  TPProcessGroup ─ MP workers, PCIe P2P / NCCL collectives
  MTP / DFlash / EAGLE draft drivers ─ CUDA graphs
  FlashInfer attention ─ quantized-KV kernels
```

Auxiliary containers (embeddings, rerank, vision) serve concurrently on CPU-first backends; the TTS/ComfyUI proxies and MCP bridge forward to internal services behind per-key gates — [Auxiliary Services](docs/auxiliary-services.md).

---

## 🧑‍💻 Contributing

- **Developers / LLM agents:** start at [`AGENTS.md`](AGENTS.md) — the short hub of rules that apply to every change, with a table pointing into [`docs/agents/`](docs/agents/) for the code you are editing.
- **Tests:** run from the repository root — `python -B tests/test_x.py` for Python suites, `node tests/test_x.mjs` for the browser-logic suites.
- **Issues and PRs:** open them against the `ReadyArt` branch on this repo (API integration) or the [exllamav2 fork](https://github.com/Ready-Art/exllamav2-Fork) (kernels/drivers). Describe what and why.

---

## 📜 License

All code in this repository is **AGPLv3**. See [`LICENSE`](LICENSE) for the full text and [License & Credits](docs/license-and-credits.md) for the upstream TabbyAPI credits (kingbri, Splice86, turboderp) and the third-party projects this server builds on.

---
