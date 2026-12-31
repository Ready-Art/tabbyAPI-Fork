# Configuration

TabbyAPI is configured through `config.yml`. **A config file is optional** — every key has a built-in default; if the defaults are fine you do not need one. To override them, copy `config_sample.yml` to `config.yml` and uncomment what you need. **[`config_sample.yml`](../config_sample.yml) is the authoritative reference**: every key carries a descriptive comment, and it tracks the code ahead of these pages.

CLI arguments exist too, but they *override* config.yml rather than replace it — booleans behave differently from other programs (to turn a config `true` off, pass `--gpu_split-auto False`). Some complex options have no CLI form.

## The blocks at a glance

| Block | Purpose | Details |
|---|---|---|
| `network` | Host/port, auth, SSE keep-alive, endpoint gates, API servers | [Server Options](server-options.md) |
| `logging` | Request summaries, HTTP access lines, file tee, usage aggregation | [Server Options](server-options.md) |
| `model` | Model load: context, cache, TP backend, GPU split, KV precision, scheduler, prompt-cache tiers | below + [Server Options](server-options.md) |
| `draft_model` | Speculative decoding: mode, drafter, window, draft graphs, drafter quantization | [Speculative Decoding](drafting.md) |
| `lora` | LoRA directory, combine-mode stack, per-request routing | [Server Options](server-options.md) |
| `embeddings` / `rerank` / `vision` | Concurrent auxiliary models (CPU-first, optional GPU offload) | [Auxiliary Services](auxiliary-services.md) |
| `sampling` | Override preset, `ban_regex`, `ban_slop` (+ file merges) | [Sampling](sampling.md) |
| `memory` | Recurrent-cache sysmem cap, CUDA allocator choice | [Server Options](server-options.md) |
| `developer` | Unsafe launch, streaming disable, process priority, seqlog | [Server Options](server-options.md) |
| `beavernet` | Opt-in sharing over an outgoing WebSocket | [Sharing](sharing.md) |
| `web` | Landing page, registration, themes, model voting, sync | [Web Frontend](web-frontend.md) |
| `limits` | Default per-key abuse limits | [Web Frontend](web-frontend.md) |
| `proxy` | TTS + ComfyUI service proxies | [Auxiliary Services](auxiliary-services.md) |
| `mcp` | MCP bridge for the chat assistant | [Auxiliary Services](auxiliary-services.md) |

Model-load keys are **ephemeral**: they apply at initial load and to API load requests only if listed in `model.use_as_default`. Per-model defaults can also live in a `tabby_config.yml` inside the model directory — see [Usage — inline loading](usage.md#inline-loading).

> **Sampler warning:** `config_sample.yml` ships a `safe_defaults` override preset because many frontends send no sampler settings. If you are testing metrics or experimenting, remove `safe_defaults` from `sampling.override_preset` — see [Sampling](sampling.md).

## Example: multi-GPU + MTP (Gemma-4)

A working `config.yml` for Gemma-4-31B-IT on four 24 GB cards — MP tensor parallelism, MTP drafting, 160k context, thinking and tool calls enabled. Model paths are relative to `model_dir`; point them at your own directories.

```yml
network:
  host: 127.0.0.1                 # 0.0.0.0 to accept remote clients
  port: 5000
  disable_auth: false

memory:
  cuda_malloc_async: true         # NOTE: the fork TP backends force the native allocator
                                  # regardless (cudaMallocAsync corrupts TP CUDA-graph replay)

model:
  model_dir: models
  model_name: Gemma-4-31B-IT-EXL2-6.0BPW-HB16
  backend: exllamav2
  max_seq_len: 160000
  cache_size: 160000              # per-row KV depth; the recommended launch below uses 32768
  chunk_size: 2048
  tensor_parallel: true
  tensor_parallel_backend: mp     # one worker process per GPU (the primary tested path)
  gpu_split: [22, 22, 22, 22]     # GiB per GPU (4× 24 GB RTX 3090)
  tp_graphs: true                 # whole-step TP CUDA graphs
  reasoning: true                 # Gemma-4 thought-channel tags are auto-detected
  tool_format: gemma4             # also auto-detected for Gemma-4

draft_model:
  draft_model_dir: models
  draft_mode: mtp
  draft_model_name: gemma-4-31B-it-assistant
  draft_num_tokens: 3             # MTP verify window width (good default for prose)
  draft_device: 0
```

The `mp` backend requires an **fp16 lm_head — use an HB16 quant** (`-hb 16`); quantized HB8/HB6 heads cannot be vocab-sharded and fail at load. Sliding-window models (Gemma-4, Muse) must use `sp` or `mp` — the paged `native` TP kernel has no sliding-window support (TabbyAPI auto-switches to `sp` with a warning). GPU count: 2/3/4 validated for Gemma-4; 5+ is limited by the 4 KV heads on its full-attention layers — see [Model Support](model-support.md).

## Recommended launch

```bash
NCCL_P2P_LEVEL=PXB EXL2_MTP_DRAFT_GRAPH=1 python main.py
```

with `gpu_split: [22, 22, 22, 22]`, `cache_size: 32768`, `chunk_size: 2048`, `draft_num_tokens: 3`, `max_batch_size: 1`.

- `NCCL_P2P_LEVEL=PXB` enables PCIe peer-to-peer across the PCI switch on the tested box. **The right value depends on your topology** — `PXB`/`PHB`/`SYS`/`NODE` describe how far apart the GPUs are (see the NCCL docs); on an NVLink rig you would not need this.
- The fork's custom P2P collective kernel probes `canAccessPeer` and falls back to NCCL automatically when peer access is unavailable. **Machines without P2P work:** forcing `EXL2_TP_P2P=0` (pure NCCL) runs the MP path correctly — plain decode and MTP, short and long context — at lower throughput than the P2P kernel.
- `EXL2_MTP_DRAFT_GRAPH=1` (the config default `draft_model.mtp_draft_graph: true`) captures the whole draft window into one CUDA graph; eager drafting is the automatic fallback if capture fails.

For concurrent serving, raise `max_batch_size` (experimental multi-batch on MP + MTP) and add the prompt-cache tiers and scheduler options — see [Prompt Cache & Scheduler](prompt-cache-and-scheduler.md).

## EXL2.5 models

Checkpoints converted with the fork's **EXL2.5** format (uniform-bit fast path, optional Hadamard/AWQ) load automatically — the format tags are self-describing in the safetensors, so **no config switch is needed**; point `model_name` at the directory like any EXL2 model.

- The exllamav2 fork CUDA extension must be built from the `ReadyArt` branch (the fast-path kernels live there). Classic mixed-bpw EXL2 tensors run on the original kernel unchanged; both kinds can coexist in one model. Hadamard/AWQ tensors always use the fast path — the loader aborts loudly rather than run them on the legacy kernel.
- Convert with the fork's `convert.py` (`-x25u 6 -x25h -x25a` for the quality preset; `-hb 16` for the fp16 head MP requires). Use a **fresh work dir per job** — resuming an interrupted conversion can corrupt the calibration trajectory. Early EXL2.5 checkpoints (converted before the format was finalized) should be re-converted. Several conversions can run in parallel on separate GPUs from one venv.
- `EXL2_EXL25=0` is an A/B kill switch for *plain uniform* tensors only — it cannot disable had/awq tensors and is not a fix for a broken checkpoint.

Format rules and conversion flags: the [exllamav2-Fork README](https://github.com/Ready-Art/exllamav2-Fork#exl25-quantization-format).

## Config → environment mapping rule

Many fork features are exposed as `EXL2_*` environment variables, and `config.yml` keys map onto them. The mapping follows one rule:

- **Config fields default to `None` (unset).** The mapping only writes an env var for a key that is **explicitly present** in your config — an explicit config value wins over a launch-time env var (*explicit-set-wins*).
- **When the config key is absent, the env var survives** — launch-time `EXL2_*` settings apply unchanged. This is what makes `EXL2_KV=int8 python main.py` work without touching config.yml, and what lets a config override it later.

So: set a knob in **either** place, not both; if both are set, the explicit config value wins. The tabby-side knobs are documented in [Environment Variables](environment-variables.md); the complete `EXL2_*` table is canonical in the [exllamav2-Fork docs](https://github.com/Ready-Art/exllamav2-Fork/blob/ReadyArt/docs/environment-variables.md).

One exception to keep in mind: the fork TP backends force `PYTORCH_CUDA_ALLOC_CONF=backend:native` regardless of presets (see [Installation](installation.md#linux-install-multi-gpu--mtp)).

## Related

[Installation](installation.md) · [Server Options](server-options.md) · [Model Support](model-support.md) · [Speculative Decoding](drafting.md) · [Environment Variables](environment-variables.md)
