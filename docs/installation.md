# Installation

Two install paths: the **ReadyArt fork path** (Linux multi-GPU / MTP, or Windows single-GPU) and the **upstream-style path** (start scripts, single GPU, upstream exllamav2/exllamav3 wheels). The fork path is what this branch is optimized for — it requires the [ReadyArt exllamav2 fork](https://github.com/Ready-Art/exllamav2-Fork) built from source, FlashInfer and Flash-Attention 2.

Built and tested on RTX 3090 (sm86); other GPUs are untested.

## Requirements (fork path, Linux)

- **Python 3.12** — [uv](https://docs.astral.sh/uv/getting-started/installation/) installs it for you; no system Python 3.12 package is needed.
- A **CUDA build of PyTorch** plus a CUDA toolkit with `nvcc` on `PATH` (the fork compiles its CUDA extension against the installed torch).
- **FlashInfer >= 0.7.4** — a hard requirement of the fork on Linux; there is no disable switch.
- **Flash-Attention 2 — required for now even with FlashInfer**: the fork's TP / dynamic-generator paths still call flash-attn kernels directly.

Tested combination: **Python 3.12.15, torch 2.15.0+cu132, CUDA toolkit 13.5, FlashInfer 0.7.4, flash-attn 2.8.3**. Source installs of the fork are detected automatically and work with CUDA 13 torch (prebuilt upstream exllamav2 wheels are CUDA 12 only).

## Linux install (multi-GPU / MTP)

Install torch **before** building the fork — its `setup.py` compiles against the installed torch.

```bash
# 0. uv + Python 3.12 environment + CUDA 13.2 torch (tested combination).
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv venv --python 3.12
source venv/bin/activate
uv pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132

# 1. TabbyAPI (this fork)
git clone https://github.com/Ready-Art/tabbyAPI-Fork
cd tabbyAPI-Fork
uv pip install -e .

# 2. The ReadyArt exllamav2 fork, built from source for your GPU.
#    TORCH_CUDA_ARCH_LIST: "8.6" for RTX 3090, "8.9" for RTX 4090, etc.
git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
uv pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST="8.6" uv pip install -e . --no-build-isolation
cd ..

# 3. FlashInfer kernels (hard requirement; kernel wheels are CUDA/torch-version specific —
#    re-run download-kernels after every FlashInfer upgrade)
flashinfer download-kernels

# 4. Flash-Attention 2 — required for now even with FlashInfer.
#    Wheel must match Python/torch/CUDA; this one is for Python 3.12 / torch 2.15 / CUDA 13.2.
#    Other combinations: https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v1.5.0/flash_attn-2.8.3+cu132torch2.15-cp312-cp312-linux_x86_64.whl"

# 5. Model + MTP drafter
hf download ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16 \
    --local-dir models/Gemma-4-31B-IT-EXL2-6.0BPW-HB16
hf download google/gemma-4-31B-it-assistant \
    --local-dir models/gemma-4-31B-it-assistant
```

After updating the fork, rebuild it (`TORCH_CUDA_ARCH_LIST="8.6" uv pip install -e . --no-build-isolation`) and restart the server — a running server keeps the old extension until restarted. EXL2.5 checkpoints require the fork's `ReadyArt`-branch extension; see [Configuration — EXL2.5](configuration.md#exl25-models).

**CUDA allocator:** the fork TP backends (`sp`/`mp`) force PyTorch's **native** caching allocator. `cudaMallocAsync` corrupts whole-step CUDA-graph replay and breaks MP's IPC worker pipes, so TabbyAPI overrides `PYTORCH_CUDA_ALLOC_CONF` to `backend:native` for these backends even if it is preset in your environment. Do not force `cudaMallocAsync` back on for the fork TP path.

## Windows (single-GPU)

The fork installs and runs on Windows for **single-GPU inference** (MTP drafting and INT8 KV included). FlashInfer ships Linux-only wheels (its `nccl-extensions` dependency has no Windows distribution), so the fork skips it there and attention uses flash-attn / pure-torch fallbacks. **MP/TP multi-GPU, PCIe P2P, DFlash and the MTP draft CUDA graphs are Linux-only** (NCCL / CUDA IPC). Use `tp: none` (the default) in `config.yml`.

Prerequisites: Python 3.12, Visual Studio 2022 Build Tools (C++ workload), a CUDA toolkit matching your torch build (`nvcc` on `PATH`). Do **not** install Python from the Microsoft Store — it breaks pip.

```powershell
# 0. Python 3.12 environment + CUDA torch for Windows (pinned to match the FA2 wheel below)
uv venv venv --python 3.12
venv\Scripts\activate
uv pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 1. TabbyAPI (this fork)
git clone https://github.com/Ready-Art/tabbyAPI-Fork
cd tabbyAPI-Fork
uv pip install -e .

# 2. The ReadyArt exllamav2 fork from source (NOT the upstream wheel — the fork's
#    features live in its source tree). "8.6" = RTX 3090; use your arch.
git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
uv pip install -r requirements.txt
set TORCH_CUDA_ARCH_LIST=8.6
uv pip install -e . --no-build-isolation
cd ..

# 3. Flash-Attention 2 Windows wheel (must match Python/torch/CUDA). Without it,
#    attention falls back to slower pure-torch kernels. Other combinations:
#    https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.6/flash_attn-2.8.3+cu128torch2.9-cp312-cp312-win_amd64.whl"

# 4. Model + MTP drafter, then run
hf download ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16 --local-dir models/Gemma-4-31B-IT-EXL2-6.0BPW-HB16
hf download google/gemma-4-31B-it-assistant --local-dir models/gemma-4-31B-it-assistant
python main.py
```

Do **not** run `flashinfer download-kernels` on Windows (FlashInfer is not installed there). head_dim-512 layers (Gemma-4 global attention) use the pure-torch fallback on Windows — expect slower prefill/decode than the Linux FlashInfer path. MTP runs eagerly (no draft graph).

If a dependency fails to build a wheel on Windows, install [VS Build Tools](https://aka.ms/vs/17/release.ltsc.17.8/vs_buildtools.exe) (C++ workload) and build locally; open an issue naming the package.

## First run

1. Copy `config_sample.yml` to `config.yml` and set `model.model_name` (a directory under `model_dir`). If the defaults are fine you do not need a config file at all — see [Configuration](configuration.md).
2. Start the server: `python main.py` (fork multi-GPU launch: `NCCL_P2P_LEVEL=PXB EXL2_MTP_DRAFT_GRAPH=1 python main.py`).
3. The console prints the generated API and admin keys on first start (stored in `api_tokens.yml`). Point a client at `http://localhost:5000/v1` — see [Usage](usage.md).

## Downloading models

Built-in HuggingFace downloader, via terminal or API:

```bash
# Via the start script (upstream path), with a branch/revision:
.\Start.bat download turboderp/Qwen2.5-VL-7B-Instruct-exl2 --revision 4.0bpw

# Gated repos need a HuggingFace access token:
.\Start.bat download meta-llama/Llama-3.1-8B --token <token>

# Or the hf CLI directly (fork path examples above):
hf download <repo> --local-dir models/<name>
```

`main.py` can also trigger the downloader; `.\Start.bat download --help` lists options. The admin-key-protected `POST /v1/download` endpoint does the same over the API. ReadyArt pre-quantized checkpoints live under [huggingface.co/ReadyArt](https://huggingface.co/ReadyArt).

## Upstream-style install (single GPU, start scripts)

For the classic TabbyAPI experience without the fork:

1. `git clone https://github.com/Ready-Art/tabbyAPI-Fork && cd tabbyAPI-Fork`
2. Run `start.bat` (Windows) or `start.sh` (Linux) and follow the prompts — a venv is created and dependencies installed. The scripts detect uv and conda environments.
3. Or manually: create a venv, then install the pyproject feature for your GPU library:
   - CUDA 12.x: `pip install -U .[cu12]`
   - CUDA 13.x (exllamav3 only, Python 3.12+): `pip install -U .[cu13]`
   - ROCm: `pip install -U .[amd]`
4. Start with `start.bat`/`start.sh` or `python main.py`.

CUDA/ROCm are not separate prerequisites — torch installs them. If you hit DLL load failures, install the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) system-wide; see [Troubleshooting](troubleshooting.md).

**Updating:** run `update_scripts/update_deps` (dependencies only) or `update_scripts/update_deps_and_pull` (deps + latest commit), or manually `pip install -U .[cu12]` / `.[cu13]` / `.[amd]`. If you installed a **custom exllamav2 wheel** (the fork), use `pip install .` or the `--nowheel` flag when updating — a GPU-feature upgrade overwrites your custom wheel.

## Where next

- [Configuration](configuration.md) — config.yml, the multi-GPU example, recommended launch.
- [Model Support](model-support.md) — which models to run and their drafters.
- [Usage](usage.md) — endpoints, keys, clients.
- [Troubleshooting](troubleshooting.md) — install and runtime issues.
