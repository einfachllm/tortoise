![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise

**Your own fast local AI coding assistant on NVIDIA Blackwell GPUs.** No cloud, no subscription, and your code never leaves your machine.

- **Supported hardware:** **NVIDIA DGX Spark** (Linux `aarch64`, `sm_121`) or a **Linux `x86_64` PC** with a large-memory Blackwell GPU such as an RTX PRO 6000 (`sm_120`). *(No native Windows binary — on Windows, run inside **WSL2**.)*
- **Supported models:** One `tortoise` binary runs both **`Qwen4-35B-A3B-NVFP4`** and **`Qwen3.8-Flash-Next-NVFP4`** (auto-detected from `config.json`), exposing an OpenAI-compatible API (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`) that works out of the box with coding tools and chat apps.

## Quick Start

```bash
# 1. Install
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# 2. Download the default model (~47 GB)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4

# 3. Start
tortoise-start
```

| | Qwen4-35B-A3B (default) | Qwen3.8-Flash-Next |
| :--- | :--- | :--- |
| **Memory** | ~46 GiB GPU RAM | ~86 GiB GPU RAM |
| **Context (default)** | 270,336 tokens (~264K) | 65,536 tokens (64K) |
| **Load time** | ~20 s | ~70 s |
| **Speed** | ~111–170 tok/s | ~36–43 tok/s |

Full details: [`docs/RUNNING.md`](docs/RUNNING.md)

## Supported Models (1× DGX Spark 128 GB)

| Model | Disk | GPU RAM | Load Time | Speed (`B=1` code / struct) | Best For |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B-NVFP4`** *(default)* | ~47 GB | ~46 GiB | ~20 s | **~111 / 170 tok/s** *(DFlash2)* · **245 tok/s** @ C8 | Everyday fast coding & multi-agent workflows |
| **`Qwen3.8-Flash-Next-NVFP4`** | ~136 GB | ~86 GiB *(full resident)* | ~70 s | **~36 / 43 tok/s** *(native MTP-3)* | Larger 48-layer / 512-expert model on 1 Spark |

> **How does a 136 GB model fit in 86 GiB?** Tortoise keeps the `51 GB` n-gram PLE table zero-copy `mmap`'d on NVMe, so all 24,576 routed MoE experts fit resident in unified memory with ~28–31 GiB still free. Optional `--expert-cache-gb <N>` streams cold experts from SSD if you need even more RAM headroom.

## Setup in 3 Steps

### 1. Install Tortoise

```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

If it asks you to add `~/.local/bin` to your `PATH`, open a new terminal.

### 2. Download a Model

Install the Hugging Face CLI first:

```bash
pip install -U huggingface_hub
```

**Option A — `Qwen4-35B-A3B` (recommended, fastest, ~47 GB):**

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
# Optional DFlash2 drafter (makes answers ~2x faster):
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

**Option B — `Qwen3.8-Flash-Next` (larger model, ~136 GB, built-in MTP):**

```bash
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4
```

### 3. Start Tortoise

```bash
# Start Qwen4-35B-A3B (default):
tortoise-start

# Or start Qwen3.8-Flash-Next (full resident + native MTP-3):
MODEL=flash-next tortoise-start
```

Keep that terminal open while you work. To keep Tortoise local-only (not reachable on your LAN), prefix with `HOST=127.0.0.1`.

## Connect Your App

Add an **OpenAI-compatible** provider in your app (tested with Kilo Code, OpenAI SDKs, etc.):

| Setting | Value |
| :--- | :--- |
| Base URL | `http://localhost:8089/v1` |
| API key | anything (e.g. `tortoise` — not checked) |
| Model | `qwen4-35b-a3b-nvfp4` or `qwen3.8-flash-next-nvfp4` *(auto-reported by `/v1/models`)* |

Quick test:

```bash
curl http://localhost:8089/v1/models
```

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `tortoise-start: command not found` | Open a new terminal, or run `export PATH="$HOME/.local/bin:$PATH"` |
| "Model not found" | Download isn't finished, or pass `MODEL_DIR=/your/folder tortoise-start` |
| Out of memory | Use fewer slots (`MAX_SLOTS=2 tortoise-start`), or for Flash-Next enable SSD expert tiering (`EXPERT_CACHE_GB=60 MODEL=flash-next tortoise-start`) |
| Port 8089 already in use | `PORT=9000 tortoise-start` |

## Benchmarks (`Qwen4-35B-A3B`, NVIDIA DGX Spark)

- **Single-stream (`v0.1.8`)**: **`110.6`** code / **`74.7`** prose / **`170.2`** structured tok/s · **`4,706 tok/s`** 32K cold prefill (`0.03 s` cached) · **`20.0 / 20.0`** SparkModelBench fidelity (`24/24` 2-hop needles up to 128K)
- **Multi-agent (`main`)**: **`181.8 tok/s`** at 4 agents · **`245.4 tok/s`** at 8 agents (batched DFlash2 `B<=8` + BF16 TC `M>8` LM-head + fused GDN state backup)

![Token generation: day 1 vs today](media/animations/02-token-generation-day1-vs-today.png)

Full benchmark history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

## For Developers

Tortoise (`qwen4-engine`) is a from-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine with zero Python/PyTorch/vLLM/SGLang/llama.cpp dependencies. Architecture parameters are loaded dynamically from `config.json` (`src/config.rs`), supporting both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` (`qwen4_exp`), native QSA sparse attention, Gated DeltaNet, zero-copy `mmap`'d PLE embeddings, optional SSD-tiered MoE (`--expert-cache-gb`), DFlash2, and native BF16/FP8 MTP speculative decoding.

**Requirements:** Linux (`aarch64` / `x86_64`), Blackwell GPU (`sm_121` / `sm_120`), **CUDA 13.0+** (`libcudart`, `libcublas`, `libcublasLt`).

**Build from source:**

```bash
cargo build --release
```

**Environment overrides for `tortoise-start`:** `MODEL` (`qwen4` | `flash-next`), `MODEL_DIR`, `DRAFT_DIR`, `DRAFT_K`, `MTP`, `EXPERT_CACHE_GB`, `HOST`, `PORT`, `MAX_CONTEXT`, `MAX_SLOTS`. Any extra CLI args pass straight to `tortoise --help`.

**Release verification:** GitHub Releases ship signed archives with `SHA256SUMS.txt` and keyless Cosign bundles:

```bash
cosign verify-blob \
  --bundle SHA256SUMS.txt.sigstore.json \
  --certificate-identity-regexp "^https://github.com/einfachllm/tortoise/.github/workflows/release.yml@" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## License

[Apache License 2.0](LICENSE)
