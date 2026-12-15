![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise

**Your own fast local AI coding assistant on NVIDIA Blackwell GPUs.** No cloud, no subscription, and your code never leaves your machine.

- **Supported hardware & OS:** **NVIDIA DGX Spark** (Linux `aarch64`, `sm_121`), **Linux `x86_64`** with a large-memory Blackwell GPU such as an RTX PRO 6000 (`sm_120`), or **Windows via WSL2** (no native Windows binary).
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
| **Memory** | ~47 GiB GPU RAM | ~97 GiB GPU RAM *(with DFlash2 + 16K prefill)* |
| **Context (default)** | 270,336 tokens (~264K) | 65,536 tokens (64K) |
| **Load time** | ~20 s | ~75–84 s |
| **Speed** | ~125–212 tok/s (`188 C4 / 223 C8`) | ~58–70 tok/s (`83 C2 / 133 C4`, DFlash2 + Suffix) |
| **SparkModelBench** | **69.4** (#16, `10/12` Quality, `5,165 tok/s` 32K prefill) | — |

Full details: [`docs/RUNNING.md`](docs/RUNNING.md)

## Supported Models (1× DGX Spark 128 GB)

| Model | Disk | GPU RAM | Load Time | Speed (`B=1` code / struct) | Best For |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B-NVFP4`** *(default)* | ~47 GB | ~47 GiB | ~20 s | **~125–146 / 152–212 / 284 tok/s** *(code / structured / edit)* · **~188 C4 / ~223–234 C8 tok/s** | Everyday fast coding & multi-agent workflows |
| **`Qwen3.8-Flash-Next-NVFP4`** | ~136 GB | ~97 GiB *(full resident + DFlash2)* | ~75–84 s | **~58–70 / 65 tok/s** *(code / structured, DFlash2 + Suffix)* · **~83 C2 / ~133 C4 tok/s** *(~40–53 tok/s with native MTP-3)* | Larger 48-layer / 512-expert model on 1 Spark |

> **How does a 136 GB model fit in 86 GiB?** Tortoise keeps the `51 GB` n-gram PLE table zero-copy `MADV_RANDOM` `mmap`'d on NVMe (with 16-thread parallel gather), so all 24,576 routed MoE experts fit resident in unified memory with ~28–31 GiB still free. When plenty of RAM is available (such as `Qwen4-35B-A3B` on a 128 GB Spark), Tortoise automatically pre-warms the `19 GiB` PLE shards into Linux page cache at load time (`TORTOISE_PLE_WARM=0` to disable) to eliminate random NVMe page faults during decode. Optional `--expert-cache-gb <N>` streams cold experts from SSD if you need even more RAM headroom.

## Setup

### 1. Install Tortoise

```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

At the end the installer asks **"Set up a model and start Tortoise now?"** — press Enter and it walks you through the rest:

```text
Which model do you want to start?
  1) Qwen4-35B-A3B       fast, recommended  ~47 GB   [not downloaded]
  2) Qwen3.8-Flash-Next  larger model       ~136 GB  [not downloaded]
  q) Quit
Choice [1]:
Qwen4-35B-A3B is not downloaded yet. Download the weights now (~47 GB)? [Y/n]
Also download DFlash2 (recommended — makes answers 2x faster)? [Y/n]
```

It installs the Hugging Face CLI if needed, downloads into `~/models/` (change with `MODELS_DIR=/big/disk`), and starts the server. Before loading, it prints the Base URL, API key and model name to put into your app; Tortoise is ready when you see a line with `listening on`. An interrupted download resumes the next time you run it. If it asks you to add `~/.local/bin` to your `PATH`, open a new terminal.

### 2. Start Tortoise (any time later)

```bash
tortoise-start
```

Run in a terminal, it asks which model to start (Enter = the default) and offers to download any model you don't have yet. To skip the questions:

```bash
# Start Qwen4-35B-A3B directly:
MODEL=qwen4 tortoise-start

# Start Qwen3.8-Flash-Next directly (auto-uses DFlash2 if downloaded, else native MTP-3 + Suffix):
MODEL=flash-next tortoise-start
```

`MODEL=…`, `MODEL_DIR=…`, or `TORTOISE_NO_PROMPT=1` (for scripts/systemd) never prompt.

<details>
<summary>Prefer to download models manually?</summary>

```bash
pip install -U huggingface_hub
# Qwen4-35B-A3B (~47 GB) + optional DFlash2 drafter:
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# Qwen3.8-Flash-Next (~136 GB) + optional DFlash2 drafter (~1.2 GB):
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir ~/models/Qwen3.8-Flash-Next-DFlash2
```

</details>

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
| "Model not found" | Run `tortoise-start` in a terminal to download it, or pass `MODEL_DIR=/your/folder tortoise-start` |
| Out of memory | Use fewer slots (`MAX_SLOTS=2 tortoise-start`), or for Flash-Next enable SSD expert tiering (`EXPERT_CACHE_GB=60 MODEL=flash-next tortoise-start`) |
| Port 8089 already in use | `PORT=9000 tortoise-start` |

## Benchmarks (`Qwen4-35B-A3B`, NVIDIA DGX Spark)

- **Single-stream (`v0.1.14`)**: **`122.1`** code / **`77.2`** prose / **`185.0`** structured / **`284`** code-edit tok/s *(DFlash2 + Suffix `T<=16`)* · **`5,011 tok/s`** 32K cold prefill (`0.03 s` cached, `4.67M tok/s` 262K replay) · **`20.0 / 20.0`** SparkModelBench fidelity (`0.92569` overall NLL, `24/24` 2-hop needles up to 128K) · **`9/12`** RigMark Quality (`encoding_qwen4.py` tool-JSON parity) · **`33.3 s`** staggered C4
- **Multi-agent (`v0.1.14`)**: **`159.1 tok/s`** at 4 agents · **`211.5 tok/s`** at 8 agents (batched DFlash2 `B<=8` + BF16 TC `M>8` LM-head + fused GDN state backup)

![Token generation: day 1 vs today](media/animations/02-token-generation-day1-vs-today.png)

Full benchmark history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.
## License

[Apache License 2.0](LICENSE)
