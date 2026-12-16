![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise

**Fast, private local AI coding assistant for NVIDIA Blackwell GPUs.** No cloud, no subscription — your code stays on your machine.

- **Supported platforms:** **Linux only** — tested on **NVIDIA DGX Spark / GB10** (Linux `aarch64`, `sm_121`, 128 GB); prebuilt **Linux `x86_64`** (`sm_120`) binary also provided for Blackwell GPUs *(no Windows)*.
- **OpenAI-compatible API:** Works out of the box with coding tools and chat apps (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`).

---

## Quick Start

Run one command — Tortoise installs itself, asks which model you want, downloads it, and starts the server:

```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

![Tortoise install and guided setup](assets/cli-setup.png)

When loading finishes, Tortoise prints a **Ready** card with your local and LAN URLs:

![Tortoise CLI ready screen](assets/cli-ready.png)

To start Tortoise again anytime later, just run:

```bash
tortoise
```

and press **Enter** to launch your last model.

---

## Connect Your App

Add an **OpenAI-compatible** provider in your editor or app (Claude Code, Kilo Code, OpenAI SDK, etc.):

| Setting | Value |
| :--- | :--- |
| **Base URL** | `http://localhost:8089/v1` *(or the LAN URL shown on the Ready card)* |
| **API Key** | `tortoise` *(any value works — not checked)* |
| **Model** | `qwen4-35b-a3b-nvfp4` or `qwen3.8-flash-next-nvfp4` *(auto-reported by `/v1/models`)* |

Quick check in another terminal:

```bash
curl http://localhost:8089/v1/models
```

---

## Supported Models — Which One Should I Pick?

One `tortoise` binary runs both models (auto-detected from `config.json`). All numbers below are measured on **1× NVIDIA DGX Spark (128 GB, `sm_121`)**:

| Characteristic | `Qwen4-35B-A3B` *(default)* | `Qwen3.8-Flash-Next` |
| :--- | :--- | :--- |
| **Best for** | Everyday fast coding & multi-agent workflows | Larger, smarter model on 1 Spark |
| **CLI command** | `tortoise run qwen4` | `tortoise run flash-next` |
| **Weights (HF repo)** | [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) · **~47 GB** disk | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · **~136 GB** disk |
| **Drafter (auto-installed)** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · **~0.8 GB** | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) · **~1.2 GB** |
| **GPU RAM at load** | **~47 GiB** *(~79 GiB free on 128 GB Spark)* | **~110 GiB** *(~11 GiB free on 128 GB Spark, 8 tiered slots: 4×270K + 4×32K)* |
| **Context window** | **270,336** (~264K) default · up to **1M** | **270,336** (264K, full 256K + 8K output reserve) default |
| **Loading time** | **~20 s** | **~75–84 s** |
| **Decode speed (`B=1`)** | **125 tok/s** code *(peak 146)* · **82** prose · **152–212** structured · **284** edit | **76.7 tok/s** code *(peak 81.3)* · **45.0** prose · **106.0** structured (`15/15` gates) |
| **Multi-agent throughput** | **123 C2** · **188 C4** · **223 C8 tok/s** *(peak 234)* | **69.8 C2** · **100.7 C4** · **128.3 C8 tok/s** *(peak 133, 8 tiered slots)* |
| **Prefill speed** | **~6,000 tok/s** cold (32K–262K; 262K in ~44 s) · **0.03 s** cached replay (**4.95M tok/s** @ 262K) | **~3,299–3,365 tok/s** cold (32K–262K; 262K in 79.5 s) · **0.08 s** cached replay (**3.15M tok/s** @ 262K) |
| **SparkModelBench** | **69.4** (#16, `10/12` Quality, `19.5/20` Fidelity) | **71.3** (**#3/10** in `tp1-128gb`, `10/12` Quality, `18.9/20` Fidelity, `0.6161` 32K NLL) |

---

## Everyday CLI Commands

| Command | What it does |
| :--- | :--- |
| `tortoise` | Guided launcher (press **Enter** on returning runs to start your last model) |
| `tortoise run qwen4` | Start `Qwen4-35B-A3B` directly (downloads first if missing) |
| `tortoise run flash-next` | Start `Qwen3.8-Flash-Next` directly |
| `tortoise models` | List supported models, sizes, and local download status |
| `tortoise pull qwen4` | Download a model and its DFlash2 drafter without starting the server |
| `tortoise doctor` | Check GPU, memory, disk space, Hugging Face CLI, and port |
| `tortoise config` | View or update saved settings (`--models-dir`, `--host`, `--port`, `--reset`) |
| `tortoise serve ...` | Advanced: pass raw low-level engine flags directly |

Use `tortoise doctor` anytime to check your hardware, free disk space, and which models fit:

![Tortoise doctor output](assets/cli-doctor.png)

<details>
<summary>Manual download & scripting options</summary>

```bash
# Manual download with Hugging Face CLI:
pip install -U huggingface_hub
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2

# Headless / systemd (never prompts):
TORTOISE_NO_PROMPT=1 tortoise run qwen4 --host 127.0.0.1 --port 8089
```

`tortoise-start` and environment variables (`MODEL`, `MODEL_DIR`, `MODELS_DIR`, `HOST`, `PORT`, `MAX_CONTEXT`, `MAX_SLOTS`, `EXPERT_CACHE_GB`, `TORTOISE_NO_PROMPT=1`) remain fully supported. Full reference: [`docs/RUNNING.md`](docs/RUNNING.md).

</details>

---

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `tortoise: command not found` | Open a new terminal, or run `export PATH="$HOME/.local/bin:$PATH"` |
| Check GPU, RAM, disk, or port | Run `tortoise doctor` |
| Out of memory | Use fewer slots (`tortoise run qwen4 --max-slots 2`) or SSD tiering (`tortoise run flash-next --expert-cache-gb 60`) |
| Port 8089 already in use | `tortoise run qwen4 --port 9000` (or `tortoise config --port 9000`) |
| Use a model folder elsewhere | `tortoise run /path/to/model`, `tortoise config --models-dir /big/disk`, or place under `~/models/<org>/<model>` / standard HF cache (`~/.cache/huggingface/hub`) — auto-detected |

---

## Benchmarks

Full benchmark history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

## License

[Apache License 2.0](LICENSE)
