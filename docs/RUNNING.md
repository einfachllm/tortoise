# Running Tortoise on Your PC — Quick Reference

How to start the engine, how much memory it needs, and how fast it runs.
All numbers below are measured on **NVIDIA DGX Spark (128 GB, `sm_121`)** with the default model.

## 1. One-time setup

```bash
# Install the engine (puts `tortoise` in ~/.local/bin and launches the guided walkthrough)
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

Requirements: Linux only (`aarch64` DGX Spark / GB10 `sm_121` or `x86_64` Blackwell `sm_120`), CUDA 13.0+ (no Windows).

## 2. Start the server

```bash
tortoise
```

- First run walks you through picking a model, models folder (`~/models`), and local vs LAN access, downloads the model + DFlash2 drafter, and starts the server.
- Returning runs just press **Enter** to start your last model.
- API: `http://localhost:8089/v1` (OpenAI-compatible: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`)
- API key: anything (not checked)
- Keep the terminal open while working.

### Variants

| Command | Effect |
| :--- | :--- |
| `tortoise run qwen4` | Start `Qwen4-35B-A3B-NVFP4` directly |
| `tortoise run flash-next` | Start the larger `Qwen3.8-Flash-Next-NVFP4` (~136 GB) |
| `tortoise run qwen4 --host 127.0.0.1` | Local-only, not reachable on the LAN |
| `tortoise run qwen4 --port 9000` | Change port |
| `tortoise run qwen4 --max-slots 2` | Fewer concurrent slots (less memory) |
| `tortoise run qwen4 --max-context 524288` | Override context window (see below) |
| `tortoise run /path/to/model` | Use a model folder elsewhere |
| `tortoise models` / `tortoise doctor` | Check downloaded models or GPU/memory/disk/port |
| `tortoise monitor` | Attach the live **Rosa** terminal dashboard to a running server (`--url http://127.0.0.1:8089`, or `--demo` to preview) |
| `tortoise run qwen4 --no-tui` | Start with standard logs instead of the live terminal dashboard (`TORTOISE_NO_TUI=1` also disables it) |

## 3. Context window

| Model | Default `MAX_CONTEXT` | Model native max | Notes |
| :--- | ---: | ---: | :--- |
| `Qwen4-35B-A3B-NVFP4` | **270,336** (~264K) | 1,048,576 (1M) | Default caps at ~264K; pass `--kv-dtype q4` for `~5.5 GiB`/slot at 1M context |
| `Qwen3.8-Flash-Next-NVFP4` | **270,336** (264K) | 262,144 (256K) | Tiered `4×270K + 4×32K` by default (`--kv-dtype fp8`), or full `8×270K` with `--kv-dtype q4` |

Override with `MAX_CONTEXT`:

```bash
MAX_CONTEXT=262144 MODEL=flash-next tortoise-start   # Flash-Next full 256K
MAX_CONTEXT=524288 tortoise-start                    # Qwen4 at 512K
```

Larger context = larger KV cache = more memory. On Flash-Next, raising context may require `EXPERT_CACHE_GB` to free RAM headroom.

## 4. Memory

| Model | Disk | GPU/unified RAM at load | Headroom on 128 GB Spark |
| :--- | ---: | ---: | ---: |
| `Qwen4-35B-A3B-NVFP4` (default) | ~47 GB (+9.8 GB NF4 PLE cache) | **~38–42 GiB** *(default NF4 PLE + FP8 KV)* | ~79+ GiB free |
| `Qwen3.8-Flash-Next-NVFP4` | ~136 GB | **~108–110 GiB** *(tiered `4×270K + 4×32K` FP8 KV)* | ~11–13 GiB free *(or ~18–23 GiB with `--kv-dtype q4`)* |

Defaults use `--ple-dtype auto` (`nf4` on `Qwen4-35B-A3B` — 4-bit NF4 PLE Engram cache built once in ~18 s, `-9.24 GiB` RAM — and `fp8` on `Qwen3.8-Flash-Next` for peak quality & decode speed; pass `--ple-dtype nf4` on Flash-Next for `-23.25 GiB` RAM) and `--kv-dtype fp8` (full quality & decode speed). Pass `--kv-dtype q4` (or `KV_DTYPE=q4`) to halve QSA KV VRAM for 1M context or full `8×270K` on Flash-Next. If you need even more RAM headroom on Flash-Next, stream cold experts from SSD:

```bash
EXPERT_CACHE_GB=60 MODEL=flash-next tortoise-start
```

## 5. Load time & speed

| Model | Load time | Single-stream speed | Multi-agent |
| :--- | ---: | :--- | :--- |
| `Qwen4-35B-A3B-NVFP4` | **~20 s** | ~125 tok/s code (peak 146) · ~152–212 tok/s structured (DFlash2 + SAM) | 187.6 tok/s @ 4 agents · 222.9 tok/s @ 8 agents (peak 234.4) |
| `Qwen3.8-Flash-Next-NVFP4` | ~75–84 s | ~58–70 tok/s code / 65 tok/s structured (DFlash2 + Suffix; ~40–53 tok/s with native MTP-3) | 82.7 tok/s @ 2 agents · 133.4 tok/s @ 4 agents (batched DFlash2) |

Prefill (Qwen4, cold): **~6,000 tok/s** from 32K to 262K tokens (262K prompt in ~44 s); cached re-prefill: 0.03 s (262K replay: 4.95M tok/s).

Full history: [`benchmarks/PERFORMANCE_LOG.md`](../benchmarks/PERFORMANCE_LOG.md).

## 6. Connect an app

Add an OpenAI-compatible provider:

| Setting | Value |
| :--- | :--- |
| Base URL | `http://localhost:8089/v1` |
| API key | anything (e.g. `tortoise`) |
| Model | `qwen4-35b-a3b-nvfp4` or `qwen3.8-flash-next-nvfp4` (auto-reported by `/v1/models`) |

Quick check:

```bash
curl http://localhost:8089/v1/models
```

## 7. Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `tortoise-start: command not found` | Open a new terminal, or `export PATH="$HOME/.local/bin:$PATH"` |
| "Model not found" | Download not finished, or `MODEL_DIR=/your/folder tortoise-start` |
| Out of memory | `MAX_SLOTS=2 tortoise-start`; for Flash-Next: `EXPERT_CACHE_GB=60 MODEL=flash-next tortoise-start` |
| Port 8089 in use | `PORT=9000 tortoise-start` |