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
| `tortoise run qwen4 --mtp 1` | Use built-in MTP instead of the DFlash2 drafter (`--mtp 0` = no speculative decoding; NemoChonk: depth 1–3, default 2) |
| `tortoise run qwen4 --max-tokens 8192` | Default output limit when a request doesn't set `max_tokens` (default 4096) |
| `tortoise run qwen4 --temperature 0` | Default sampling temperature when a request doesn't set one (0–2, default 0.7, `0` = deterministic; `--top-p` sets default top-p) |
| `tortoise run /path/to/model` | Use a model folder elsewhere |
| `tortoise models` / `tortoise doctor` | Check downloaded models or GPU/memory/disk/port |
| `tortoise update` | Update Tortoise to the latest GitHub release (`--check` only checks, `--force` reinstalls, `--from-source` builds from source; use `sudo tortoise update` if installed in `/usr/local/bin`) |
| `tortoise monitor` | Attach the live **Rosa** terminal dashboard to a running server (defaults to the saved host and port; `--url http://127.0.0.1:8080` overrides, `tortoise --monitor` is a shortcut, `--demo` previews) |
| `tortoise run qwen4 --no-tui` | Start with standard logs instead of the live terminal dashboard (`TORTOISE_NO_TUI=1` also disables it) |

### Generation settings

The guided `tortoise` setup has a **Generation** step showing the recommended speculative decoding mode, output limit (4096 tokens), and temperature (0.7, range 0–2; top-p 0.95). Press **Enter** to keep them. All three are server defaults: a request's own `max_tokens`, `temperature`, and `top_p` always win. All models, including `NemoChonk-Nano-95B`, support sampling. At `temperature > 0`, Qwen4, NemoChonk, and Muse verify greedy drafts with exact target-distribution sampling (`t ~ p_target`, accepting iff `t` equals the drafted token, otherwise emitting `t` as the bonus token), so speculative decoding does not skew sampled outputs; on Qwen4 this sampling and the state rollback run inside the speculative verify CUDA Graph. On NemoChonk, MTP drafting pauses while any active request uses `temperature > 0.8` (draft acceptance collapses), and instant exact-prompt replay from the prefix cache is used only for `temperature = 0`.

### Muse with 1M context

Muse needs 13 GiB of K/V memory per 1M-token slot. With `--max-context` above 270,336, two slots get the full window and all others 270,336 tokens, so `--max-context 1048576 --max-slots 8` uses about 46 GiB for K/V. Requests go to the smallest suitable slot; a prompt that needs a large slot waits for one. A cold prompt that fills the whole 1M window takes about 50 minutes (256K: about 4 minutes); later turns reuse it. `MUSE_SECONDARY_CTX` changes the smaller size (`0` = all slots equal).

### Muse images and video

`/v1/chat/completions` and `/v1/responses` accept images (`image_url`) and videos as `data:` or `file://` URLs. A video is one `video_url` (an animated GIF, or any container if `ffmpeg` is installed), or `{"type": "video", "video": [...]}` with a list of frame images at 2 frames per second. An image uses up to 4,096 tokens; a video uses up to 256 tokens per pair of frames and at most 600 frames (`TORTOISE_VIDEO_MAX_FRAMES` lowers that).

### Muse prefix reuse

Muse keeps each idle slot's conversation and reuses it when a new prompt starts the same way. The slot can be rolled back by up to 4,160 tokens, so regenerating an answer, or sending the history back without the reasoning text, still reuses everything before the last reply. This costs about 0.23 GiB per slot. A new prompt that diverges earlier than that is prefilled from the start.

### NemoChonk prefix cache

NemoChonk saves the whole conversation after each turn, so the next turn only reads the new messages. Snapshots share a 16 GiB budget (less when free memory is low) and the oldest are dropped first.

## 3. Context window

| Model | Default `MAX_CONTEXT` | Model native max | Notes |
| :--- | ---: | ---: | :--- |
| `Qwen4-35B-A3B-NVFP4` | **1,048,576** (1M) | 1,048,576 (1M) | Tiered `2×1M + 6×270K` FP8 KV by default (`--kv-dtype fp8`); pass `--kv-dtype q4` for uniform `8×1M` (~5.5 GiB/slot) |
| `Qwen3.8-Flash-Next-NVFP4` | **270,336** (264K) | 262,144 (256K) | Tiered `4×270K + 4×32K` by default (`--kv-dtype fp8`), or full `8×270K` with `--kv-dtype q4` |
| `NemoChonk-Nano-95B-A7B-Preview` | **1,048,576** (1M) | 1,048,576 (1M) | 10 tiered slots by default (`4×1M + 6×256K`, up to 12 via `--max-slots 12`); FP8 DSA KV (`--kv-dtype fp8` default, `bf16` opt-in) |

Override with `MAX_CONTEXT`:

```bash
MAX_CONTEXT=262144 tortoise flash-next   # Flash-Next full 256K
MAX_CONTEXT=524288 tortoise qwen4        # Qwen4 at 512K
```

Larger context = larger KV cache = more memory. On Flash-Next, raising context may require `EXPERT_CACHE_GB` to free RAM headroom.

## 4. Memory

| Model | Disk | GPU/unified RAM at load | Headroom on 128 GB Spark |
| :--- | ---: | ---: | ---: |
| `Qwen4-35B-A3B-NVFP4` (default) | ~47 GB | **~63 GiB** *(default lossless FP8 PLE + Vision + tiered `2×1M + 6×270K` FP8 KV; ~54 GiB w/ `--ple-dtype nf4`)* | ~50+ GiB free |
| `Qwen3.8-Flash-Next-NVFP4` | ~136 GB | **~108–110 GiB** *(tiered `4×270K + 4×32K` FP8 KV)* | ~11–13 GiB free *(or ~18–23 GiB with `--kv-dtype q4`)* |
| `NemoChonk-Nano-95B-A7B-Preview` | ~64 GB | **~107 GiB** *(10 tiered slots: `4×1M + 6×256K` FP8 KV)* | ~21 GiB free *(~17 GiB at 12 slots)* |

Defaults use `--ple-dtype auto` (lossless shipped `fp8` PLE Engram on both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` for peak quality; pass `--ple-dtype nf4` to build a 4-bit NF4 PLE cache once and save `-9.24 GiB` RAM on Qwen4 or `-23.25 GiB` on Flash-Next) and `--kv-dtype fp8` (full quality & decode speed). Pass `--kv-dtype q4` (or `KV_DTYPE=q4`) to halve QSA KV VRAM for 1M context or full `8×270K` on Flash-Next. If you need even more RAM headroom on Flash-Next, stream cold experts from SSD:

```bash
tortoise flash-next --expert-cache-gb 60
```

## 5. Load time & speed

| Model | Load time | Single-stream speed | Multi-agent |
| :--- | ---: | :--- | :--- |
| `Qwen4-35B-A3B-NVFP4` | **~10–15 s** | ~125 tok/s code (peak 146) · ~152–212 tok/s structured (DFlash2 + SAM) | 187.6 tok/s @ 4 agents · 222.9 tok/s @ 8 agents (peak 234.4) |
| `Qwen3.8-Flash-Next-NVFP4` | ~67–78 s | ~58–70 tok/s code / 65 tok/s structured (DFlash2 + Suffix; ~40–53 tok/s with native MTP-3) | 82.7 tok/s @ 2 agents · 133.4 tok/s @ 4 agents (batched DFlash2) |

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
| `tortoise: command not found` | Open a new terminal, or `export PATH="$HOME/.local/bin:$PATH"` |
| "Model not found" | Download not finished, or `MODEL_DIR=/your/folder tortoise` |
| Out of memory | `tortoise qwen4 --max-slots 2`; for Flash-Next: `tortoise flash-next --expert-cache-gb 60` |
| Port 8089 in use | `tortoise qwen4 --port 9000` |

## 8. Advanced: precision & memory settings

You normally never need these; every model ships with tuned defaults. On NemoChonk, `KV_DTYPE` (`fp8` default or `bf16`) controls the DSA KV cache; the other precision flags are ignored (fixed MXFP4/FP8).

| Env var / flag | Default | Options |
| :--- | :--- | :--- |
| `DENSE_DTYPE` / `--dense-dtype` | `dual` | `nvfp4`, `fp8`, `bf16`, `outer12`, `dual` |
| `HC_DTYPE` / `--hc-dtype` | `dual` | `nvfp4`, `fp8`, `bf16`, `dual` |
| `LM_HEAD_DTYPE` / `--lm-head-dtype` | `q2bf16` | `nvfp4`, `fp8`, `bf16`, `q2bf16` |
| `PLE_DTYPE` / `--ple-dtype` | `auto` (`fp8` lossless default) | `auto`, `fp8`, `nf4` |
| `KV_DTYPE` / `--kv-dtype` | `fp8` | `fp8`, `q4` (halves KV memory) |
| `TOP_P` / `--top-p` | `0.95` | `0`–`1`, default nucleus cutoff when a request doesn't set `top_p` |
| `NEMO_MAX_TOKENS_CAP` | unset | Hard upper cap on NemoChonk output tokens |
| `NEMO_MAX_PREFILL_T` | `16384` | NemoChonk prefill chunk size in tokens (clamped to `4096`–`16384`); 16K chunks give ~+6% 32K and ~+5% 64K cold prefill with unchanged 8K throughput |
| `NEMO_NO_VISION` | unset | `1` skips loading NemoChonk's 30-layer Pixtral vision encoder (~1.65 GiB VRAM); by default multimodal `image_url` (`data:image/...;base64,...` and `file://`) inputs are enabled on `/v1/chat/completions` |
| `NEMO_MOE_MXF4` | `1` | Native Blackwell `kind::mxf4` W4A4 routed MoE prefill for `T > 1024` (`0` falls back to `mxf8f4`) |
| `NEMO_GDP_PIPE` | `1` | Two-stream GDP prefill pipeline with the 16 KiB-SMEM prep kernel on `NemoChonk-Nano-95B` (bitwise identical output; `0` restores the serial 192-token path) |
| `NEMO_MOE_PIPE` | `1` | Overlaps `W2` of one expert group with `W1` of the next in NemoChonk `kind::mxf4` prefill MoE (`T > 1024`, bitwise identical output; `0` = serial) |
| `NEMO_DECODE_FORK` | `1` | Runs the routed MoE branch next to the preceding GDP/DSA layer in `NemoChonk-Nano-95B` decode (bitwise identical output; `0` = serial) |
| `NEMO_DSA_SPLIT` | `1` | Spreads NemoChonk decode DSA attention and top-k over all SMs and scores the indexer on Tensor Cores (same selection rule and math, last-bit rounding can differ; `0` = old single-CTA kernels) |
| `TORTOISE_QWEN4_MOE_NVF4` | `1` | Native Blackwell `kind::mxf4nvf4` persistent grouped MoE prefill on `Qwen4-35B-A3B` (`T >= 512`; `0` falls back to cuBLASLt) |
| `TORTOISE_MOE_SMALL_T_NVF4_MIN` | `16` | Minimum token count (`2`–`64`) to use transposed `m16n8k64` NVFP4 small-T grouped MoE on `Qwen4-35B-A3B` (`C4/C8` decode & short prefill) |
| `TORTOISE_HC_FP8_CHUNK` | `256` | L2-resident token chunk size for fused FP8 Tensor-Core Hyper-Connections (`t >= 16`) on `Qwen4-35B-A3B` (`dual`/`fp8`) |
| `TORTOISE_NO_VISION` | unset | `1` skips loading the native 27-layer `Qwen4-35B-A3B` vision encoder (`qwen4_moe_vision` + 3D M-RoPE); enabled by default for OpenAI `image_url` inputs. Also turns off Muse's image and video input |
| `NEMO_USE_DFLASH` | unset | `1` (or `--draft-dir`) uses an external DFlash2 drafter on `NemoChonk-Nano-95B` instead of the default built-in MTP-2/3 drafter |
| `NEMO_MIN_TOPK` / `NEMO_TOPK_RATIO` / `NEMO_TOPK_MASS` | `10` / `0.0` / `1.0` | Opt-in adaptive expert pruning on `NemoChonk-Nano-95B` (default `10` = 100% lossless; e.g. `NEMO_MIN_TOPK=6` trades small fidelity for speed) |
| `NEMO_SPARSE_W1` / `NEMO_W1_THR` | unset / `-1.85` | Opt-in 1-bit sign `W1` zero-neuron screener on `NemoChonk-Nano-95B` (`T <= 8`, ~5.4 GiB extra VRAM) |
| `NEMO_MTP_DRAFT_VOCAB_FIRST` / `NEMO_MTP_DRAFT_VOCAB_LATER` | `32768` | Draft-head shortlist rows for step 0 / later steps; context rare IDs are exact-rescored on top; full 262K target verify keeps output lossless |
| `NEMO_MTP_CONF_TAU` | `0.5` | B=1 draft confidence early-stop threshold; `0` disables early stop |
| `NEMO_MTP_CONF_MAXK` | `7` | B=1 maximum draft depth under confidence gating; `0` falls back to the base adaptive policy |
| `NEMO_TRACE_MTP` | unset | `1` prints per-step draft/verify traces to stderr (diagnostics; slows decode) |
