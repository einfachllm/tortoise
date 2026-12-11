# Tortoise (`qwen4-engine`) — Performance Checklog

Versioned benchmark history for tracking throughput, interactivity, TTFT, and prefix-caching regressions across commits and releases.

## Version History Summary

| Date | Label | Base Commit | Hardware | Model | B=1 Decode (1K) | B=8 Peak Decode (1K) | B=1 Decode (32K) | B=8 Peak Decode (32K) | 32K Cached TTFT (B=1) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-11 | `chat-api-bench-v1` | `393e6f6` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **67.4 tok/s** | **148.0 tok/s** (118.2 avg) | **52.8 tok/s** | **108.0 tok/s** (85.3 avg) | **1.37 s** (18.9× vs cold) |

---

## `2026-12-11` — `chat-api-bench-v1` (base `393e6f6`)

### Environment & Configuration
- **Hardware:** NVIDIA DGX Spark — single NVIDIA GB10 (`sm_121`, 273 GB/s LPDDR5X)
- **Model:** `Qwen4-35B-A3B-NVFP4`
- **Engine command:**
  ```bash
  ./target/release/qwen4-engine \
    --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
    --host 0.0.0.0 --port 8089 --max-context 262144 --max-slots 8
  ```
- **Benchmark harness:** `llama-benchy 0.4.1.dev1+ge9be34457` (`/v1/chat/completions`, `temperature=0`, `reasoning_effort="off"`, `--exact-tg`, `--runs 3 --warmup-runs 1`, latency mode `api`)
- **Coherence check:** `PASSED`

### Throughput–Interactivity Curve

![Tortoise Throughput-Interactivity Curve (NVIDIA GB10)](throughput_interactivity_gb10.png)

*(Vector source: [throughput_interactivity_gb10.svg](throughput_interactivity_gb10.svg), generator: [plot_ti_curve.py](plot_ti_curve.py))*

### 1. Cold Baseline (`1K in / 256 out`, `depth=0`, `--no-cache`)

Raw output: [ti_curve_cold_1k_256.md](ti_curve_cold_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Prefill Total (tok/s) | Avg TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.37 ± 0.21 | 67.37 ± 0.21 | 68.00 | 1006.90 | 1,049 |
| 2 | 44.77 ± 3.67 | 82.02 ± 0.67 | 90.67 | 1089.32 | 1,437 |
| 3 | 35.48 ± 3.57 | 93.83 ± 0.54 | 108.00 | 1173.05 | 1,769 |
| 4 | 30.48 ± 3.39 | 104.74 ± 0.78 | 124.00 | 1240.18 | 2,122 |
| 6 | 22.55 ± 2.74 | 113.27 ± 0.54 | 138.00 | 1288.86 | 2,848 |
| 8 | 17.94 ± 2.29 | 118.24 ± 0.17 | 148.00 | 1312.93 | 3,584 |

Reproduce:
```bash
HF_HOME=/tmp/hf_cache llama-benchy \
  --base-url http://127.0.0.1:8089/v1 \
  --model Qwen/Qwen4-35B-A3B-NVFP4 \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --pp 1024 --tg 256 --depth 0 \
  --concurrency 1 2 3 4 6 8 \
  --runs 3 --warmup-runs 1 --no-cache --exact-tg \
  --extra-body '{"temperature": 0, "reasoning_effort": "off"}' \
  --save-result benchmarks/ti_curve_cold_1k_256.md --format md
```

### 2. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) | TTFT Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.75 ± 2.82 | 52.75 ± 2.82 | 53.33 | 1,373 | 25,978 | **18.9×** |
| 2 | 36.75 ± 3.25 | 66.85 ± 0.64 | 74.67 | 1,739 | 38,589 | **22.2×** |
| 3 | 28.90 ± 3.06 | 75.94 ± 0.32 | 88.33 | 2,239 | 51,408 | **23.0×** |
| 4 | 23.17 ± 2.58 | 79.63 ± 0.68 | 94.67 | 2,769 | 63,263 | **22.8×** |
| 6 | 17.50 ± 2.21 | 87.38 ± 0.18 | 107.67 | 3,830 | 89,116 | **23.3×** |
| 8 | 12.98 ± 1.83 | 85.26 ± 4.13 | 108.00 | 5,206 | 119,504 | **22.9×** |

Reproduce:
```bash
HF_HOME=/tmp/hf_cache llama-benchy \
  --base-url http://127.0.0.1:8089/v1 \
  --model Qwen/Qwen4-35B-A3B-NVFP4 \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --pp 1024 --tg 256 --depth 32768 \
  --concurrency 1 2 3 4 6 8 \
  --runs 3 --warmup-runs 1 --enable-prefix-caching --exact-tg \
  --extra-body '{"temperature": 0, "reasoning_effort": "off"}' \
  --save-result benchmarks/ti_curve_cached_32k_1k_256.md --format md
```

### Key Observations
- **Sweet spot:** `B = 1..4` delivers **30.5–67.4 tok/s/agent** at short context and **23.2–52.8 tok/s/agent** at 32K cached context.
- **32K KV-bandwidth saturation:** Aggregate decode peaks around `B=6` (**87.4 avg / 107.7 peak tok/s**) and plateaus at `B=8` (**85.3 avg / 108.0 peak tok/s**).
- **Logical vs. in-flight concurrency:** With coding agents spending ~65–75% of wall-clock time on tool execution (builds, tests, file I/O), `12–20` active logical agents map to `~4–6` simultaneous in-flight LLM slots, while idle agents remain warm in the 24 GiB turn prefix cache (`MAX_TURN_PREFIXES = 24`).
