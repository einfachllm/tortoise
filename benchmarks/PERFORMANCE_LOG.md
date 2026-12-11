# Tortoise (`qwen4-engine`) — Performance Checklog

Versioned benchmark history for tracking throughput, interactivity, TTFT, and prefix-caching regressions across commits and releases.

## Version History Summary

| Date | Label | Base Commit | Hardware | Model | B=1 Decode (1K) | B=8 Peak Decode (1K) | B=1 Decode (32K) | B=8 Peak Decode (32K) | 32K Cached TTFT (B=1) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-11 | `chat-api-bench-v1` (Tortoise) | `393e6f6` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **67.4 tok/s** | **148.0 tok/s** (118.2 avg) | **52.8 tok/s** | **108.0 tok/s** (85.3 avg) | **1.37 s** (18.9× vs cold) |
| 2026-12-11 | `sglang:qwen4` baseline (`a574b8c4d271`) | — | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 35.2 tok/s | **192.0 tok/s** (189.7 avg) | 34.0 tok/s | 83.3 tok/s (32.2 avg) | 7.99 s (radix miss) |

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

---

## `2026-12-11` — Head-to-Head vs. `lmsysorg/sglang:qwen4` (`a574b8c4d271`)

Same NVIDIA GB10 GPU, same `Qwen4-35B-A3B-NVFP4` weights (both without DFlash2 speculative decoding), same `llama-benchy` sweeps (`B = 1, 2, 3, 4, 6, 8`, `temp=0`, `enable_thinking=false`, `exact-tg=256`, `runs=3`, `warmup=1`).

![Tortoise vs SGLang Throughput-Interactivity Curve](tortoise_vs_sglang_gb10.png)

*(Vector source: [tortoise_vs_sglang_gb10.svg](tortoise_vs_sglang_gb10.svg); raw SGLang tables: [sglang_ti_curve_cold_1k_256.md](sglang_ti_curve_cold_1k_256.md), [sglang_ti_curve_cached_32k_1k_256.md](sglang_ti_curve_cached_32k_1k_256.md))*

### Cold `1K / 256` (`depth=0`, `--no-cache`)
| `B` | Tortoise Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **67.37** (**1.91×**) | 35.20 | **67.4 / 68.0** | 35.2 / 36.0 | 1,049 ms | **309 ms** |
| 2 | **44.77** (**1.30×**) | 34.31 | **82.0 / 90.7** | 68.6 / 70.0 | 1,437 ms | **610 ms** |
| 3 | **35.48** (**1.21×**) | 29.32 | **93.8 / 108.0** | 87.9 / 90.0 | 1,769 ms | **819 ms** |
| 4 | **30.48** | 30.03 | 104.7 / **124.0** | **120.1** / 121.3 | 2,122 ms | **1,033 ms** |
| 6 | 22.55 | **24.36** | 113.3 / 138.0 | **146.1 / 148.0** | 2,848 ms | **1,526 ms** |
| 8 | 17.94 | **23.73** | 118.2 / 148.0 | **189.7 / 192.0** | 3,584 ms | **2,035 ms** |

### Coding-Agent Cached `32K prefix + 1K delta / 256` (`depth=32768`, `--enable-prefix-caching`)
| `B` | Tortoise Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang TTFT | TTFT Advantage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **52.75** (**1.55×**) | 33.95 | **52.8 / 53.3** | 34.0 / 34.3 | **1,373 ms** | 7,993 ms | **5.8× faster** |
| 2 | **36.75** (**1.36×**) | 27.11 | **66.9 / 74.7** | 41.5 / 55.0 | **1,739 ms** | 13,696 ms | **7.9× faster** |
| 3 | **28.90** (**1.48×**) | 19.52 | **75.9 / 88.3** | 35.4 / 60.3 | **2,239 ms** | 18,086 ms | **8.1× faster** |
| 4 | **23.17** (**1.37×**) | 16.94 | **79.6 / 94.7** | 34.8 / 69.3 | **2,769 ms** | 22,180 ms | **8.0× faster** |
| 6 | **17.50** (**1.51×**) | 11.57 | **87.4 / 107.7** | 32.1 / 73.0 | **3,830 ms** | 30,438 ms | **7.9× faster** |
| 8 | **12.98** (**1.32×**) | 9.87 | **85.3 / 108.0** | 32.2 / 83.3 | **5,206 ms** | 38,588 ms | **7.4× faster** |

### Takeaways & Optimization Targets
- **Interactive coding agents (`B=1..4` short, and ALL `B=1..8` at 32K):** Tortoise wins decisively — **1.91× faster solo decode** (67.4 vs 35.2 tok/s), **5.8×–8.1× faster TTFT at 32K** thanks to hybrid GDN/KV snapshot prefix caching, and **~28s cold startup** vs SGLang's ~8m cold start (158s weight load + `sm_121a` JIT).
- **Next Tortoise optimization targets revealed by SGLang:**
  1. **Cold prefill throughput:** SGLang reaches ~4,100 tok/s vs Tortoise's ~1,310 tok/s (batched prefill + FlashInfer GDN kernels).
  2. **High-batch decode (`B=6..8`):** SGLang reaches 189.7 tok/s avg at `B=8` (short) vs Tortoise's 118.2 avg / 148.0 peak tok/s.

