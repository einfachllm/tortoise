# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)**. Exposes the **OpenAI Responses API** (`POST /v1/responses`) with sub-millisecond prefix caching and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

```mermaid
xychart-beta
    title "Decode Throughput (tok/s)"
    x-axis ["Solo 56K ctx", "Solo short ctx", "4x Parallel (agg)"]
    y-axis "Tokens / sec" 0 --> 150
    bar [51.4, 69.6, 136.1]
```

```mermaid
xychart-beta
    title "Prefill Throughput (tok/s) — Blackwell FP4 TC + GQA-8 FlashAttn"
    x-axis ["40K ctx chunk", "0-40K avg", "0-20K avg"]
    y-axis "Tokens / sec" 0 --> 2000
    bar [1353, 1587, 1770]
```

## Quick Start

```bash
# Install
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# Run
qwen4-engine \
  --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
  --port 8089 \
  --max-context 262144 \
  --max-slots 4
```

Build from source:
```bash
cargo build --release
./target/release/qwen4-engine --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --port 8089
```
