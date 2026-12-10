# Tortoise (`qwen4-engine`) --- JUST FAST TESTS

Dedicated, from-scratch **Rust + custom Blackwell (`sm_121`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)**, exposing the **OpenAI Responses API** (`POST /v1/responses`) for local coding agents (such as Kilo Code).

No external inference engines or ML frameworks (no vLLM, SGLang, llama.cpp, PyTorch, or Candle).

## Measured Performance (NVIDIA DGX Spark / GB10)
- **Solo `T=1` decode (short context)**: **60.3 tok/s**
- **Live Kilo Code at 47.6K context**: **47.7 tok/s** decode, **0.8 ms** prefix restore, **0.9s** TTFT (99.6% cached)
- **4 parallel coding agents (continuous batching)**: **76.6 aggregate tok/s** (~19.2 tok/s each simultaneously)

## Quick Install

```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

To force building from source with `-C target-cpu=native`:
```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash -s -- --from-source
```

## Build & Run

```bash
cargo build --release

./target/release/qwen4-engine \
  --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
  --port 8089 \
  --max-context 262144 \
  --max-slots 4
```

Optional DFlash2 speculative decoding:
```bash
./target/release/qwen4-engine \
  --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir /home/einfachllm/models/Qwen4-35B-A3B-Dflash2 \
  --port 8089 \
  --max-context 262144 \
  --max-slots 4
```
