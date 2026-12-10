# Tortoise (`qwen4-engine`)

Dedicated, from-scratch **Rust + custom Blackwell (`sm_121`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)**, exposing the **OpenAI Responses API** (`POST /v1/responses`) for local coding agents (such as Kilo Code).

No external inference engines or ML frameworks (no vLLM, SGLang, llama.cpp, PyTorch, or Candle).

## Key Features
- **Full `Qwen4-35B-A3B-NVFP4` Architecture**:
  - 40 layers: 30 register-resident **Gated DeltaNet** (`linear_attention`) + 10 **Qwen Sparse Attention** (`full_attention`, GQA 16:2, `head_dim=256`, partial RoPE)
  - 4-stream **Hyper-Connections** (`hc_count=4`, low-rank 256)
  - Zero-copy `mmap` **PLE N-gram Embeddings** (128 FP8 shards, 10M bigrams/trigrams at layer 1 — saves ~20.5 GB RAM & ~15s startup)
  - 256-expert top-8 **NVFP4 MoE** + shared expert using Blackwell native hardware FP4x2 (`__nv_cvt_fp4x2_to_halfraw2`) + Expert-Grouped Tensor-Core prefill
- **Blackwell `sm_121` Optimizations**:
  - On-the-fly **Group-16 NVFP4** quantization of dense layers & `lm_head` (`launch_nvfp4_gemv_nt`, `launch_nvfp4_gemm_small_m_nt`)
  - **FP8 E4M3FN KV Cache** + Split-K GQA-4 FlashDecoding & Tiled FlashAttention on all 10 full-attention layers
  - **40-layer single-launch CUDA Graph** for `T=1` decode
- **Agent-Ready Serving**:
  - **OpenAI Responses API** (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`, `GET /v1/models`, `GET /health`) with SSE streaming, `previous_response_id`, reasoning (`<think>`), and Qwen4 XML tool calling (`<tool_call>`)
  - **True Iteration-Level Continuous Batching** across up to 8 concurrent coding agents (`decode_batch_slots`)
  - **GPU-to-GPU Automatic Prefix Caching** (`~0.8 ms` restore for 47K+ token coding-agent system prompts even when `previous_response_id` is not passed)
  - Optional **`Qwen4-35B-A3B-Dflash2`** lossless 8-token speculative drafter (`--draft-dir`)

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
