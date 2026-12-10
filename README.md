# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) with sub-millisecond prefix caching and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

Measured locally on a single **NVIDIA GB10** (273 GB/s LPDDR5X, `Qwen4-35B-A3B-NVFP4`, greedy `temp=0`, 256 output tokens per agent):

```mermaid
xychart-beta
    title "Decode Throughput (tok/s) — NVIDIA GB10"
    x-axis ["Solo 56K ctx", "Solo 22K ctx", "Solo short ctx", "4x Parallel (agg)", "8x Parallel (agg)"]
    y-axis "Tokens / sec" 0 --> 200
    bar [47.1, 57.0, 69.6, 139.5, 175.8]
```

```mermaid
xychart-beta
    title "Prefill Throughput (tok/s) — Blackwell FP4 TC + GQA-8 FlashAttn"
    x-axis ["0-56K avg", "0-22K avg"]
    y-axis "Tokens / sec" 0 --> 2000
    bar [1474, 1739]
```

| Workload | Context | Pure Decode | Per-Agent | End-to-End |
| :--- | ---: | ---: | ---: | ---: |
| Solo (`B=1`) | short | **69.6 tok/s** | 69.6 tok/s | 65.0 tok/s |
| Solo (`B=1`) | 22,135 tok | **57.0 tok/s** | 57.0 tok/s | — |
| Solo (`B=1`) | 55,935 tok | **47.1 tok/s** | 47.1 tok/s | — |
| 4× Parallel (`B=4`) | short | **139.5 tok/s** | 34.9 tok/s | 134.7 tok/s |
| 8× Parallel (`B=8`) | short | **175.8 tok/s** | 22.0 tok/s | 168.4 tok/s |

## Quick Start

```bash
# Install (verifies SHA256SUMS.txt automatically for prebuilt releases)
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# Run
qwen4-engine \
  --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
  --port 8089 \
  --max-context 262144 \
  --max-slots 4
```

Build from source (`TORTOISE_CUDA_ARCH` defaults to `sm_121` on `aarch64` and `sm_120` on `x86_64`):
```bash
cargo build --release
./target/release/qwen4-engine --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --port 8089
```

## Release Archives & Verification

GitHub Releases ship `tortoise-linux-aarch64.tar.gz` (`sm_121`) and `tortoise-linux-x86_64.tar.gz` (`sm_120`) alongside `SHA256SUMS.txt`, a keyless Sigstore Cosign signature (`SHA256SUMS.txt.sigstore.json`), and GitHub build provenance attestations:

```bash
# Verify signed checksums with Cosign
cosign verify-blob \
  --bundle SHA256SUMS.txt.sigstore.json \
  --certificate-identity-regexp "^https://github.com/einfachllm/tortoise/.github/workflows/release.yml@" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  SHA256SUMS.txt

sha256sum -c SHA256SUMS.txt --ignore-missing
```
