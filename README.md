![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) and **Chat Completions API** (`POST /v1/chat/completions`) with sub-millisecond prefix caching, chunked & packed varlen batched prefill, and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

Measured locally on a single **NVIDIA GB10** (273 GB/s LPDDR5X, `Qwen4-35B-A3B-NVFP4`, greedy `temp=0`, 256 output tokens per agent).

There are two kinds of numbers below, and they measure different things:

- **llama-benchy (reproducible):** the standard `llama-benchy` harness against `/v1/chat/completions`. Its decode average includes time where decoding is paused while other requests prefill, so it is what a client actually sees. **Use these to compare with other engines.**
- **Pure decode (engine-internal):** the engine's own decode timers, measured while all slots are decoding at once. This is the upper bound the batched decode path can reach, not what a mixed workload gets today.

Full methodology, raw output and version history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

### llama-benchy (`1K in / 256 out`, cold, no prefix cache)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Aggregate Decode (peak) | Prefill Total | Avg TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | **69.8 tok/s** | 69.8 tok/s | 70.0 tok/s | 1,412 tok/s | 0.74 s |
| `B=2` | 49.4 tok/s | 98.8 tok/s | 100.0 tok/s | 1,980 tok/s | 1.06 s |
| `B=4` | 33.0 tok/s | **118.2 tok/s** | 133.5 tok/s | 1,796 tok/s | 1.71 s |
| `B=8` | 19.8 tok/s | **132.1 tok/s** | **163.0 tok/s** | 1,803 tok/s | 3.12 s |

### llama-benchy (`32K cached prefix + 1K delta / 256 out`, coding-agent pattern)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Cached TTFT | Cold 32K TTFT |
| ---: | ---: | ---: | ---: | ---: |
| `B=1` | **52.8 tok/s** | 52.8 tok/s | **1.37 s** | 26.0 s |
| `B=4` | 23.2 tok/s | 79.6 tok/s | 2.77 s | 63.3 s |
| `B=8` | 13.0 tok/s | 85.3 tok/s | 5.21 s | 119.5 s |

![Throughput–Interactivity Curve (NVIDIA GB10)](benchmarks/throughput_interactivity_gb10.png)

> **Chunked & batched prefill:** enabled by default (`--prefill-batch-tokens 4096 --prefill-chunk-busy 2048 --prefill-share 1.0`). Tune `--prefill-chunk-busy 512 --prefill-share 0.5` to prioritize decode smoothness, or `--prefill-chunk-busy 4096` for maximum burst prefill throughput.


## Quick Start

> **Requirements:** Linux (`aarch64` / `x86_64`), Blackwell GPU (`sm_121` / `sm_120`), and **CUDA 13.0+** runtime libraries (`libcudart`, `libcublas`, `libcublasLt`).

```bash
# Install (verifies SHA256SUMS.txt automatically for prebuilt releases)
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# Run
qwen4-engine \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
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

## License

Licensed under the [Apache License 2.0](LICENSE).
