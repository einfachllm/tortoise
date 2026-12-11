# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) with sub-millisecond prefix caching and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

Measured locally on a single **NVIDIA GB10** (273 GB/s LPDDR5X, `Qwen4-35B-A3B-NVFP4`, greedy `temp=0`, 256 output tokens per agent).

There are two kinds of numbers below, and they measure different things:

- **llama-benchy (reproducible):** the standard `llama-benchy` harness against `/v1/chat/completions`. Its decode average includes time where decoding is paused while other requests prefill, so it is what a client actually sees. **Use these to compare with other engines.**
- **Pure decode (engine-internal):** the engine's own decode timers, measured while all slots are decoding at once. This is the upper bound the batched decode path can reach, not what a mixed workload gets today.

Full methodology, raw output and version history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

### llama-benchy (`1K in / 256 out`, cold, no prefix cache)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Aggregate Decode (peak) | Avg TTFT |
| ---: | ---: | ---: | ---: | ---: |
| `B=1` | **67.4 tok/s** | 67.4 tok/s | 68.0 tok/s | 1.05 s |
| `B=2` | 44.8 tok/s | 82.0 tok/s | 90.7 tok/s | 1.44 s |
| `B=4` | 30.5 tok/s | **104.7 tok/s** | 124.0 tok/s | 2.12 s |
| `B=8` | 17.9 tok/s | **118.2 tok/s** | 148.0 tok/s | 3.58 s |

### llama-benchy (`32K cached prefix + 1K delta / 256 out`, coding-agent pattern)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Cached TTFT | Cold 32K TTFT |
| ---: | ---: | ---: | ---: | ---: |
| `B=1` | **52.8 tok/s** | 52.8 tok/s | **1.37 s** | 26.0 s |
| `B=4` | 23.2 tok/s | 79.6 tok/s | 2.77 s | 63.3 s |
| `B=8` | 13.0 tok/s | 85.3 tok/s | 5.21 s | 119.5 s |

![Throughput–Interactivity Curve (NVIDIA GB10)](benchmarks/throughput_interactivity_gb10.png)

> **Known limitation:** prefill currently runs one request at a time and blocks decoding while it runs. That's why the llama-benchy averages at `B≥4` are well below the pure-decode numbers, and why cold TTFT grows linearly with concurrency. Batched/chunked prefill is the next optimization.


## Quick Start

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
