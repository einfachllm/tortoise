![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) and **Chat Completions API** (`POST /v1/chat/completions`) with sub-millisecond prefix caching, chunked & packed varlen batched prefill, and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

Measured locally on a single **NVIDIA GB10** (273 GB/s LPDDR5X, `Qwen4-35B-A3B-NVFP4`, greedy `temp=0`, 256 output tokens per agent).

There are two kinds of numbers below, and they measure different things:

- **llama-benchy (reproducible):** the standard `llama-benchy` harness against `/v1/chat/completions`. Its decode average includes time where decoding is paused while other requests prefill, so it is what a client actually sees. **Use these to compare with other engines.**
- **Pure decode (engine-internal):** the engine's own decode timers, measured while all slots are decoding at once. This is the upper bound the batched decode path can reach, not what a mixed workload gets today.

Full methodology, raw output and version history: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

### llama-benchy (`1K in / 256 out`, cold, no prefix cache — `v0.1.4`, `--mtp 1`)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Aggregate Decode (peak) | Prefill Total | Avg TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 69.3 tok/s *(86.8–92.4 real code/JSON)* | 69.3 tok/s | 70.0 tok/s | 1,146 tok/s | 0.83 s |
| `B=2` | 48.0 tok/s | **93.3 tok/s** | 97.0 tok/s | 1,469 tok/s | 1.18 s |
| `B=4` | **33.7 tok/s** | **123.1 tok/s** | **136.3 tok/s** | **1,947 tok/s** | **1.36 s** |
| `B=8` | **22.0 tok/s** | **156.0 tok/s** | **181.0 tok/s** | **2,314 tok/s** | **2.03 s** |

### llama-benchy (`32K cached prefix + 1K delta / 256 out`, coding-agent pattern — `v0.1.4`, `--mtp 1`)

| Concurrency | Per-Agent Decode | Aggregate Decode (avg) | Aggregate Decode (peak) | Cached TTFT | Cold 32K TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` | 69.2 tok/s | 69.2 tok/s | 70.0 tok/s | **0.58 s** | **8.36 s** (`3,553 tok/s`) |
| `B=2` | 43.4 tok/s | 81.5 tok/s | 88.0 tok/s | **0.87 s** | **14.5 s** |
| `B=4` | **33.0 tok/s** | **118.7 tok/s** | **133.7 tok/s** | **1.36 s** | **25.2 s** |
| `B=8` | **21.1 tok/s** | **147.3 tok/s** | **172.3 tok/s** | **2.17 s** | **47.3 s** |

![Throughput–Interactivity Curve (NVIDIA GB10)](benchmarks/throughput_interactivity_gb10.png)

> **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`):** `v0.1.4` (`--mtp 1`) scores **`62.30` (#25 / 37)** across all 7 lanes — **86.8 code / 76.7 prose / 92.4 structured tok/s**, **3,796–3,998 tok/s** cold prefill (`8K–128K`, `3,433` @ `262K`, `0.02–0.06 s` warm replay up to `4.12M tok/s`), **24/24** 2-hop needles (`16K–128K`), **10/12** RigMark Quality, and **35.26 s** staggered C4.
> **Native QSA Sparse Attention & 1M Context:** uses Qwen4's built-in 4:1 compressed QSA indexer (`budget=2048`) for both prefill and decode, keeping decode nearly flat up to 256K (**73.9 tok/s @ 32K**, **72.0 tok/s @ 64K**, **69.3 tok/s @ 128K**, **66.0 tok/s @ 256K**) with sub-second 1K warm TTFT up to 128K (`0.91 s`) and `--max-context 1048576` (1M) support.
> **Chunked & batched prefill:** enabled by default (`--prefill-batch-tokens 8192 --prefill-chunk-busy 2048 --prefill-share 1.0`). Tune `--prefill-chunk-busy 512 --prefill-share 0.5` to prioritize decode smoothness, or `--prefill-chunk-busy 4096` for maximum burst prefill throughput.
> **Native MTP (`--mtp 1|2|3`):** optional single-layer Multi-Token Prediction using the checkpoint's built-in `mtp.*` weights (`--mtp 0` default). Boosts real code/JSON decode to **86.8 / 92.4 tok/s** (`--mtp 1`, single + batched) and **90.8 / 96.5 tok/s** (`--mtp 2`) with zero prefill penalty (`~3.8–4.0K tok/s`).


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
