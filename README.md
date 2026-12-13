![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) and **Chat Completions API** (`POST /v1/chat/completions`) with sub-millisecond prefix caching, chunked & packed varlen batched prefill, and CUDA-graphed continuous batching for local coding agents (e.g., Kilo Code) — no vLLM, SGLang, llama.cpp, PyTorch, or Candle.

## Benchmarks (NVIDIA DGX Spark / GB10)

Measured locally on a single **NVIDIA DGX Spark (GB10, `sm_121`, 273 GB/s LPDDR5X, 128 GB unified)** running **`Qwen4-35B-A3B-NVFP4`** via the official **SparkModelBench** 7-lane suite ([PR #89](https://github.com/Enntity/sparkmodelbench/pull/89), `v0.1.6` @ `f9d09c8`, `--dense-dtype fp8 --lm-head-dtype q2bf16 --hc-dtype fp8 --draft-k 3`).

Full version history and historical `llama-benchy` sweeps: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

![SparkModelBench 7-Lane Progression (NVIDIA GB10)](benchmarks/sparkmodelbench_progress_gb10.png)

### SparkModelBench 7-Lane Summary (`v0.1.6`, Official Score: **`68.2`**)

| Pillar (Max) | `v0.1.4` (`62.3`) | `v0.1.5` (`64.3`) | `v0.1.6` (**`68.2`**) | Headline Results (`v0.1.6`) |
| :--- | ---: | ---: | ---: | :--- |
| **Quality (25)** | 21.7 (`10/12`) | 18.3 (`8/12`) | **21.7 (`10/12`)** | `4/4` coding incl. both Go `gofmt` checks · `15/15` decode gates |
| **Fidelity (20)** | 13.5 | **20.0** | **20.0** | `0.92455` overall NLL (`1.32435` short / `0.61701` 32K, `0` non-finite) · **`24/24`** 2-hop needles (`16K–128K`) |
| **Staggered C4 (20)** | 12.1 (`35.26 s`) | 11.5 (`39.53 s`) | **11.5 (`36.09 s`)** | `0.82 s` max visible gap · `Full streams: True` all rounds |
| **Prefill (15)** | 9.0 | 8.8 | **9.0** | **`4,028 tok/s`** @ 32K · `3,968` @ 64K · `3,619` @ 128K · `3,446` @ 262K · up to **`3.62M tok/s`** replay |
| **Decode (12)** | 3.5 | 3.4 | **3.7** | **`90.4` code** · `63.0` prose · **`126.3` structured** tok/s (`15/15` gates) |
| **Concurrency (8)** | 2.5 | 2.3 | **2.4** | C1 **`87.0`** (`95.9` stream) · C2 **`97.8`** · C4 **`127.1`** · **C8 `175.7`** tok/s |

### RigMark Concurrency & Long-Context Prefill (`v0.1.6`)

| Concurrency | Aggregate Decode | Per-Stream Decode | Per-Stream TTFT | | Prefill Depth | Cold Prefill | Cold TTFT | Warm Replay |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `C=1` | **87.0 tok/s** | **95.9 tok/s** | 0.29 s | | `8K` | 3,801 tok/s | 2.15 s | **0.02 s** (`362K tok/s`) |
| `C=2` | **97.8 tok/s** | 55.8 tok/s | 0.37 s | | `32K` | **4,028 tok/s** | 8.13 s | **0.03 s** (`1.28M tok/s`) |
| `C=4` | **127.1 tok/s** | 34.3 tok/s | 0.67 s | | `64K` | **3,968 tok/s** | 16.52 s | **0.03 s** (`2.11M tok/s`) |
| `C=8` | **175.7 tok/s** | 23.5 tok/s | 0.81 s | | `128K` | 3,619 tok/s | 36.22 s | **0.05 s** (`2.51M tok/s`) |
| | | | | | `262K` | 3,446 tok/s | 76.07 s | **0.07 s** (**`3.62M tok/s`**) |

![Throughput–Interactivity Curve (NVIDIA GB10)](benchmarks/throughput_interactivity_gb10.png)

> **Native QSA Sparse Attention & 1M Context:** uses Qwen4's built-in 4:1 compressed QSA indexer (`budget=2048`) for both prefill and decode, keeping decode nearly flat up to 256K (**73.9 tok/s @ 32K**, **72.0 tok/s @ 64K**, **69.3 tok/s @ 128K**, **66.0 tok/s @ 256K**) with sub-second 1K warm TTFT up to 128K (`0.91 s`) and `--max-context 1048576` (1M) support.
> **Speculative Decoding (`--draft-dir` DFlash2 & `--mtp 1|2|3`):** supports `Qwen4-35B-A3B-Dflash2` (64K hot-vocab FP8 draft head, GPU `CandidateSelector`, CUDA-graphed drafting, `B=1..2` batched verify) and native zero-extra-VRAM MTP (`--mtp 1|2|3`) + CPU Suffix Automaton (`--suffix`).
> **Chunked & batched prefill:** enabled by default (`--prefill-batch-tokens 8192 --prefill-chunk-busy 2048 --prefill-share 1.0`) with L2-tiled Hyper-Connections (`HC_TILE=256`), zero-memset 32-aligned NVFP4 MoE, and `cuBLASLt` FP8 Tensor Cores (`M >= 8`).


## Quick Start

> **Requirements:** Linux (`aarch64` / `x86_64`), Blackwell GPU (`sm_121` / `sm_120`), and **CUDA 13.0+** runtime libraries (`libcudart`, `libcublas`, `libcublasLt`).

```bash
# Install (verifies SHA256SUMS.txt automatically for prebuilt releases)
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# Run (recommended v0.1.6 SparkModelBench 20/20-fidelity config with DFlash2)
qwen4-engine \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --draft-k 3 \
  --dense-dtype fp8 \
  --lm-head-dtype q2bf16 \
  --hc-dtype fp8 \
  --port 8089 \
  --max-context 270336 \
  --max-slots 8

# Or without DFlash2 (uses built-in checkpoint MTP-1 weights, zero extra download):
qwen4-engine \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --mtp 1 \
  --dense-dtype fp8 \
  --lm-head-dtype q2bf16 \
  --hc-dtype fp8 \
  --port 8089 \
  --max-context 270336 \
  --max-slots 8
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
