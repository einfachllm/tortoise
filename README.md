![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise (`qwen4-engine`)

From-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`** on **NVIDIA DGX Spark (GB10)** and Blackwell Linux workstations. Exposes the **OpenAI Responses API** (`POST /v1/responses`) and **Chat Completions API** (`POST /v1/chat/completions`) with native QSA sparse attention (up to 1M context), sub-millisecond prefix caching, DFlash2 / MTP speculative decoding, and CUDA-graphed continuous batching — zero vLLM, SGLang, llama.cpp, PyTorch, or Candle dependencies.

## Benchmarks (NVIDIA DGX Spark / GB10)

Official **SparkModelBench** 7-lane results ([PR #89](https://github.com/Enntity/sparkmodelbench/pull/89), `v0.1.6`, 1× GB10 128 GB): **`68.2`** composite score with **20.0 / 20.0 fidelity** (`0.92455` NLL, `24/24` 2-hop needles up to 128K) and **`10/12` RigMark Quality** (`4/4` coding).

![SparkModelBench 7-Lane Progression (NVIDIA GB10)](benchmarks/sparkmodelbench_progress_gb10.png)

| Metric | `v0.1.6` Result |
| :--- | :--- |
| **Fidelity & Needles** | **`20.0 / 20.0`** (`0.92455` NLL, `0` non-finite, **`24/24`** 2-hop needles `16K–128K`) |
| **Quality & Gates** | **`10/12`** RigMark Quality (`4/4` coding incl. Go `gofmt`) · **`15/15`** decode gates |
| **Decode (Single Stream)** | **`90.4` code** · `63.0` prose · **`126.3` structured** tok/s |
| **Concurrency (Code)** | C1 **`87.0`** (`95.9` stream) · C2 **`97.8`** · C4 **`127.1`** · **C8 `175.7`** tok/s |
| **Long-Context Prefill** | **`4,028` tok/s** @ 32K · `3,968` @ 64K · `3,619` @ 128K · `3,446` @ 262K (**`3.62M`** replay) |
| **Staggered C4** | **`36.09 s`** median wall · **`0.82 s`** max visible gap · `4/4` full streams |

![Throughput–Interactivity Curve (NVIDIA GB10)](benchmarks/throughput_interactivity_gb10.png)

Full benchmark tables, version history, and methodology: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

## Quick Start

> **Requirements:** Linux (`aarch64` / `x86_64`), Blackwell GPU (`sm_121` / `sm_120`), and **CUDA 13.0+** (`libcudart`, `libcublas`, `libcublasLt`).

```bash
# Install prebuilt binary (verifies SHA256SUMS.txt)
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash

# Run (v0.1.6 20/20-fidelity config with DFlash2; or replace --draft-dir/--draft-k with --mtp 1)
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
```

Build from source (`TORTOISE_CUDA_ARCH` defaults to `sm_121` on `aarch64` and `sm_120` on `x86_64`):
```bash
cargo build --release
```

## Release Verification

GitHub Releases ship signed archives (`tortoise-linux-aarch64.tar.gz`, `tortoise-linux-x86_64.tar.gz`) with `SHA256SUMS.txt`, keyless Cosign signatures, and build provenance attestations:

```bash
cosign verify-blob \
  --bundle SHA256SUMS.txt.sigstore.json \
  --certificate-identity-regexp "^https://github.com/einfachllm/tortoise/.github/workflows/release.yml@" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## License

[Apache License 2.0](LICENSE)
