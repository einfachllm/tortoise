![Tortoise — Rust + Blackwell CUDA Inference Engine](assets/tortoise-banner.png)

# Tortoise

**Your own fast AI coding assistant on an NVIDIA DGX Spark.** No cloud, no subscription, and your code never leaves your machine.

Tortoise runs the **Qwen4-35B-A3B** model and gives your apps the same kind of connection they use for OpenAI, so most AI coding tools and chat apps can use it right away.

## What you need

- An **NVIDIA DGX Spark**, or a Linux PC with a large-memory NVIDIA Blackwell GPU (such as an RTX PRO 6000)
- About **60 GB** of free disk space
- An internet connection for the one-time download

## Setup in 3 steps

Open a terminal on your DGX Spark and copy these commands one by one.

**1. Install Tortoise**

```bash
curl -fsSL https://raw.githubusercontent.com/einfachllm/tortoise/main/install.sh | bash
```

If it tells you to add something to your `PATH`, run the line it shows you, or just open a new terminal.

**2. Download the model** (about 47 GB, this can take a while)

```bash
pip install -U huggingface_hub
```

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
```

Optional, makes answers faster (a small extra download):

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

**3. Start Tortoise**

```bash
tortoise-start
```

Loading takes about half a minute. Keep this terminal window open while you work; closing it stops Tortoise.

## Start working

In your app, add an **OpenAI-compatible** provider with these settings:

| Setting | Value |
| :--- | :--- |
| Base URL | `http://localhost:8089/v1` |
| API key | anything, for example `tortoise` (it isn't checked) |
| Model | `qwen4-35b-a3b-nvfp4` |

Using the app on another computer? Replace `localhost` with your DGX Spark's network address.

Tested with Kilo Code. Most apps that let you add an OpenAI-compatible provider should work.

To check that it's running:

```bash
curl http://localhost:8089/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"Say hello"}]}'
```

> **Privacy note:** by default, other devices on your network can reach Tortoise, and there is no password. To keep it on this machine only, start it with `HOST=127.0.0.1 tortoise-start`.

## Something not working?

| Problem | Fix |
| :--- | :--- |
| `tortoise-start: command not found` | Open a new terminal, or run `export PATH="$HOME/.local/bin:$PATH"` |
| `hf: command not found` | Open a new terminal after step 2's `pip install`. Older versions use `huggingface-cli download` instead of `hf download` |
| "Model not found" | The download isn't finished, or the model is in another folder: `MODEL_DIR=/your/folder tortoise-start` |
| Out of memory | Allow fewer apps at once: `MAX_SLOTS=4 tortoise-start` |
| Port 8089 already in use | `PORT=9000 tortoise-start`, then use port 9000 in your app |

## How fast is it?

On one DGX Spark (128 GB), Tortoise `v0.1.8`:

| | |
| :--- | :--- |
| **One person coding** | about **111 tokens (word pieces) per second** (`170 tok/s` structured JSON) |
| **8 coding agents at once** | **182 tokens per second** in total (`147 tok/s` at 4 agents) |
| **Reading a 32,000-token file** | about **7 seconds** (`4,706 tok/s` cold, `0.03 s` cached) |
| **Accuracy** | **20 / 20** on SparkModelBench fidelity (`24/24` 2-hop needles up to 128K) |

![Token generation: day 1 vs today](media/animations/02-token-generation-day1-vs-today.png)

Full results: **[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**.

## For developers

Tortoise (`qwen4-engine`) is a from-scratch **Rust + Blackwell (`sm_121` / `sm_120`) CUDA** inference engine built exclusively for **`Qwen4-35B-A3B-NVFP4`**. It exposes the **OpenAI Responses API** (`POST /v1/responses`), **Chat Completions** (`POST /v1/chat/completions`), and `/v1/completions`. Features: native QSA sparse attention (up to 1M context, experimental), sub-millisecond prefix caching, DFlash2 / MTP speculative decoding, and CUDA-graphed continuous batching. No vLLM, SGLang, llama.cpp, PyTorch, or Candle dependencies.

Official **SparkModelBench** 7-lane result ([PR #92](https://github.com/Enntity/sparkmodelbench/pull/92), `v0.1.8`, 1× GB10): **`68.4`** composite (`v0.1.7` `69.2` w/ `10/12` Quality), **20.0 / 20.0 fidelity** (`0.92482` NLL, `24/24` 2-hop needles up to 128K), **`110.6` code / `74.7` prose / `170.2` structured tok/s**, **`4,706 tok/s` 32K cold prefill** (`4.59M` replay), **`32.83 s` staggered C4**.

![SparkModelBench 7-Lane Progression (NVIDIA GB10)](benchmarks/sparkmodelbench_progress_gb10.png)

**Requirements:** Linux (`aarch64` / `x86_64`), Blackwell GPU (`sm_121` / `sm_120`), **CUDA 13.0+** (`libcudart`, `libcublas`, `libcublasLt`).

**`tortoise-start` settings** (environment variables): `MODEL_DIR`, `DRAFT_DIR`, `DRAFT_K` (default 3), `HOST` (default `0.0.0.0`), `PORT` (default 8089), `MAX_CONTEXT` (default 270336), `MAX_SLOTS` (default 8). Any extra arguments are passed to the engine; see `tortoise --help`. Without a draft model it uses native MTP-1.

**Build from source** (`TORTOISE_CUDA_ARCH` defaults to `sm_121` on `aarch64` and `sm_120` on `x86_64`):

```bash
cargo build --release
```

**Release verification.** GitHub Releases ship signed archives (`tortoise-linux-aarch64.tar.gz`, `tortoise-linux-x86_64.tar.gz`) with `SHA256SUMS.txt`, keyless Cosign signatures, and build provenance attestations:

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
