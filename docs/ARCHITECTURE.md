# Architecture

Tortoise is a single Rust binary that serves one model, `Qwen4-35B-A3B-NVFP4`, on one
Blackwell GPU. Everything is specialised for that pair: model dimensions are compile-time
constants (`src/model.rs`), the kernels are hand-written for `sm_120`/`sm_121`
(`cuda/kernels.cu`), and there is no framework layer between the HTTP server and the GPU.

```
 HTTP (axum, tokio)                    GPU thread ("qwen4-gpu-scheduler")          CUDA
 ─────────────────────────             ───────────────────────────────────        ──────────────
 responses_api.rs   ─┐                 scheduler.rs                               kernels.cu
 chat_completions.rs ├─ chat template  ┌ admit → prefix cache → slot ┐            cuBLASLt FP4
 tokenizer.rs        │  + tokenize     │ chunked / packed prefill    │──model.rs──▶ custom kernels
                     └─ InferenceJob ─▶│ batched decode (CUDA graphs)│            CUDA graphs
   SSE / JSON  ◀── JobEvent::Token ────│ MTP / DFlash2 speculation   │            (one stream)
   output parser (think / text / tool) └─────────────────────────────┘
```

## Source map

| File | Role |
| :--- | :--- |
| `src/main.rs` | CLI (`clap`), loads tokenizer, model, optional MTP / DFlash2, starts scheduler and HTTP server. |
| `src/responses_api.rs` | Router, OpenAI Responses API, `ResponseStore` (for `previous_response_id`). |
| `src/chat_completions.rs` | Chat Completions, `/v1/completions`, `/tokenize`. |
| `src/tokenizer.rs` | Byte-level BPE tokenizer, streaming output parser (`<think>`, text, `<tool_call>` XML), schema-aware tool argument decoding. |
| `src/scheduler.rs` | The only thread that touches the GPU: admission, prefix caches, prefill planning, decode loop, speculative decoding. |
| `src/model.rs` | Weights, `SessionCache` (per-slot KV/state), `Workspace` (activations, CUDA graphs), forward passes. |
| `src/mtp.rs` | Native Multi-Token Prediction head (`mtp.*` weights). |
| `src/dflash2.rs` | Optional external block drafter (DFlash2) with a 2048-token sliding-window cache. |
| `src/safetensors.rs` | Memory-mapped multi-shard safetensors loader and on-load quantization. |
| `src/cuda.rs` | FFI to `kernels.cu`, `DeviceBuf`, CUDA graph and cuBLAS wrappers. |
| `src/selftest.rs` | `--selftest-prefill`: batched vs. sequential prefill on the real model. |
| `cuda/kernels.cu` | All kernels (~90): NVFP4/FP8 GEMV/GEMM, MoE, Gated DeltaNet, QSA attention + sparse indexer, Hyper-Connections, sampling. |
| `build.rs` | Compiles `kernels.cu` with `nvcc -arch=$TORTOISE_CUDA_ARCH` into a static library. |

## Model

40 layers with a hidden size of 2048 and 4 Hyper-Connection streams (`HC_DIM = 8192`):

- **30 Gated DeltaNet layers** (linear attention, fixed-size recurrent state per sequence).
- **10 QSA layers** (every 4th layer, `is_full_attn_layer`): GQA attention (16 Q / 2 KV heads,
  head dim 256) over an FP8 KV cache, with the native sparse indexer: keys compressed 4:1,
  top-512 blocks (2048 tokens) selected per query, plus the local causal tail.
- **MoE** in every layer: 256 experts, top-8, plus a shared expert, all NVFP4.
- **PLE** n-gram embeddings injected at layer 1 (gathered on the CPU from memory-mapped FP8 shards).

Because 30 of 40 layers have constant-size state, decode stays almost flat with context length.

## Request flow

1. The HTTP handler renders the chat template into token IDs and records `system_prefix_len`
   (the end of the system prompt + tool definitions).
2. It sends an `InferenceJob` over an unbounded channel and streams `JobEvent`s back.
3. The scheduler thread admits the job into a free **slot** (`GpuSlot`: one `SessionCache` with
   KV/state for `--max-context` tokens), restoring the best cached prefix (below).
4. The prompt is prefilled in chunks. With nobody decoding, chunks of several requests are
   packed into one forward pass (≤ `--prefill-batch-tokens`, ≤ 8 sequences). While agents
   decode, each decode step is followed by at most `--prefill-chunk-busy` prefill tokens,
   rate-limited by a time credit (`--prefill-share`).
5. Decode: one CUDA graph per slot for `B=1`, one per batch size for `B=2..8`. With `B=1`
   (or `B<=2` for MTP-1), speculative decoding drafts tokens and verifies them in one
   CUDA-graphed pass, rolling back GDN/PLE state for rejected tokens.
6. Tokens stream back through the output parser, which splits thinking, text and tool calls.
7. On completion the slot's cache can be snapshotted into the `ResponseStore` or turn cache.

## Caches

| Cache | Key | Capacity | Purpose |
| :--- | :--- | :--- | :--- |
| Resident slot | `previous_response_id` | `--max-slots` | Next turn of a conversation continues in place; no copy. |
| `ResponseStore` | response id | `--max-stored-responses` | Restore a conversation whose slot was reused. |
| System prefix cache | exact token prefix + `cache_salt` | 8 entries, LRU | Snapshot taken at `system_prefix_len`, shared by every agent with the same system prompt + tools. |
| Turn prefix cache | token prefix + `cache_salt` | 24 entries / 24 GiB, LRU | Per-conversation snapshots; a longer turn replaces its own ancestor. |

Lookups pick the longest prefix that is strictly shorter than the prompt (at least one token is
always prefilled to produce logits); `cache_salt` partitions entries between tenants.
Snapshots are full device copies of the used part of a slot's cache.

## Memory

Almost everything is allocated at start-up:

- weights (NVFP4 experts and projections, BF16/FP8 elsewhere);
- per slot: QSA KV cache and indexer cache for `--max-context` tokens, GDN states, conv states;
  plus MTP / DFlash2 caches when enabled;
- one `Workspace` sized for `--prefill-batch-tokens` rows and `--max-context`.

The exception is prefix and response snapshots: each one allocates a device buffer sized to the
used part of the cache (GDN/PLE state plus QSA KV for `seq_len` tokens) when it is taken, within
the caps above.

Large `--max-context` × `--max-slots` products are the main memory risk on the 128 GB GB10.

## Constraints and couplings to know about

These are deliberate today, but changing one usually requires changing the others:

- **8 is a hard limit in several places:** `--max-slots` is clamped to `1..=8`, `MAX_PREFILL_SEQS` (packed prefill rows
  share the 8-row `verify_logits` buffer), batched decode graphs for `B=2..8`, and
  `DFLASH_BLOCK_SIZE`.
- **Workspace sizes follow chunk sizes.** MTP and DFlash2 workspaces are sized independently
  of `--prefill-batch-tokens`; MTP feeds its head in `PREFILL_CHUNK` sub-chunks and DFlash2
  ingests up to `DFLASH_SLIDING_WINDOW` (2048) rows at once, but its workspace is still sized
  for `PREFILL_CHUNK` (1024) rows. That mismatch, introduced when 0.1.4 removed the chunk cap,
  is the open DFlash2 out-of-bounds write (see the changelog).
- **One CUDA stream** (`g_stream`) and process-global cuBLASLt descriptors whose scale
  pointers are set per call. Safe because only the scheduler thread launches work; it rules out
  overlapping prefill and decode on separate streams without refactoring.
- **CUDA graphs bake in pointers and flags at capture time.** Verify graphs are keyed by
  `(slot, block size)` only, so `record_taps` is fixed by whichever caller captures first.
  This is safe because `main.rs` turns MTP off when a DFlash2 drafter is loaded.
- **Model dimensions are constants.** Supporting another checkpoint means reading them from
  `config.json` and dispatching to specialised kernels.

## Testing layers

See [`CONTRIBUTING.md`](../CONTRIBUTING.md): unit tests (no GPU), `--selftest-prefill`
(numerics on the real model), `scripts/gpu-smoke.sh` (all flag combinations end-to-end) and the
benchmarks in [`benchmarks/PERFORMANCE_LOG.md`](../benchmarks/PERFORMANCE_LOG.md).
