# Blackwell LLM Inference Optimization Guide (`sm_121` / `sm_120`)

An educational guide to the optimization techniques you can apply to **weights, CUDA kernels, KV caches, speculative decoding, and batching** when building or tuning a native LLM inference engine on NVIDIA Blackwell GPUs (such as DGX Spark GB10 `sm_121` and Blackwell `sm_120`).

> **How to read the numbers:** Concrete sizes and speedups below (e.g. `3.0 MiB` per expert, `~40 → ~80` tokens per expert, `5–6×` LM-head) were measured on the model shapes Tortoise ships (512-expert / top-10 MoE, hidden `2048`, `248K–262K` vocab). They show the *method*; recompute them for your own model shapes and GPU.

### Quick-Reference Cheat Sheet

| Bottleneck | Highest-Leverage Techniques | Section |
| :--- | :--- | :--- |
| **Decode (`B = 1`)** | 4-bit weights (`NVFP4`/`MXFP4`), Q2/BF16 LM-head, zero-idle sub-warps, register SSM state, MTP / DFlash2 | [§2](#2-weight--quantization-techniques), [§3](#3-moe-mixture-of-experts-kernel-techniques), [§4](#4-recurrent--linear-attention-kernels-gdn--householder-gdp), [§6](#6-speculative-decoding-batching--scheduling) |
| **Prefill (Compute / L2)** | Exact `MXFP4→MXFP8` Tensor Core MoE, L2-resident tiles, larger chunks (`4096`), WY-form linear attention, TC sparse indexers | [§2B](#b-exact-mxfp4--mxfp8-conversion-for-tensor-core-prefill), [§3](#prefill-t--10244096), [§4](#4-recurrent--linear-attention-kernels-gdn--householder-gdp), [§5](#5-sparse-attention-indexers--long-context-kv-cache) |
| **Long Context & VRAM** | `FP8` / Hadamard 4-bit KV (`q4`), split-KV flash-decoding, paged KV blocks, dynamic-chunk 1M indexing, NF4 `mmap` embeddings | [§2E](#e-4-bit-nf4-embedding--n-gram-tables-ple-engram), [§5](#5-sparse-attention-indexers--long-context-kv-cache) |
| **Multi-Agent Concurrency** | Concurrency-aware speculation scaling, chunked prefill + decode piggybacking, GPU-resident prefix caching, FSM jump-forward | [§5](#5-sparse-attention-indexers--long-context-kv-cache), [§6](#6-speculative-decoding-batching--scheduling) |
| **Launch Overhead** | Full & piecewise CUDA Graphs, PDL (`griddepcontrol`), elementwise epilogue fusions, async 1-step-ahead scheduling | [§7](#7-launch-overhead--kernel-fusion) |
| **Cold Start / Load Time** | Offline repacked disk cache, `mmap` + pinned staging buffers + parallel H2D copies | [§2F](#f-fast-cold-loads--disk-cached-repacking) |

---

## 1. Start with the Roofline: Bandwidth vs. Compute

Every LLM inference workload falls into one of two regimes:

- **Decode (memory-bandwidth bound):** Generating 1–8 tokens per sequence reads gigabytes of model weights per step while doing very few FLOPs per byte. Your ceiling is:
  $$\text{Max tok/s} \approx \frac{\text{DRAM Bandwidth (GB/s)}}{\text{Active Weight} + \text{KV/State Read per Token (GB)}}$$
  *Don't forget the KV term:* at short context the active weights dominate, but at 64K–1M context the KV cache (and indexer keys) read per token can match or exceed the weight bytes — that is why KV compression and sparse attention (Section 5) matter for decode, not only for capacity.
  *How to speed up decode:* shrink active weight bytes (quantization), eliminate wasted warp lanes & kernel launches, keep states in registers/SMEM, and amortize weight reads across multiple tokens (speculative decoding & continuous batching).
- **Prefill (compute & L2-cache bound):** Processing 2K–4K+ tokens at once reuses every weight matrix across thousands of tokens, shifting the bottleneck to **Tensor Core TFLOPS**, **L2 cache reuse**, and **attention / recurrence parallelism**.
  *How to speed up prefill:* use native FP8/MXFP8/NVFP4 Tensor Cores, increase chunk size so experts get enough tokens per GEMM, share KV loads across query heads, and keep intermediate buffers inside L2 cache.

**Measure against the roofline, not against the last commit.** Follow a 3-step profiling loop before optimizing:
1. **Timeline (`nsys`):** Find host syncs, CPU scheduling gaps, and which 3–5 kernels dominate wall-clock time.
2. **Roofline (`ncu`):** Compute *achieved bandwidth = bytes moved / kernel time* (`dram__bytes.sum` / `gpu__time_duration`) against device peak (≈ `273 GB/s` LPDDR5X on DGX Spark GB10), plus Tensor Core utilization and achieved occupancy. A decode kernel at 85–90% of peak is done; one at 40% has headroom regardless of how much faster it got.
3. **Registers (`ptxas -v`):** Confirm register counts and **0 stack spills** on every hot kernel.

---

## 2. Weight & Quantization Techniques

### A. Native 4-Bit Formats (`NVFP4` & `MXFP4`)
- **`NVFP4` (`E2M1` + `E4M3` FP8 block-16 scales + one FP32 per-tensor scale):** ~4.5 bits/weight, i.e. ~3.6× smaller than BF16, with native Tensor Core support (the engine's `cublaslt_gemm_nvfp4_nt` wrapper around cuBLASLt block-scaled GEMM) and 128-bit (`uint4`) coalesced decode loads. The second-level FP32 tensor scale is what keeps the small `E4M3` block scales in range — don't drop it when converting checkpoints.
- **`MXFP4` (`E2M1` + `UE8M0` block-32 scales):** ~4.25 bits/weight (OCP Microscaling standard), common for large MoE checkpoints. Decode with 128-bit `uint4` loads + the `__nv_cvt_fp4x2_to_halfraw2` intrinsic (`cuda_fp4.h`) to unpack in registers with zero spills. Because `UE8M0` scales are pure powers of two, applying them is an exponent add, not a multiply.
- **Repack offline into kernel-native layout.** Interleave/transpose weights and scales once at load time so that each thread's `uint4` load contains exactly the values (and the scale) it needs. Runtime layout shuffles in the hot loop cost more than the dequant math.

### B. Exact `MXFP4 → MXFP8` Conversion for Tensor-Core Prefill
- Every 4-bit `E2M1` value (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`) is **exactly representable** in 8-bit `E4M3` FP8, and both MX formats use the same `UE8M0` block-32 scales.
- During prefill, you can widen MXFP4 weights into MXFP8 via a **16-entry byte LUT** (no floating-point math, zero quantization loss; one `prmt`/byte-permute per 4 values is enough) and swizzle scales into Blackwell's `128×4` scale-factor layout, unlocking the native block-scaled FP8 Tensor Core path (the engine's `cublaslt_gemm_mxfp8_nt` wrapper around cuBLASLt block-scaled GEMM, `172+ TFLOPS` measured on GB10) at **half the L2 footprint** of BF16 (`3.0 MiB` vs `6.0 MiB` per expert for a `3 × 2048 × 512` expert).
- *Why not run FP4 × FP4 directly?* You can for the weights, but the activations would also need FP4 quantization, which costs quality during prefill. FP8 × FP8 keeps activations accurate while weights stay bit-exact.

### C. Hybrid Precision (`FP8` for Sensitive Layers, `4-Bit` for Bulk Experts)
- Keep **BF16-trained linear attention, dense FFNs, and shared experts** in **`FP8`** with per-row (or per-block) scales — 2× smaller than BF16 and, in our NLL/needle/tool-call gates, indistinguishable from BF16 — while serving **natively 4-bit routed MoE experts** in `NVFP4`/`MXFP4`. "Near-lossless" must be *verified per model*, not assumed: always gate on NLL and task quality (Section 8).
- Keep tiny sensitivity-critical tensors (norms, MoE router gates, decay/beta projections, conv1d filters) in **BF16/FP32** — they cost almost zero bytes but protect numerical stability. Router logits in particular should be computed in FP32: a single flipped top-k expert choice changes the output far more than any weight rounding.

### D. Two-Stage `Q2 / BF16` Rescore LM-Head
- A `248K–262K` vocabulary LM-head in BF16 is `1.0–1.6 GB` — reading it every token wastes a huge slice of decode bandwidth.
- **Solution:** Screen the full vocab with a compact **2-bit (`Q2`, group-64 scales)** weight pass (`~0.1 GB`) to select the top-1024 candidates per token, then rescore those candidates (plus all special/control tokens) with exact **BF16** weights. This cuts LM-head latency ~**5–6×**.
- **Caveats to state honestly:**
  - The result is *exact greedy argmax whenever the true argmax survives the Q2 screen*. With a 1024-wide shortlist this is practically always true, but it is a high-probability guarantee, not a mathematical one. Track a "screen miss" counter (compare against a full BF16 pass on a sample of steps) in your quality gate.
  - For **temperature / top-p sampling**, probabilities are computed over the shortlist only; tail mass outside it is dropped. That is fine for top-p ≤ 0.95-style sampling, but not for exact full-distribution sampling or log-prob APIs.
  - The BF16 copy must stay resident for rescoring, so memory grows by the Q2 table (~+6–10% of the LM-head); only *bandwidth per token* goes down.

### E. 4-Bit `NF4` Embedding / N-Gram Tables (`PLE Engram`)
- Large CPU/RAM-resident lookup tables (like 20–40 GB PLE n-gram embeddings) can be quantized once offline to **4-bit NormalFloat (`NF4`)** with a per-row BF16 scale (`66 B/row` for 128-dim rows) and zero-copy `mmap`'d — saving **~50% system/unified RAM vs the FP8 table** (~75% vs BF16) with no measurable NLL change on our gates and faster cold loads.
- Lookup tables are read *sparsely* (a few rows per token), so their cost is random-access latency, not bandwidth: disable readahead (`MADV_RANDOM`) and prefetch the rows for the next tokens asynchronously (several I/Os in flight) to hide NVMe page-fault latency during speculative decode.

### F. Fast Cold Loads & Disk-Cached Repacking
- Quantizing/repacking weights (e.g., building the `Q2` LM-head, `NF4` PLE tables, or kernel-native 4-bit layouts) at every startup can add 30–60 s of cold-start latency. Cache derived artifacts on disk keyed by checkpoint fingerprint, and stream safetensors shards via `mmap` + pinned staging buffers + parallel H2D copies to cut cold loads down to a few seconds (e.g. `~7 s` with cached `NF4` PLE).

---

## 3. MoE (Mixture-of-Experts) Kernel Techniques

### Decode (`T = 1..8`)
- **Zero-idle-lane sub-warps:** Match your warp/sub-warp width to the number of K-blocks so no threads sit idle. For example, when `K = 768` (`24` blocks of 32), use **8-lane sub-warps** (`3` blocks/lane = 100% lane utilization, 4 rows/warp, and 3-step shuffle reductions).
- **SMEM activation caching:** Load the input token vector (`x_row` for `w1`, `h_row` for `w2`) into shared memory **once per CTA** so all rows in the block reuse it without hitting global memory.
- **Fuse the activation into `w1`:** Compute gate and up projections in the same kernel and apply SwiGLU (`silu(g) * u`) in registers before writing `h`, so the `2×` wider intermediate never touches DRAM.
- **Slot-parallel `w2` reduction:** Instead of looping sequentially over all `top_k` experts inside one warp, launch a 2D grid across `(output_tiles, T * top_k)` so every active expert runs in parallel across SMs, accumulating weighted outputs into FP32 scratch via low-contention `atomicAdd`.
  - *Trade-off:* FP32 `atomicAdd` order is nondeterministic, so outputs can differ in the last bits run-to-run. If you need bit-reproducible runs (debugging, regression diffs), keep a deterministic path (per-slot scratch + fixed-order reduction) behind a flag.
- **Routing on the GPU:** Compute router softmax/sigmoid, top-k, and renormalization in one small kernel and keep expert IDs on the device — a host round-trip for routing costs more than the whole expert GEMV at `T = 1`.

### Prefill (`T = 1024..4096+`)
- **GPU Expert Bucketing:** Count tokens per expert, compute exclusive prefix sums, and scatter `(token, slot)` indices on the GPU so every active expert runs as one dense GEMM (grouped GEMM over the experts with work).
- **L2-Resident Weight Streaming:** Keep each expert's dequantized/widened weight tile (`3–6 MiB`) well inside L2 (GB10 has `24 MiB`; discrete `sm_120` cards have much larger L2 — query `cudaDevAttrL2CacheSize` instead of hard-coding) so the GEMM reads weights from L2 instead of DRAM. Optionally pin the current tile with an L2 access-policy window (`cudaAccessPropertyPersisting`).
- **Larger Prefill Chunks (`max_t = 4096`):** Doubling chunk size doubles the average tokens per expert (`T × top_k / E`: `2048 × 10 / 512 ≈ 40 → 80`), cutting per-token weight-load and kernel-launch overhead roughly in half. Keep in mind that `T × top_k / E` is only the *mean* — routing skew often sends 2–3× average tokens to hot experts, which dominate grouped-GEMM tail latency. The upper limit is activation/scratch memory and time-to-first-token for other users (see chunked prefill in Section 6).

---

## 4. Recurrent / Linear Attention Kernels (GDN & Householder GDP)

- **Register-Resident SSM State:** Keep each head's recurrent state matrix directly in thread registers instead of reloading it from SMEM/GMEM on every token step.
- **Tune Warp Split for Occupancy & Zero Spills:** Split the `d` dimension across warps (e.g., 4 warps × `rS[32]` instead of 2 warps × `rS[64]`) to halve register pressure (~95 → ~50 regs/thread), guarantee **0 stack spills**, and allow more resident warps per SM.
- **Chunked (WY-form) prefill:** For prefill, don't run the recurrence token-by-token: split the sequence into chunks (32–64 tokens), build the intra-chunk WY/UT representation with Tensor Core GEMMs, and only carry the state across chunk boundaries. This turns a sequential scan into mostly matmuls.
- **Accumulate the state in FP32:** Decay products over thousands of steps underflow/drift quickly in BF16. Store and update recurrent states in FP32 even when weights are 4-bit.
- **Fuse Projections at Load Time:** Concatenate parallel projections that share the same normalized input (e.g., `[wq; wk; wv; wo_gate]` → `w_qkvz`) at load time to cut kernel launches and improve DRAM coalescing.
- **Single-Launch GPU State Rollback:** When using speculative decoding with recurrent layers, snapshot per-step SSM/conv states during verify and restore them on rejection with **one GPU kernel** reading a persistent device pointer table (replacing dozens of per-layer `cudaMemcpyAsync` calls).

---

## 5. Sparse Attention, Indexers & Long-Context KV Cache

- **Tensor-Core Sparse Indexers:** Computing lightning-indexer scores `sum_h w[t, h] * relu(q[t, h] · k[j])` with a BF16 (or FP8) Tensor Core GEMM (`[T*H, D] × [S, D]^T`) followed by a coalesced ReLU-weighted reduction is **15–50× faster** than scalar dot-product loops at 4K–64K+ context. Select top-K with a radix/histogram select, not a full sort.
- **Shared-KV MQA / GQA Attention:** When multiple query heads share one KV head (e.g., 16 Q heads : 1 KV head), put all Q heads of a token in **one CTA** and cooperatively stage KV tiles into `<= 16 KiB` of shared memory — cutting KV DRAM/L2 reads by up to **`16×`**.
- **Split-KV ("flash-decoding") for long-context decode:** At `T = 1` there is only one query row per head, so a single CTA per head leaves most SMs idle at 100K+ context. Split the KV range across many CTAs, have each write a partial `(max, sum, out)` triple, and merge them with a small log-sum-exp reduction kernel.
- **Dynamic-Chunk 1M Sparse Indexing:** Keep a fixed-size indexer score scratchpad and automatically shrink the prefill chunk size at very long contexts (>135K) so sparse top-K attention stays active all the way to **1M tokens** with zero extra VRAM.
- **Compressed KV Caches (`FP8` & Hadamard 4-Bit Lloyd-Max):**
  - **`FP8` KV cache:** Cuts KV memory in half vs BF16 with minimal accuracy impact (use per-head or per-token scales, not one global scale).
  - **Hadamard-rotated 4-bit Lloyd-Max KV (`--kv-dtype q4`):** Apply a fast warp-register Walsh-Hadamard transform (FWHT) to spread outliers uniformly before 4-bit Lloyd-Max quantization, cutting KV VRAM another **50%** (`~5.5 GiB`/slot at 1M context). *Why only one inverse transform:* the Hadamard matrix `H` is orthogonal, so rotating both `q` and `k` leaves `q·k` unchanged (no inverse for keys), and `Σ p_j · (H v_j) = H · Σ p_j v_j`, so values need a single inverse FWHT on the attention output.
- **Paged KV Blocks & GPU-Resident Prefix Caching (Radix / Block-Hashed):** Pre-allocated contiguous KV slots trap unused VRAM inside short requests and cap concurrency. Managing KV as fixed-size non-contiguous pages (`PagedAttention`-style block tables) eliminates fragmentation and pairs naturally with a GPU-resident radix tree (`RadixAttention`) or content-hashed block cache for **zero-copy** prefix sharing across multi-turn agents (avoiding multi-GB host-RAM snapshot copies on every hit). For hybrid SSM/linear-attention models, checkpoint recurrent states at block/radix boundaries so prefix hits can resume without re-running the recurrence. *(Trade-off: ~2–5% indirect-lookup overhead in attention kernels and more complex KV pool management.)*

---

## 6. Speculative Decoding, Batching & Scheduling

### Speculative Decoding
- **Native MTP (Multi-Token Prediction) + Prompt KV Prefill:** Populate the MTP drafter's KV cache during prompt prefill (cheap projection-only pass) so the drafter attends to the full prompt context from token 1.
- **External Drafters (`DFlash2`) + CPU Suffix Automaton:** Pair a lightweight neural drafter with a zero-cost CPU suffix automaton (great for code edits, JSON, and repeated identifiers) for **2–3×** single-stream speedups on favourable (repetitive / structured) workloads; open-ended prose gains less.
- **CUDA-Graphed Batched Verify & Rollback:** Capture the decode + verify + rollback path into persistent CUDA Graphs with GPU-side `d_n_accept` early-exit to eliminate host launch overhead.
- **Sampling correctness:** Greedy verify is trivially exact. With temperature sampling, use proper speculative *rejection sampling* (accept with `min(1, p_target / p_draft)`, resample from the normalized residual on rejection) — otherwise the output distribution silently changes.

#### How Native MTP Works (Sequential Draft Rollout)

Built into the checkpoint (e.g., `NemoChonk-Nano-95B`): one lightweight MTP layer rolls out `K` draft tokens sequentially (`K = 2` default), then the target model verifies all `K + 1` tokens in one parallel pass.

```mermaid
flowchart LR
    T["Target (t0, h0)"] --> D["MTP Head x K (d1..dK)"]
    D --> V["Target Verify (T = K+1)"]
    V --> A["Accept 1..K+1 + Restore"]
    A --> T
```

#### How DFlash2 Works (Parallel Block-Diffusion Draft)

External lightweight drafter (used on `Qwen4` and `Flash-Next`): ingests multi-layer target features and predicts all `K` draft tokens in **one parallel forward pass** (optionally paired with CPU Suffix Automaton).

```mermaid
flowchart LR
    T["Target Features (h_ctx)"] --> D["DFlash2 1-Pass Block (d1..dK)"]
    S["CPU Suffix (optional)"] -.-> V
    D --> V["Target Verify (CUDA Graph)"]
    V --> A["Accept 1..K+1 + Rollback"]
    A --> T
```

### Concurrency-Aware Speculation (The MoE Scaling Law)
- On bandwidth-bound GPUs with many routed experts (e.g., 512 experts, top-10), verifying `N` tokens touches up to `N × top_k` **distinct** experts. Only the dense/shared/attention weights are amortized across the verified tokens; expert bytes grow almost linearly with `N`.
  - At **`B = 1`**, dense/linear-attention weights are a large share of the bytes, so verifying `2–3` tokens at once (`MTP-2` or `DFlash2`) gives a large net speedup.
  - As **`B` grows (`B = 4..8`)**, `B × top_k` already touches a large fraction of all experts, so DRAM is saturated by real tokens; every rejected speculative token is pure wasted bandwidth.
- **Solution:** Use **dynamic concurrency-aware speculation** — scale draft length down as active batch size increases (e.g., `B = 1 → MTP-2`, `B = 2 → MTP-1`, `B >= 3 → MTP-0` or adaptive per-slot variable-length trimming) to maximize both single-user latency and multi-agent aggregate throughput. Better still, drive the draft length from the *measured* per-slot acceptance rate rather than a fixed table.

### Continuous Batching & Scheduling
- **Chunked prefill & decode piggybacking:** Don't let one 100K-token prompt stall every other user's decode. Prefill long prompts in fixed token-budget chunks and interleave active decodes — or better, **piggyback active decode tokens into the same forward pass as the prefill chunk** (unified batching) so decode tokens reuse the prefill weight reads nearly for free (~15–30% higher throughput under mixed prefill+decode load).
- **Structured output (FSM) & jump-forward decoding:** For JSON/tool-calling agents, compile schemas into a compressed finite-state machine (`xgrammar`-style) for microsecond logit masking, and **jump-forward** over deterministic boilerplate spans (`{"name": "`, `", "arguments": {`) in a single prefill step instead of burning 10–30 decode steps.
- **No host syncs in the decode loop:** Sampling (argmax / top-k / top-p), stop-token checks, and accept-length bookkeeping should all happen on the GPU; copy only the new token IDs back with an async copy into pinned memory and overlap tokenization/streaming on the CPU with the next GPU step.

---

## 7. Launch Overhead & Kernel Fusion

At `T = 1`, a 40–60-layer model launches hundreds of small kernels per token; at a few µs each, launch gaps alone can cost 10–30% of decode time.

- **Full & Piecewise CUDA Graphs:** Capture steady-state decode shapes (per batch size / draft length bucket) into persistent CUDA Graphs with stable pointers (device-side indirection tables) so graphs never need re-capture. For **mixed chunked-prefill + decode** batches where variable-length attention breaks full-graph capture, use **piecewise CUDA Graphs** — capture the GEMM/MoE/norm segments and leave only dynamic attention eager.
- **1-Step-Ahead Async CPU Scheduling:** Prepare the *next* step's batch metadata, block tables, grammar/FSM masks, and suffix lookups on the CPU while the GPU executes the current forward pass, hiding host overhead completely (essential in Python frameworks; still helpful in Rust/C++ once grammar masking or suffix search runs per step).
- **Programmatic Dependent Launch (PDL):** On `sm_90+` (including `sm_120`/`sm_121`), launch with `cudaLaunchAttributeProgrammaticStreamSerialization` and use `griddepcontrol.launch_dependents` / `griddepcontrol.wait` (`cudaGridDependencySynchronize`) so the next kernel's prologue (index math, SMEM setup, weight prefetch) overlaps the previous kernel's tail. Works inside CUDA Graphs.
- **Fuse the cheap elementwise ops:** residual-add + RMSNorm (+ FP8 activation quant) in one kernel; RoPE fused into the QKV projection epilogue; SwiGLU fused into `w1` (Section 3); gating multiplies fused into output projections. Each fusion removes one full read+write of the hidden state and one launch.

---

## 8. Key Blackwell (`sm_121` / `sm_120`) Hardware Guardrails

1. **Know which Blackwell you have.** Consumer/workstation Blackwell (`sm_120`) and GB10 (`sm_121`) do **not** have the datacenter `sm_100` features (`tcgen05` / UMMA, Tensor Memory, 2-CTA MMA); Hopper `wgmma` is also `sm_90a`-only. Their Tensor Cores are driven by warp-level `mma.sync`, including the block-scaled FP4/FP6/FP8 variants (`kind::mxf8f6f4`, `kind::mxf4nvf4`), which require compiling for the architecture-specific target (`sm_120a` / `sm_121a`). Kernels or libraries tuned for B200 will not simply port.
2. **Respect the 64 KiB SMEM/L1 Carveout Cliff:** The SM has a 128 KiB unified L1/SMEM; the shared-memory carveout is chosen from `{0, 8, 16, 32, 64, 100}` KiB. Once the resident CTAs need more than 64 KiB, the driver switches to the 100 KiB carveout and L1 drops to **28 KiB**. Budget per CTA (static + dynamic SMEM **+ 1 KiB system-reserved**): `(smem + 1 KiB) × CTAs/SM <= 64 KiB` → `<= ~20.3 KiB` for 3 CTAs/SM, `<= 31 KiB` for 2 CTAs/SM. Set `cudaFuncAttributePreferredSharedMemoryCarveout` explicitly instead of relying on the driver's heuristic, and confirm the achieved occupancy in Nsight Compute.
3. **Use TMA for regular tiles, `cp.async.cg` / `uint4` for irregular gathers — and avoid `L2::cache_hint` on CUDA 13 `ptxas`:** `sm_120`/`sm_121` support TMA (`cp.async.bulk.tensor`), which shines for regular 2D/3D attention and prefill tiles with minimal address math, whereas plain `cp.async.cg.shared.global` or 128-bit `uint4` loads are simpler and faster for irregular MoE/decode gathers. We observed miscompiles/odd uniform-register allocation on `sm_90+` with the `L2::cache_hint` variant of `cp.async.cg` under CUDA 13 `ptxas`; plain `cp.async.cg.shared.global` is safe (re-test when upgrading the toolkit).
4. **Keep Stack Spills at Zero:** Audit every hot kernel with `ptxas -v` (or `-Xptxas -warn-spills`) — local-memory spills turn into extra DRAM traffic and immediately eat into decode bandwidth (LPDDR5X on GB10, GDDR7 on discrete `sm_120`).
5. **Unified memory on GB10:** CPU and GPU share the same LPDDR5X, so "VRAM" and system RAM compete for the same capacity *and* bandwidth. Avoid `cudaMallocManaged` page migration in hot paths, prefer explicit device allocations for weights/KV, and account for host-side tables (mmap'd embeddings, tokenizer, page cache) in your memory budget.
6. **Always Gate on Speed + Quality Together:** Verify both uninstrumented wall-clock throughput (with warm-up, fixed clocks/power mode, and several runs) and exact fidelity (NLL, `0` non-finite, needles, and tool-calling/code quality) after every major change. Profiling builds (`nsys`/`ncu`) change timings; never quote their numbers as throughput.
