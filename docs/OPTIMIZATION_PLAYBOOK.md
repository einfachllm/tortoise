# Blackwell LLM Inference Optimization Guide (`sm_121` / `sm_120`)

An educational guide to the optimization techniques you can apply to **weights, CUDA kernels, KV caches, speculative decoding, and batching** when building or tuning a native LLM inference engine on NVIDIA Blackwell GPUs (such as DGX Spark GB10 `sm_121` and Blackwell `sm_120`).

---

## 1. Start with the Roofline: Bandwidth vs. Compute

Every LLM inference workload falls into one of two regimes:

- **Decode (memory-bandwidth bound):** Generating 1–8 tokens reads gigabytes of model weights per step while doing very few FLOPs per byte. Your ceiling is:
  $$\text{Max tok/s} \approx \frac{\text{DRAM Bandwidth (GB/s)}}{\text{Active Weight Bytes per Token (GB)}}$$
  *How to speed up decode:* shrink active weight bytes (quantization), eliminate wasted warp lanes & kernel launches, keep states in registers/SMEM, and amortize weight reads across multiple tokens (speculative decoding & continuous batching).
- **Prefill (compute & L2-cache bound):** Processing 2K–4K+ tokens at once reuses every weight matrix across thousands of tokens, shifting the bottleneck to **Tensor Core TFLOPS**, **L2 cache reuse**, and **attention / recurrence parallelism**.
  *How to speed up prefill:* use native FP8/MXFP8/NVFP4 Tensor Cores, increase chunk size so experts get enough tokens per GEMM, share KV loads across query heads, and keep intermediate buffers inside L2 cache.

---

## 2. Weight & Quantization Techniques

### A. Native 4-Bit Formats (`NVFP4` & `MXFP4`)
- **`NVFP4` (`E2M1` + FP8 block-16 scales):** Cuts weight size ~4× vs BF16 with hardware Tensor Core support (`cublaslt_gemm_nvfp4_nt`) and 128-bit (`uint4`) coalesced decode loads.
- **`MXFP4` (`E2M1` + `UE8M0` block-32 scales):** Standard 4-bit microscaling format for large MoE models. Decode with 128-bit `uint4` loads + hardware `__nv_cvt_fp4x2_to_halfraw2` unpacks directly in registers with zero spills.

### B. Exact `MXFP4 → MXFP8` Conversion for Tensor-Core Prefill
- Every 4-bit `E2M1` value (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`) is **100% exactly representable** in 8-bit `E4M3` FP8, and both formats share the exact same `UE8M0` block-32 scales.
- During prefill, you can widen MXFP4 weights into MXFP8 via a **16-entry byte LUT** (zero floating-point math, zero quantization loss) and swizzle scales into Blackwell's `128×4` layout, unlocking **`172+ TFLOPS`** native MXFP8 Tensor Cores (`cublaslt_gemm_mxfp8_nt`) at **half the L2 footprint** of BF16 (`3.0 MiB` vs `6.0 MiB` per expert).

### C. Hybrid Precision (`FP8` for Sensitive Layers, `4-Bit` for Bulk Experts)
- Keep **BF16-trained linear attention, dense FFNs, and shared experts** in **`FP8`** (2× smaller than BF16, lossless output quality) while serving **natively 4-bit routed MoE experts** in `NVFP4`/`MXFP4`.
- Keep tiny sensitivity-critical tensors (norms, MoE router gates, decay/beta projections) in **BF16/FP32** — they cost almost zero bytes but protect numerical stability.

### D. Two-Stage `Q2 / BF16` Rescore LM-Head
- A `248K–262K` vocabulary LM-head in BF16 is `1.0–1.6 GB` — reading it every token wastes a huge slice of decode bandwidth.
- **Solution:** Screen the full vocab with a compact **2-bit (`Q2`)** weight pass (`~0.1 GB`) to select the top-1024 candidates per token, then rescore those candidates (plus all special/control tokens) with exact **BF16** weights. This cuts LM-head latency ~**5–6×** while keeping **exact greedy argmax**.

### E. 4-Bit `NF4` Embedding / N-Gram Tables (`PLE Engram`)
- Large CPU/RAM-resident lookup tables (like 20–40 GB PLE n-gram embeddings) can be quantized once offline to **4-bit NormalFloat (`NF4`)** with a per-row BF16 scale (`66 B/row`) and zero-copy `mmap`'d — saving **~50% system/unified RAM** with virtually lossless perplexity and faster cold loads.

---

## 3. MoE (Mixture-of-Experts) Kernel Techniques

### Decode (`T = 1..8`)
- **Zero-idle-lane sub-warps:** Match your warp/sub-warp width to the number of K-blocks so no threads sit idle. For example, when `K = 768` (`24` blocks of 32), use **8-lane sub-warps** (`3` blocks/lane = 100% lane utilization, 4 rows/warp, and 3-step shuffle reductions).
- **SMEM activation caching:** Load the input token vector (`x_row` for `w1`, `h_row` for `w2`) into shared memory **once per CTA** so all rows in the block reuse it without hitting global memory.
- **Slot-parallel `w2` reduction:** Instead of looping sequentially over all `top_k` experts inside one warp, launch a 2D grid across `(output_tiles, T * top_k)` so every active expert runs in parallel across SMs, accumulating weighted outputs into FP32 scratch via low-contention `atomicAdd`.

### Prefill (`T = 1024..4096+`)
- **GPU Expert Bucketing:** Count tokens per expert, compute exclusive prefix sums, and scatter `(token, slot)` indices in a single GPU block so every active expert runs as one dense GEMM.
- **L2-Resident Weight Streaming:** Keep each expert's dequantized/widened weight tile (`3–6 MiB`) well inside Blackwell's `24 MiB` L2 cache so the GEMM reads weights from L2 instead of DRAM.
- **Larger Prefill Chunks (`max_t = 4096`):** Doubling chunk size doubles the average tokens per expert (e.g., `~40 → ~80` on 512-expert MoE), cutting per-token weight-load and kernel-launch overhead in half.

---

## 4. Recurrent / Linear Attention Kernels (GDN & Householder GDP)

- **Register-Resident SSM State:** Keep each head's recurrent state matrix directly in thread registers instead of reloading it from SMEM/GMEM on every token step.
- **Tune Warp Split for Occupancy & Zero Spills:** Split the `d` dimension across warps (e.g., 4 warps × `rS[32]` instead of 2 warps × `rS[64]`) to halve register pressure (~95 → ~50 regs/thread), guarantee **0 stack spills**, and double active warps per SM.
- **Fuse Projections at Load Time:** Concatenate parallel projections that share the same normalized input (e.g., `[wq; wk; wv; wo_gate]` → `w_qkvz`) at load time to cut kernel launches and improve DRAM coalescing.
- **Single-Launch GPU State Rollback:** When using speculative decoding with recurrent layers, snapshot per-step SSM/conv states during verify and restore them on rejection with **one GPU kernel** reading a persistent device pointer table (replacing dozens of per-layer `cudaMemcpyAsync` calls).

---

## 5. Sparse Attention, Indexers & Long-Context KV Cache

- **Tensor-Core Sparse Indexers:** Computing lightning-indexer scores `sum_h w[t, h] * relu(q[t, h] · k[j])` with a BF16 Tensor Core GEMM (`[T*H, D] × [S, D]^T`) followed by a coalesced ReLU-weighted reduction is **15–50× faster** than scalar dot-product loops at 4K–64K+ context.
- **Shared-KV MQA / GQA Attention:** When multiple query heads share one KV head (e.g., 16 Q heads : 1 KV head), put all Q heads of a token in **one CTA** and cooperatively stage KV tiles into `<= 16 KiB` of shared memory — cutting KV DRAM/L2 reads by up to **`16×`**.
- **Dynamic-Chunk 1M Sparse Indexing:** Keep a fixed-size indexer score scratchpad and automatically shrink the prefill chunk size at very long contexts (>135K) so sparse top-K attention stays active all the way to **1M tokens** with zero extra VRAM.
- **Compressed KV Caches (`FP8` & Hadamard 4-Bit Lloyd-Max):**
  - **`FP8` KV cache:** Cuts KV memory in half vs BF16 with minimal accuracy impact.
  - **Hadamard-rotated 4-bit Lloyd-Max KV (`--kv-dtype q4`):** Apply a fast warp-register Walsh-Hadamard transform (FWHT) to spread outliers uniformly before 4-bit Lloyd-Max quantization, cutting KV VRAM another **50%** (`~5.5 GiB`/slot at 1M context) with only a single inverse FWHT at the attention output.

---

## 6. Speculative Decoding & Continuous Batching

### Speculative Decoding
- **Native MTP (Multi-Token Prediction) + Prompt KV Prefill:** Populate the MTP drafter's KV cache during prompt prefill (cheap projection-only pass) so the drafter attends to the full prompt context from token 1.
- **External Drafters (`DFlash2`) + CPU Suffix Automaton:** Pair a lightweight neural drafter with a zero-cost CPU suffix automaton (great for code edits, JSON, and repeated identifiers) for **2–3×** single-stream speedups.
- **CUDA-Graphed Batched Verify & Rollback:** Capture the decode + verify + rollback path into persistent CUDA Graphs with GPU-side `d_n_accept` early-exit to eliminate host launch overhead.

### Concurrency-Aware Speculation (The MoE Scaling Law)
- On bandwidth-bound GPUs with many routed experts (e.g., 512 experts, top-10):
  - At **`B = 1`**, dense/linear-attention weights dominate, so verifying `2–3` tokens at once (`MTP-2` or `DFlash2`) gives a large net speedup.
  - As **`B` grows (`B = 4..8`)**, `B × top_k` experts saturate DRAM bandwidth on their own; verifying speculative tokens that get rejected wastes bandwidth.
- **Solution:** Use **dynamic concurrency-aware speculation** — scale draft length down as active batch size increases (e.g., `B = 1 → MTP-2`, `B = 2 → MTP-1`, `B >= 3 → MTP-0` or adaptive per-slot variable-length trimming) to maximize both single-user latency and multi-agent aggregate throughput.

---

## 7. Key Blackwell (`sm_121` / `sm_120`) Hardware Guardrails

1. **Respect the 64 KiB SMEM/L1 Carveout Cliff:** Keep static + dynamic SMEM per CTA `<= 20.8 KiB` (for 3 CTAs/SM) or `<= 31.7 KiB` (for 2 CTAs/SM) so L1 cache stays at 64 KiB instead of dropping to 28 KiB.
2. **Avoid `L2::cache_hint` on `cp.async.cg` under CUDA 13:** Use plain `cp.async.cg.shared.global` to avoid `ptxas` 13.x odd uniform register issues on `sm_90+`.
3. **Keep Stack Spills at Zero:** Audit every hot kernel with `ptxas -v` — local-memory spills immediately bottleneck unified LPDDR5X bandwidth.
4. **Always Gate on Speed + Quality Together:** Verify both uninstrumented wall-clock throughput and exact fidelity (NLL, `0` non-finite, needles, and tool-calling/code quality) after every major change.
