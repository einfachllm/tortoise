# Blackwell LLM Inference Optimization Guide (`sm_121` / `sm_120`)

An educational catalogue of optimization techniques for a native LLM inference engine on NVIDIA Blackwell GPUs (DGX Spark GB10 `sm_121`, Blackwell `sm_120`). It covers measurement, weights, kernel building blocks, MoE, attention and KV cache, recurrent layers, the LM head and sampling, speculative decoding, scheduling, launch overhead, memory, numerics and hardware limits. It ends with an index of things that did **not** work.

> **How to read the numbers:** Concrete sizes and speedups (e.g. `3.0 MiB` per expert, `~40 → ~80` tokens per expert, `5–6×` LM-head) were measured on the model shapes Tortoise ships (512-expert / top-10 MoE, hidden `2048`, `248K–262K` vocab). They show the *method*; recompute them for your own model shapes and GPU.

## How this guide is organized

Each technique is a bullet with two tags.

**Status** — whether *this engine* does it today:

| Tag | Meaning |
| :--- | :--- |
| `[engine]` | Implemented in this repository (`src/`, `cuda/`). |
| `[engine, unmeasured]` | Implemented, but no benchmark is recorded in `docs/EXPERIMENTS.md` yet. |
| `[tried]` | Implemented, measured, and reverted. The lesson is in [§15](#15-negative-results-index). |
| `[idea]` | A known technique that this engine does not use yet. Worth evaluating; no claim that it helps here. |

**Lever** — the resource the technique saves. Every optimization moves one of these six:

| Lever | Saves | Typical regime |
| :--- | :--- | :--- |
| *bytes* | DRAM / L2 traffic | Decode, long context |
| *alu* | Instructions: dequant, FMAs, Tensor Core cycles | Prefill, dequant-heavy decode |
| *occ* | Idle lanes, idle SMs, register / SMEM pressure | Everywhere |
| *sync* | Kernel launches, host round-trips, CPU gaps | Decode at `T = 1` |
| *sched* | Tail effects, load imbalance, wasted speculative work | Batching, MoE, speculation |
| *num* | Accuracy, stability, reproducibility | Quantization, reductions |

### Quick-reference cheat sheet

| Bottleneck | Highest-leverage techniques | Sections |
| :--- | :--- | :--- |
| **Decode (`B = 1`)** | 4-bit weights, Q2/BF16 LM-head, zero-idle sub-warps, register SSM state, MTP / DFlash2, CUDA Graphs | [§2](#2-weights-and-quantization), [§4](#4-moe-kernels), [§6](#6-recurrent-and-linear-attention), [§7](#7-lm-head-and-sampling), [§8](#8-speculative-decoding) |
| **Small batch (`T = 2..16`)** | Unique-expert grouping, decode-once dequant, Longest-Job-First CTA order, batched LM-head | [§4C](#c-small-batch-t--216-verify-and-multi-slot) |
| **Medium batch (`T = 17..1023`)** | Per-expert dispatch (SIMT vs. Tensor Core by token count), 1-pass TC projections, GPU routing | [§4D](#d-medium-batch-t--171023) |
| **Prefill (compute / L2)** | Exact `MXFP4→MXFP8` Tensor Core MoE, L2-resident expert tiles, larger chunks, WY-form linear attention, TC sparse indexers | [§2B](#b-exact-mxfp4--mxfp8-for-tensor-core-prefill), [§4E](#e-prefill-t--10244096), [§5](#5-attention-and-kv-cache), [§6](#6-recurrent-and-linear-attention) |
| **Long context and VRAM** | FP8 / Hadamard 4-bit KV, split-KV flash-decoding, sparse indexers, paged KV, NF4 `mmap` tables | [§2E](#e-4-bit-nf4-embedding--n-gram-tables-ple-engram), [§5](#5-attention-and-kv-cache), [§12](#12-memory-loading-and-storage) |
| **Multi-agent concurrency** | Concurrency-aware speculation, chunked prefill + piggybacking, prefix caching, FSM jump-forward | [§8](#8-speculative-decoding), [§9](#9-batching-scheduling-and-serving) |
| **Launch overhead** | Full and piecewise CUDA Graphs, PDL, fusion, multi-stream overlap | [§10](#10-launch-overhead-fusion-and-concurrency) |
| **Cold start** | Disk-cached repacking, `mmap` + pinned staging + parallel H2D | [§12](#12-memory-loading-and-storage) |

---

## 1. Measure Against the Roofline

### A. The two regimes

- **Decode (memory-bandwidth bound).** Generating 1–8 tokens per sequence reads gigabytes of weights per step with very few FLOPs per byte. The ceiling is:
  $$\text{Max tok/s} \approx \frac{\text{DRAM bandwidth (GB/s)}}{\text{active weight bytes} + \text{KV / state bytes read per token}}$$
  *Don't forget the KV term:* at short context the active weights dominate, but at 64K–1M context the KV cache (and indexer keys) read per token can match or exceed the weight bytes. That is why KV compression and sparse attention ([§5](#5-attention-and-kv-cache)) matter for decode, not only for capacity.
  *How to speed up decode:* shrink active bytes (quantization), stop wasting lanes and launches, keep state in registers / SMEM, and amortize weight reads across several tokens (speculation, batching, expert deduplication).
- **Prefill (compute and L2 bound).** 2K–4K+ tokens reuse every weight across thousands of rows, so the bottleneck moves to Tensor Core throughput, L2 reuse, and attention / recurrence parallelism.
  *How to speed up prefill:* native FP8 / MXFP8 / NVFP4 Tensor Cores, chunks big enough that experts get many tokens per GEMM, shared KV loads across query heads, and intermediates that stay in L2.
- **The middle (`T = 2..1023`) is its own regime.** Verify batches, multi-slot decode and short prompts are too big for GEMV kernels and too small for GEMM tiles. Arithmetic intensity grows with *distinct* tokens per weight, so the right kernel depends on routing overlap and batch shape, not just `T`.

### B. Arithmetic intensity, quickly

- For a GEMM of `M × N × K` with `b`-byte weights: FLOPs ≈ `2·M·N·K`, weight bytes ≈ `N·K·b`. Intensity ≈ `2·M / b` FLOP/byte. With 4-bit weights (`b ≈ 0.53`), `M = 1` gives ~4 FLOP/byte, far below any GPU's ridge point, so decode GEMVs are always bandwidth bound.
- The ridge point (peak FLOP/s ÷ peak byte/s) tells you the `M` at which Tensor Cores start to pay. Below it, a well-coalesced SIMT kernel with in-register dequant usually wins. Above it, use `mma.sync` or cuBLASLt.
- For MoE, use *tokens per expert* (`T × top_k / E`, or the measured distinct count) as `M`, not `T`.

### C. The profiling loop

1. **Timeline (`nsys`):** find host syncs, CPU gaps between launches, and the 3–5 kernels that dominate wall time. Wrap engine phases in NVTX ranges so the timeline is readable. `[engine]` *(`NEMO_PROFILE=1` gives per-phase timings without `nsys`.)*
2. **Roofline (`ncu`):** achieved bandwidth = `dram__bytes.sum / gpu__time_duration` against device peak (≈ `273 GB/s` LPDDR5X on GB10), plus Tensor Core utilization and achieved occupancy. A decode kernel at 85–90% of peak is done; one at 40% has headroom however much faster it got. Useful sections: `SpeedOfLight`, `MemoryWorkloadAnalysis`, `Occupancy`, `WarpStateStats`, `SourceCounters`.
3. **Registers (`ptxas -v` / `-Xptxas -warn-spills`):** confirm register counts and **0 stack spills** on every hot kernel.
4. **SASS when it matters (`cuobjdump -sass`):** check that `uint4` loads became `LDG.E.128`, that unrolled loops really unrolled, and that no local-memory `LDL`/`STL` slipped in.
5. **Correctness tools:** `compute-sanitizer --tool memcheck` and `--tool racecheck` after any SMEM or indexing change.

### D. Benchmark hygiene

- Benchmark the uninstrumented binary. Never quote `nsys` / `ncu` timings as throughput.
- Warm up, fix clocks / power mode if the platform allows, and run several times. Report the spread, not the best run.
- Use a **fresh server process per configuration** in A/B runs, so caches, graphs and allocator state from the previous config don't leak into the next.
- On unified-memory machines, background file traffic (model downloads, large `cp`) can evict `mmap`'d tables from the page cache and make one run look slower. Keep the machine quiet during runs.
- Microbenchmark a kernel in isolation **and** measure the end-to-end change. Several experiments here won in isolation and lost end-to-end ([§15](#15-negative-results-index)).
- Gate every change on speed **and** quality together ([§14](#14-quality-gates)).

---

## 2. Weights and Quantization

### A. Native 4-bit formats (`NVFP4` and `MXFP4`)

- **`NVFP4`** `[engine]` · *bytes*: `E2M1` + `E4M3` FP8 block-16 scales + one FP32 per-tensor scale. About 4.5 bits per weight, ~3.6× smaller than BF16, native Tensor Core support (`cublaslt_gemm_nvfp4_nt`), 128-bit coalesced decode loads. The FP32 tensor scale keeps the small `E4M3` block scales in range; don't drop it when converting checkpoints.
- **`MXFP4`** `[engine]` · *bytes*: `E2M1` + `UE8M0` block-32 scales (OCP Microscaling). About 4.25 bits per weight, common for large MoE checkpoints. Decode with 128-bit `uint4` loads + `__nv_cvt_fp4x2_to_halfraw2` (`cuda_fp4.h`) to unpack in registers with zero spills. `UE8M0` scales are powers of two, so applying one can be an exponent add (`ldexpf` / integer add on the exponent field) instead of a multiply.
- **Repack offline into kernel-native layout** `[engine]` · *bytes, alu*: interleave or transpose weights and scales once at load time so each thread's `uint4` load holds exactly the values (and scale) it needs. Layout shuffles in the hot loop cost more than the dequant math.

### B. Exact `MXFP4 → MXFP8` for Tensor-Core prefill

- `[engine]` · *alu, bytes*: every `E2M1` value (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`) is **exactly representable** in `E4M3`, and both MX formats use the same `UE8M0` block-32 scales.
- During prefill, widen MXFP4 to MXFP8 with a **16-entry byte LUT** (no floating-point math, zero quantization loss; one `prmt` byte-permute per 4 values) and swizzle the scales into Blackwell's `128×4` scale-factor layout. That unlocks block-scaled FP8 Tensor Cores (`cublaslt_gemm_mxfp8_nt`, `172+ TFLOPS` on GB10) at **half the L2 footprint** of BF16 (`3.0 MiB` vs `6.0 MiB` per `3 × 2048 × 512` expert).
- *Why not FP4 × FP4?* The activations would also need FP4 quantization, which costs quality. FP8 × FP8 keeps activations accurate while weights stay bit-exact. (Measured: FP4 activations cut speculative acceptance, [§15](#15-negative-results-index) #8.)

### C. Hybrid precision

- **FP8 for BF16-trained layers, 4-bit for native-4-bit experts** `[engine]` · *bytes, num*: keep linear attention, dense FFNs and shared experts in FP8 with per-row or per-block scales — 2× smaller than BF16 and indistinguishable from it on our NLL / needle / tool-call gates — and serve natively 4-bit routed experts in NVFP4 / MXFP4. "Near-lossless" must be *verified per model*.
- **Keep tiny sensitive tensors in BF16 / FP32** `[engine]` · *num*: norms, router gates, decay / beta projections, conv1d filters. They cost almost no bytes. Compute router logits in FP32: one flipped top-k choice changes the output more than any weight rounding.
- **Per-layer sensitivity search** `[idea]` · *bytes, num*: quantize one layer (or one layer type) at a time, measure NLL delta, and spend precision only where it hurts. Often the first and last few layers, and attention output projections, are the sensitive ones.

### D. Two-stage `Q2 / BF16` rescore LM-head

- `[engine]` · *bytes*: a `248K–262K` vocab LM-head in BF16 is `1.0–1.6 GB` per token. Screen the full vocab with a **2-bit (`Q2`, group-64)** pass (~`0.1 GB`) to select the top-1024 candidates, then rescore those (plus all special / control tokens) with exact BF16 weights. LM-head latency drops ~**5–6×**.
- **Caveats to state honestly:**
  - The result is *exact greedy argmax whenever the true argmax survives the screen*. With a 1024-wide shortlist this is practically always true, but it is a high-probability guarantee, not a mathematical one. Track a screen-miss counter against a full BF16 pass on sampled steps.
  - For temperature / top-p sampling, probabilities are computed over the shortlist only. Fine for top-p ≤ 0.95-style sampling; not for exact full-distribution sampling or log-prob APIs.
  - The BF16 copy stays resident, so memory grows by the Q2 table (~+6–10% of the LM-head). Only bandwidth per token goes down.

### E. 4-bit `NF4` embedding / n-gram tables (`PLE Engram`)

- `[engine]` · *bytes*: quantize large RAM-resident lookup tables (20–40 GB PLE n-gram embeddings) once to **NF4** with a per-row BF16 scale (`66 B/row` for 128-dim rows) and `mmap` them zero-copy — **~50% less RAM than FP8** (~75% vs BF16), no measurable NLL change, faster cold loads.
- Lookups are *sparse*, so the cost is random-access latency, not bandwidth: disable readahead (`MADV_RANDOM`) `[engine]` and prefetch the next tokens' rows asynchronously (several I/Os in flight) `[engine]` to hide NVMe page faults during speculative decode.

### F. Quantization methods to evaluate

These change *how* the 4-bit (or 8-bit) values are chosen. They matter when you quantize BF16 checkpoints yourself instead of serving natively quantized ones.

- **Activation-aware scaling (AWQ-style)** `[idea]` · *num*: scale salient input channels up before quantization (and fold the inverse into the previous op) so the important weights get more resolution.
- **Error-compensating rounding (GPTQ-style)** `[idea]` · *num*: quantize columns one at a time and push the rounding error into the remaining columns using second-order (Hessian) information from calibration data.
- **Smooth activation outliers (SmoothQuant-style)** `[idea]` · *num*: move activation outliers into the weights with a per-channel scale, making W8A8 / W4A8 feasible.
- **Rotations (QuaRot / SpinQuant-style)** `[idea]` · *num*: multiply weights and activations by an orthogonal (Hadamard) matrix so outliers spread across channels, making 4-bit activations viable. The same trick already powers the q4 KV cache ([§5D](#d-kv-cache-compression-and-eviction)).
- **Codebook / vector quantization (AQLM / QuIP#-style)** `[idea]` · *bytes*: 2–3 bits per weight via learned codebooks, decoded through SMEM or register LUTs. Decode cost is high; only worth it when bytes are the hard limit. (A scalar 3-bit Lloyd-Max re-quantization of NVFP4 was tried and hurt acceptance, [§15](#15-negative-results-index) #29.)
- **W4A16 vs. W4A8 vs. W4A4** · *num, alu*: at decode, activations are tiny, so keep them BF16 (W4A16) `[engine]`. At prefill, W4A8 (FP8 activations) gets Tensor Cores with little loss `[engine]`. W4A4 doubles TC throughput again but needs rotations or careful scaling `[tried]` for MLP prefill on some models.

### G. Model-level compression

- **Expert pruning and merging (REAP-style)** `[idea, planned]` · *bytes*: remove or merge rarely used / redundant experts using router statistics on calibration data that matches real use (code, tool calls, chat, multilingual, long context). Cuts total and active bytes; must be gated on task quality, especially multilingual.
- **2:4 structured sparsity** `[idea]` · *bytes, alu*: half the weights zero in a fixed pattern, with sparse Tensor Core instructions. Requires a sparsity-aware fine-tune to keep quality; check which sparse MMA formats your exact architecture supports.
- **Low-rank factorization** `[idea]` · *bytes*: replace a large projection with `U·V` when its spectrum decays fast (often true for some attention / latent projections).
- **Share or tie identical tensors** `[idea]` · *bytes*: tied embedding / LM-head, MTP heads that reuse the main model's embedding or LM-head — load once, reference twice.

---

## 3. Kernel Building Blocks

General techniques that apply to every hot kernel. Later sections refer back here.

### A. Memory access

- **128-bit vector loads** `[engine]` · *bytes*: `uint4` / `LDG.128` per thread. A warp then moves 512 B per instruction. Make data 16-byte aligned at load time.
- **Coalescing** `[engine]` · *bytes*: consecutive lanes read consecutive 16-byte chunks. When a row is narrower than a warp's appetite, use sub-warps ([§3C](#c-thread-mapping-and-occupancy)) instead of strided loads.
- **Read-only path** `[engine]` · *bytes*: `__ldg` / `const __restrict__` for weights and activations that the kernel never writes.
- **Stage reused data in SMEM** `[engine]` · *bytes*: load a vector once per CTA when many rows reuse it (GEMV activations, attention KV tiles).
- **Bank-conflict-free SMEM** `[engine]` · *occ*: pad row strides (e.g. 136 elements instead of 128) or XOR-swizzle so `ldmatrix` and column reads don't serialize.
- **Asynchronous copies** `[idea]` · *bytes, occ*: `cp.async.cg.shared.global` (16 B, bypassing L1) with 2–3 stage double buffering overlaps the next tile's load with the current tile's math. TMA (`cp.async.bulk.tensor`) for regular 2D/3D tiles with less address math.
- **Cache-policy hints** · *bytes*: `ld.global.cs` / evict-first for data read exactly once; default caching for data reused across steps. *Measure:* L2 bypass on MoE experts was slower because hot experts are reused across verify steps `[tried]` ([§15](#15-negative-results-index) #18); it stayed on dense weights `[engine]`.
- **L2 persistence window** `[idea]` · *bytes*: `cudaAccessPolicyWindow` with `cudaAccessPropertyPersisting` to pin a hot buffer (current expert tile, KV block) in L2. Size it from `cudaDevAttrL2CacheSize`.
- **Prefetch** `[idea]` · *bytes*: `prefetch.global.L2` for the next layer's weights or next expert at the tail of the current kernel (pairs well with PDL, [§10](#10-launch-overhead-fusion-and-concurrency)).

### B. Dequantization

- **Dequant in registers, right before use** `[engine]` · *bytes*: never materialize a BF16 copy of 4-bit weights in DRAM during decode.
- **Hardware conversion intrinsics** `[engine]` · *alu*: `__nv_cvt_fp4x2_to_halfraw2`, packed `bf16x2` / `half2` math.
- **LUT / byte-permute decode** `[engine]` · *alu*: `prmt` with a 16-entry table converts 4 nibbles per instruction (used for MXFP4 → MXFP8).
- **Apply the block scale once per block** `[engine]` · *alu*: accumulate the 32-element (or 16-element) dot product unscaled, then multiply by the scale once.
- **Skip zero-scale blocks** `[engine]` · *alu*: a block whose scale decodes to 0 contributes nothing.
- **Dequant once, use many times** `[engine]` · *alu*: when several tokens share a weight row (grouped MoE, small-batch GEMV), unpack each weight once and FMA it against every token ([§4C](#c-small-batch-t--216-verify-and-multi-slot)).

### C. Thread mapping and occupancy

- **Zero-idle-lane sub-warps** `[engine]` · *occ*: match the lanes per output row to the number of K-blocks. `K = 768` (24 blocks of 32) → 8-lane sub-warps, 3 blocks per lane, 4 rows per warp, 3-step shuffle reduction. `K = 4096` (128 blocks) → full warp, 4 blocks per lane.
- **Warp-shuffle reductions** `[engine]` · *occ*: `__shfl_xor_sync` butterflies instead of SMEM reductions.
- **`__launch_bounds__(threads, minBlocks)`** `[engine]` · *occ*: cap registers so the intended number of CTAs fits per SM. Check the result with `ptxas -v`.
- **Enough CTAs to fill the GPU** `[engine]` · *occ*: grid ≥ a few waves of SMs. When `N` is small, split along `K` (**split-K** `[engine]`) or along the sequence (**split-KV** `[engine]`) and reduce afterwards.
- **Balance ILP vs. occupancy** · *occ*: more independent accumulators per thread hide latency without more warps, but cost registers. Tune per kernel; more warps is not always better (8-warp variants regressed, [§15](#15-negative-results-index) Step 11).
- **Persistent kernels / stream-K** `[idea]` · *occ, sched*: launch exactly one wave of CTAs that loop over a work queue. Removes tail effects for uneven work (grouped GEMM with skewed experts) and saves launches.
- **Warp specialization** `[idea]` · *occ*: dedicate producer warps to loads (`cp.async` / TMA) and consumer warps to math, synchronized with SMEM barriers. Standard in modern GEMM / attention kernels.
- **Avoid divergence in hot loops** · *occ*: branch at CTA or warp granularity (e.g. `cnt == 1` fast path per CTA), not per lane.

### D. Tensor Cores on `sm_120` / `sm_121`

- **Warp-level `mma.sync`** `[engine]` · *alu*: these GPUs use `mma.sync` (including block-scaled `kind::mxf8f6f4` / `kind::mxf4nvf4`), not `tcgen05` / `wgmma`. Block-scaled kinds need `-gencode arch=compute_121a,code=sm_121a` (or `120a`).
- **`ldmatrix`** `[engine]` · *alu, bytes*: load 8×8 tiles from SMEM straight into MMA fragment layout.
- **Pick the shape for the real `M`** · *alu*: `m16n8k16` wastes 75–87.5% of the tile at 1–2 tokens per expert ([§15](#15-negative-results-index) #20). Use Tensor Cores only above the measured crossover.
- **Prefer cuBLASLt for regular large GEMMs** `[engine]` · *alu*: it reached 140 TFLOPS on FP4 grouped prefill where a hand-written kernel reached 83 ([§15](#15-negative-results-index) #24). Write custom TC kernels for fused or irregular shapes only.
- **Autotune tile shapes per problem size** `[idea]` · *alu*: cache the best cuBLASLt algorithm / custom tile per `(M, N, K)` bucket at startup.

### E. Reductions and accumulation

- **FP32 accumulation** `[engine]` · *num*: always, even with 4-bit inputs.
- **Atomic accumulation** `[engine]` · *occ, num*: simplest way to merge partial sums from many CTAs. Cheap when targets are few and L2-resident; expensive when the target buffer is large or contended ([§15](#15-negative-results-index) #5, #27). Nondeterministic summation order.
- **Two-pass / zero-atomic reduction** `[engine]` · *bytes, num*: each CTA writes its partial result to its own slot, then a second kernel reduces in a fixed order. Deterministic and often faster under contention.
- **Log-sum-exp merge for split softmax** `[engine]` · *num*: split-KV partials carry `(max, sum, out)` and merge exactly.

---

## 4. MoE Kernels

### A. Routing

- **Fused router: logits → softmax / sigmoid (+bias) → top-k → renormalize, one kernel** `[engine]` · *sync*: keep expert IDs on the device. A host round-trip for routing costs more than the whole expert GEMV at `T = 1`. Warp-level top-k gave 6.7× decode and 11.6× prefill on the router itself.
- **Router logits in FP32** `[engine]` · *num*: a flipped top-k choice is a large output change.
- **GPU-side bucketing / route build** `[engine]` · *sync*: histogram → exclusive scan → stable scatter (`__match_any_sync` ranking) builds per-expert token lists on the GPU in tens of µs; only per-expert counts go back to the host (and only when a host-planned GEMM needs them).
- **Group-limited routing awareness** `[idea]` · *bytes*: if the model restricts top-k to a few expert groups, lay out experts so each group is contiguous in memory.

### B. Decode (`T = 1`)

- **Zero-idle-lane sub-warps + SMEM activation caching** `[engine]` · *occ, bytes*: see [§3C](#c-thread-mapping-and-occupancy). Load `x` (for `w1`) and `h` (for `w2`) into SMEM once per CTA.
- **Fuse the activation into `w1`** `[engine]` · *bytes*: compute gate and up in one kernel and apply the activation (SwiGLU `silu(g)·u`, clamped ReLU², …) in registers, so the wide intermediate never round-trips at full width.
- **Slot-parallel `w2`** `[engine]` · *occ*: a 2D grid over `(output tiles, T × top_k)` runs every active expert in parallel across SMs and accumulates `weight × out` into FP32 scratch. Use atomics only while the target is small and L2-resident ([§3E](#e-reductions-and-accumulation)); keep a deterministic per-slot path behind a flag for debugging.
- **Shared expert in parallel with routed experts** `[idea]` · *occ, sync*: the shared expert doesn't depend on routing, so launch it on a second stream (or fuse it into the routed `w1` grid as an extra "expert") to overlap the two.
- **Skip work for zero-weight slots** `[idea]` · *alu*: if renormalized weights can be ~0 (or experts are masked), drop those slots before launch on the device.

### C. Small batch (`T = 2..16`, verify and multi-slot)

This is the regime of MTP / DFlash2 verify and of a few concurrent decode slots. Weight bytes grow with the number of **distinct** experts, not with `T × top_k`.

- **Unique-expert grouping** `[engine, unmeasured]` · *bytes*: a tiny device kernel groups the `T × top_k` slots by expert. Each expert's FP4 rows are read from DRAM **once per group** and applied to every token in it. (`nemo_moe_group_unique_ljf_kernel`, `cuda/nemochonk.cu`.)
- **Decode once, FMA `c` times** `[engine, unmeasured]` · *alu*: unpack each 16-byte weight chunk once, then accumulate it against all `c` token rows (`acc[8]` per lane).
- **Cap the group size (8)** `[engine, unmeasured]` · *sched, occ*: split hot experts into several groups. Keeps register arrays fixed-size, lets `(expert << 4) | cnt` pack into one `int32`, and prevents one CTA from becoming a straggler.
- **Longest-Job-First CTA order** `[engine, unmeasured]` · *sched*: write groups from 8 tokens down to 1. CTAs are dispatched roughly in `blockIdx` order, so the expensive groups start first and singletons fill the tail (classic LPT scheduling).
- **Singleton fast path** `[engine, unmeasured]` · *occ*: groups with one token run the exact lean `T = 1` code, so the path is never slower than per-slot when nothing is shared. This is the fix for the earlier grouped attempt that lost at `T = 4` ([§15](#15-negative-results-index) Step 8).
- **Worst-case grid, device-side group count** `[engine, unmeasured]` · *sync*: size the grid for `T × top_k` groups; CTAs past the real count exit at once. No host sync; graph-capturable per `T`.
- **Cache broadcast instead of staging** `[engine, unmeasured]` · *bytes*: for `w2`, staging 8 × 8 KiB of activations is too much SMEM. All warps of a CTA read the same offsets in lockstep, so L1/L2 serve them as broadcasts.
- **Expected payoff — measure your routing overlap first.** With 512 experts and top-10, if routing were independent and uniform, the expected distinct experts are `E · (1 − (1 − k/E)^T)`:

  | `T` | Slots | Distinct (random routing) | Reads saved |
  | ---: | ---: | ---: | ---: |
  | 2 | 20 | 19.8 | ~1% |
  | 4 | 40 | 38.8 | ~3% |
  | 8 | 80 | 74.7 | ~7% |
  | 16 | 160 | 138.6 | ~13% |

  Real savings come from **correlated routing**: draft tokens are consecutive and share experts. On a 512-expert model, batched DFlash2 touched ~75 distinct experts per layer instead of ~138 ([`EXPERIMENTS.md`](EXPERIMENTS.md)).
- **Choose batch shape for overlap** `[engine]` · *bytes, sched*: for a fixed token budget, fewer slots with longer drafts share more experts than many slots with short drafts (`blk_sz = (8 / b).max(2)` kept all layers in the fast path and halved distinct experts at `B = 4`).

### D. Medium batch (`T = 17..1023`)

- **Per-expert dispatch by token count** `[engine]` · *alu*: after GPU bucketing, run experts with few tokens on the SIMT grouped kernel and experts with many tokens on a Tensor Core GEMM. The crossover is shape-specific; measure it.
- **Gather fused into the GEMM prologue, scatter fused into the epilogue** `[idea]` · *bytes*: read token rows by index instead of materializing a permuted activation copy; write `weight × out` straight to the token's accumulator.
- **Single-launch grouped GEMM** `[idea, deferred]` · *sync, sched*: one launch for all active experts (CUTLASS grouped / ptr-array GEMM) instead of one cuBLAS call per expert. Removes per-expert launch cost and host planning.
- **Pad tokens per expert to the MMA tile, not to the max** · *alu*: pad each expert to `16` / `64` rows, not to the largest expert.

### E. Prefill (`T = 1024..4096+`)

- **GPU expert bucketing** `[engine]` · *sync*: count → prefix sum → scatter `(token, slot)` so every active expert is one dense GEMM.
- **L2-resident expert tiles** `[engine]` · *bytes*: keep each expert's dequantized / widened tile (`3–6 MiB`) inside L2 (GB10: `24 MiB`; query `cudaDevAttrL2CacheSize`). Run `gather → GateUp → act + quant → Down` in L2-sized groups of experts instead of spilling the full intermediate to DRAM `[engine]` (+3.5% at 36K).
- **Larger prefill chunks** `[engine]` · *alu, sync*: doubling the chunk doubles average tokens per expert (`2048 × 10 / 512 ≈ 40 → 80`), halving per-token weight-load and launch overhead. The mean hides skew: hot experts get 2–3× the average and dominate tail latency. Limits: activation memory and time-to-first-token for other users.
- **Multi-stream grouped GEMM** `[engine]` · *occ*: spread per-expert cuBLASLt calls over several streams so small experts overlap (4 streams: +72% short prefill).
- **Exact MXFP4 → MXFP8 widening** `[engine]`: [§2B](#b-exact-mxfp4--mxfp8-for-tensor-core-prefill).
- **Zero-atomic down-projection reduce** `[engine]` · *bytes*: write `[T × top_k, H]` partials, then reduce slots in a coalesced pass. Atomics into a large prefill accumulator were 26% slower ([§15](#15-negative-results-index) #27).

### F. Expert storage and offloading

- **SSD-tiered expert cache** `[engine]` · *bytes (capacity)*: keep hot experts in device slots, load misses from NVMe with `pread`, evict with second-chance Clock, and pin the step's hits so they can't be evicted mid-step.
- **Expert prefetch / pre-gating** `[idea]` · *sync*: predict the next layer's experts from the current hidden state (or run the next router early) and start loading them while the current layer computes.
- **Routing-aware placement** `[idea]` · *bytes*: store experts that are often co-selected next to each other so one I/O fetches several.

---

## 5. Attention and KV Cache

### A. Prefill attention

- **Flash-style tiled attention with online softmax** `[engine]` · *bytes*: stream K/V tiles through SMEM, keep running `(max, sum)` per row, never materialize the `S × S` score matrix.
- **`exp2` with a pre-multiplied `log2(e)` scale** `[engine]` · *alu*: fold `scale · log2e` into Q once; `exp2f` is a single fast instruction.
- **Skip fully masked tiles** · *alu*: for causal and sliding-window masks, iterate only over tiles that intersect the mask.
- **Sliding-window attention with a ring-buffer KV** `[engine]` · *bytes*: windowed layers keep only the last `W` positions.
- **Varlen packing** `[idea]` · *alu*: pack several requests into one prefill launch with `cu_seqlens` offsets instead of padding.

### B. Decode attention

- **Shared-KV GQA / MQA in one CTA** `[engine]` · *bytes*: put all Q heads that share a KV head in one CTA and stage KV tiles once (`<= 16 KiB` SMEM) — up to **16×** fewer KV reads at 16:1.
- **Split-KV (flash-decoding)** `[engine]` · *occ*: at `T = 1` one CTA per head leaves SMs idle at long context. Split the KV range over many CTAs, write `(max, sum, out)` partials, merge with log-sum-exp.
- **Fuse RoPE with QK-norm and the KV-cache write** `[engine]` · *bytes, sync*: one kernel normalizes Q/K, rotates them and writes K (FP8) into the cache. Going further, fusing it into the QKV GEMM epilogue `[idea]` removes another read + write.
- **Tree attention masks** `[idea]` · *alu*: verify a *tree* of draft continuations in one pass with a tree-shaped causal mask (pairs with tree speculation, [§8](#8-speculative-decoding)).
- **Cascade / shared-prefix attention** `[idea]` · *bytes*: when many requests share a long system prompt, compute attention over the shared prefix once per batch and merge with each request's suffix using log-sum-exp.

### C. Sparse attention and indexers

- **Tensor-Core sparse indexers** `[engine]` · *alu*: compute lightning-indexer scores `Σ_h w[t,h] · relu(q[t,h] · k[j])` with a BF16 / FP8 GEMM followed by a coalesced weighted reduction — **15–50×** faster than scalar loops at 4K–64K+.
- **Radix / histogram top-K select** `[engine]` · *alu*: exact top-512 via a 4-pass 8-bit radix select (~20 µs), never a full sort.
- **Dynamic chunking for 1M context** `[engine]` · *bytes (capacity)*: keep the indexer score scratch fixed and shrink prefill chunks at very long context (>135K) so sparse attention stays on up to **1M tokens** with no extra VRAM.

### D. KV cache compression and eviction

- **FP8 KV** `[engine]` · *bytes*: half the bytes of BF16. Use per-head or per-token scales, not one global scale.
- **Hadamard-rotated 4-bit Lloyd-Max KV (`--kv-dtype q4`)** `[engine]` · *bytes*: a warp-register fast Walsh-Hadamard transform spreads outliers before 4-bit quantization, cutting KV another **50%** (~`5.5 GiB` per slot at 1M). Because `H` is orthogonal, rotating both `q` and `k` leaves `q·k` unchanged (no inverse for keys), and `Σ p_j (H v_j) = H Σ p_j v_j`, so values need one inverse transform on the output.
- **Asymmetric K/V quantization (KIVI-style)** `[idea]` · *num*: keys have per-channel outliers, values per-token; quantize keys per channel and values per token.
- **Latent KV (MLA-style) with absorbed projections** `[idea]` · *bytes*: for models with a latent KV, cache the latent and fold the up-projection into Q / output weights so decode never expands it.
- **KV eviction (StreamingLLM sinks, H2O, SnapKV-style)** `[idea]` · *bytes*: keep attention-sink tokens plus the most-attended or most recent tokens. Changes model outputs; gate hard on long-context quality (needles).

### E. KV memory management

- **Paged KV blocks** `[idea]` · *bytes (capacity)*: fixed-size blocks with a block table remove fragmentation from contiguous per-slot buffers and raise concurrency. Cost: ~2–5% indirect-lookup overhead in attention.
- **Tiered slot sizes** `[engine]` · *bytes (capacity)*: a few long-context slots plus many short ones (`4 × 270K + 4 × 32K`) when paging isn't available.
- **Prefix caching** `[engine]` · *alu*: reuse KV (and, for hybrid models, recurrent state) for repeated prefixes. A memory-aware cap with LRU eviction prevents OOM.
- **GPU-resident radix-tree / block-hashed prefix cache** `[idea]` · *bytes*: zero-copy prefix sharing across multi-turn agents, instead of host-RAM snapshots. For hybrid SSM models, checkpoint recurrent state at block boundaries.

---

## 6. Recurrent and Linear Attention

- **Register-resident SSM state** `[engine]` · *bytes*: keep each head's state matrix in registers across the token loop.
- **Tune the warp split for zero spills** `[engine]` · *occ*: split `d` across warps (4 warps × `rS[32]` instead of 2 × `rS[64]`) to halve register pressure (~95 → ~50), keep 0 spills, and fit more warps.
- **SMEM-resident state, one load per chunk** `[engine]` · *bytes*: load and store the state once per chunk instead of per step (`gdp_rec` `5.55 → 2.96 ms` at `T = 4`).
- **Chunked (WY / UT form) prefill** `[engine]` · *alu*: split the sequence into 32–64-token chunks, build the intra-chunk representation with Tensor Core GEMMs, and carry state only across chunk boundaries.
- **FP32 state accumulation** `[engine]` · *num*: decay products over thousands of steps drift in BF16.
- **Fuse projections that share an input** `[engine]` · *sync, bytes*: `[wq; wk; wv; wo_gate] → w_qkvz` at load time (−96 launches per step on one model).
- **Fuse conv1d with the state update** `[idea]` · *bytes*: the short causal conv and its rolling state can live in the same kernel as the recurrence input projection.
- **Per-step state snapshots for speculation** `[engine]` · *sync*: during verify, store the state after each token; on rejection restore the accepted step with **one kernel** using a device pointer table (no replay, bit-identical).

---

## 7. LM Head and Sampling

- **Two-stage Q2 / BF16 rescore** `[engine]`: [§2D](#d-two-stage-q2--bf16-rescore-lm-head).
- **Batched LM-head for verify** `[engine]` · *bytes*: run all `K + 1` verify rows through one `M = K + 1` LM-head launch so the head is read once per step.
- **Fused argmax** `[engine]` · *sync*: block-level argmax over the vocab with a final tiny reduction; never copy logits to the host.
- **GPU sampling** `[engine]` · *sync*: temperature, top-k, top-p and logit soft-capping on the device; only token IDs go back.
- **Gumbel-max sampling** `[idea]` · *alu*: `argmax(logits / T + Gumbel noise)` samples exactly from the softmax without a sort or a cumulative sum.
- **Radix select for top-k / top-p** `[idea]` · *alu*: reuse the indexer's radix select instead of sorting 262K logits.
- **Log-probs only on request** `[idea]` · *alu, bytes*: skip the full softmax normalization unless the API asked for log-probs.
- **Penalties fused into the screen** `[idea]` · *bytes*: apply repetition / presence penalties to the candidate shortlist only.

---

## 8. Speculative Decoding

### A. Drafters

- **Native MTP + prompt KV prefill** `[engine]` · *bytes*: populate the MTP layer's KV during prompt prefill with a cheap projection-only pass so the drafter sees the whole prompt from token 1.
- **External parallel drafter (DFlash2)** `[engine]`: predicts all `K` draft tokens in one forward pass from multi-layer target features.
- **CPU suffix automaton** `[engine]` · *sched*: zero-GPU-cost drafts from repeated spans (code edits, JSON, identifiers). Covers prompt-lookup / n-gram drafting.
- **Tree drafts (EAGLE / Medusa-style)** `[idea]` · *sched*: draft several branches and verify them together with a tree mask; raises accepted tokens per step at the cost of more verify rows.
- **Self-speculation / layer skipping** `[idea]`: draft with a subset of the target's own layers; no extra weights.
- **Lookahead (Jacobi) decoding** `[idea]`: iterate guesses in parallel and harvest converged n-grams; no drafter model.

#### How native MTP works (sequential draft rollout)

Built into the checkpoint (e.g. `NemoChonk-Nano-95B`): one lightweight MTP layer rolls out `K` draft tokens sequentially (`K = 2` default), then the target verifies all `K + 1` tokens in one pass.

```mermaid
flowchart LR
    T["Target (t0, h0)"] --> D["MTP Head x K (d1..dK)"]
    D --> V["Target Verify (T = K+1)"]
    V --> A["Accept 1..K+1 + Restore"]
    A --> T
```

#### How DFlash2 works (parallel block-diffusion draft)

External drafter (used on `Qwen4` and `Flash-Next`): ingests multi-layer target features and predicts all `K` draft tokens in **one parallel forward pass**, optionally paired with the CPU suffix automaton.

```mermaid
flowchart LR
    T["Target Features (h_ctx)"] --> D["DFlash2 1-Pass Block (d1..dK)"]
    S["CPU Suffix (optional)"] -.-> V
    D --> V["Target Verify (CUDA Graph)"]
    V --> A["Accept 1..K+1 + Rollback"]
    A --> T
```

### B. Verify and rollback

- **Zero-replay rollback** `[engine]` · *alu*: snapshot recurrent and conv state per verify step and restore the accepted one ([§6](#6-recurrent-and-linear-attention)); for attention, just move `seq_len` back.
- **CUDA-graphed batched verify and rollback** `[engine]` · *sync*: capture decode + verify + rollback per `(batch, draft length)` bucket, with a device-side `d_n_accept` early exit.
- **Batched drafter ingest** `[engine]` · *bytes*: ingest context for all slots in one drafter pass, not one pass per slot.

### C. Correctness

- **Greedy verify** `[engine]` is trivially exact.
- **Rejection sampling for temperature > 0** `[engine]` · *num*: accept with `min(1, p_target / p_draft)` and resample from the normalized residual on rejection; otherwise the output distribution silently changes.
- **Batch invariance** `[idea]` · *num*: verify-with-`T = K+1` and decode-with-`T = 1` should produce identical logits for the same prefix. Kernels that change reduction order with `T` (split-K, atomics) can break this and cause rare divergences between speculative and plain decoding.

### D. Concurrency-aware speculation (the MoE scaling law)

- On bandwidth-bound GPUs with many routed experts, verifying `N` tokens touches up to `N × top_k` experts. Dense / shared / attention bytes are amortized across verified tokens; expert bytes grow with the number of **distinct** experts — close to linear under random routing, sub-linear for correlated drafts ([§4C](#c-small-batch-t--216-verify-and-multi-slot)).
  - At **`B = 1`**, dense and linear-attention weights are a large share of bytes, so verifying 2–3 tokens gives a large net speedup.
  - As **`B` grows (4–8)**, `B × top_k` already touches many experts; DRAM is saturated by real tokens and every rejected draft token is wasted bandwidth.
- **Scale draft length down with batch size** `[engine]` · *sched*: e.g. `B = 1 → MTP-2`, `B = 2 → MTP-1`, `B ≥ 3 → MTP-0`, or per-slot variable-length trimming.
- **Drive draft length from measured acceptance** `[idea]` · *sched*: adapt per slot from its recent acceptance rate rather than a fixed table. (The engine trims per slot by batch size today, not by measured acceptance.)

---

## 9. Batching, Scheduling and Serving

- **Continuous batching** `[engine]` · *sched*: admit and retire requests every step instead of waiting for a batch to finish.
- **Chunked prefill** `[engine]` · *sched*: prefill long prompts in fixed-size chunks so one 100K prompt doesn't block other users for seconds.
- **Decode piggybacking (unified batching)** `[idea]` · *bytes*: put active decode tokens into the same forward pass as a prefill chunk; they reuse the chunk's weight reads nearly for free (~15–30% higher throughput under mixed load in published engines).
- **Admission control by KV budget** `[engine]` · *sched*: only admit a request when its worst-case KV fits; evict prefix-cache entries first.
- **Priority / SLO-aware scheduling** `[idea]` · *sched*: order prefill chunks by deadline or interactivity so short chats aren't stuck behind batch jobs.
- **Preemption (swap or recompute)** `[idea]` · *sched*: under memory pressure, pause a low-priority request and either swap its KV to host or recompute it later.
- **Prefix-aware request placement** `[idea]` · *alu*: route a request to the slot that already holds its prefix.
- **No host syncs in the decode loop** `[engine]` · *sync*: sampling, stop checks and accept bookkeeping on the GPU; copy only token IDs back asynchronously into pinned memory and overlap detokenization / streaming with the next step.
- **Structured output with an FSM and jump-forward** `[idea]` · *sync*: compile JSON schemas into a token-level FSM for microsecond logit masking, and emit deterministic spans (`{"name": "`, `", "arguments": {`) in one prefill step instead of 10–30 decode steps.

---

## 10. Launch Overhead, Fusion and Concurrency

At `T = 1`, a 40–60-layer model launches hundreds of small kernels per token; at a few µs each, launch gaps alone cost 10–30% of decode time.

- **Full CUDA Graphs** `[engine]` · *sync*: capture steady-state decode per batch / draft-length bucket, with stable pointers (device-side indirection tables) so graphs never need re-capture.
- **Piecewise CUDA Graphs** `[idea]` · *sync*: for mixed prefill + decode batches where variable-length attention breaks full capture, capture the GEMM / MoE / norm segments and leave attention eager.
- **Graph node updates instead of re-capture** `[idea]` · *sync*: `cudaGraphExecKernelNodeSetParams` to change a few arguments without rebuilding.
- **Programmatic Dependent Launch (PDL)** `[idea]` · *sync*: on `sm_90+` (including `sm_120` / `sm_121`), launch with `cudaLaunchAttributeProgrammaticStreamSerialization` and use `griddepcontrol.launch_dependents` / `griddepcontrol.wait` so the next kernel's prologue (index math, SMEM setup, weight prefetch) overlaps the previous kernel's tail. Works inside graphs.
- **1-step-ahead async CPU scheduling** `[idea]` · *sync*: prepare the next step's metadata, masks and suffix lookups while the GPU runs the current step.
- **Fuse elementwise ops** `[engine]` · *bytes, sync*: residual add + RMSNorm (+ FP8 quant); activation into `w1`; gating multiplies into output projections; stream mixing + injection. Each fusion saves one read + write of the hidden state and one launch.
- **Concatenate projections that share an input** `[engine]` · *sync*: see [§6](#6-recurrent-and-linear-attention).
- **Multi-stream overlap of independent branches** `[engine]` · *occ*: independent work (per-expert GEMMs, shared vs. routed experts, drafter vs. target bookkeeping) on separate streams with events.
- **Persistent megakernel** `[idea]` · *sync*: one long-running kernel executes a whole layer (or model) from a device-side task list. Removes all launch gaps; very hard to write and debug. Consider only after graphs + PDL.

---

## 11. Numerics and Determinism

- **Accumulate in FP32** `[engine]` everywhere: GEMV / GEMM, attention softmax, recurrent state, MoE combine.
- **Stable softmax** `[engine]`: subtract the running max; online softmax merges with log-sum-exp.
- **Keep router, norms and gates in high precision** `[engine]`: [§2C](#c-hybrid-precision).
- **Deterministic mode** `[idea]` · *num*: a flag that swaps atomics and split reductions for fixed-order versions, for debugging and regression diffs.
- **Non-finite guards in gates** `[engine]` · *num*: count NaN / Inf in logits during quality runs; one non-finite value fails the gate.
- **Clamp before squaring / exponentiating** `[engine]` · *num*: e.g. clamped ReLU² keeps intermediates in BF16 range.
- **Compensated summation (Kahan)** `[idea]` · *num*: only if a long FP32 reduction (very long recurrences, huge vocab sums) shows measurable drift.

---

## 12. Memory, Loading and Storage

- **Explicit device allocations for weights and KV** `[engine]` · *bytes*: avoid `cudaMallocManaged` page migration in hot paths.
- **Workspace reuse and aliasing** `[engine]` · *bytes (capacity)*: one preallocated workspace sized for the largest step; buffers whose lifetimes don't overlap share memory. No `cudaMalloc` in the request path.
- **Unified-memory budgeting on GB10** · *bytes*: CPU and GPU share LPDDR5X capacity *and* bandwidth. Count `mmap`'d tables, tokenizer, page cache and host snapshots in the budget; size caches from `/proc/meminfo` at runtime `[engine]`.
- **Disk-cached derived artifacts** `[engine]` · *sync (startup)*: cache repacked / requantized weights (Q2 LM-head, NF4 tables, kernel-native layouts) on disk, keyed by checkpoint fingerprint. Saves 30–60 s per cold start.
- **`mmap` + pinned staging + parallel H2D** `[engine]` · *sync (startup)*: stream safetensors shards through pinned buffers with several copies in flight (~7 s cold load with cached NF4 PLE).
- **Random-access tables: `MADV_RANDOM` + async prefetch** `[engine]`: [§2E](#e-4-bit-nf4-embedding--n-gram-tables-ple-engram).
- **NVMe expert tiering** `[engine]`: [§4F](#f-expert-storage-and-offloading).
- **Huge pages for large host tables** `[idea]` · *sync*: fewer TLB misses for random lookups into multi-GB tables.
- **Direct storage-to-GPU reads (GPUDirect Storage)** `[idea]`: if the platform supports it, skip the host bounce buffer for expert or weight streaming.

---

## 13. Blackwell (`sm_121` / `sm_120`) Hardware Guardrails

1. **Know which Blackwell you have.** Consumer / workstation Blackwell (`sm_120`) and GB10 (`sm_121`) do **not** have the datacenter `sm_100` features (`tcgen05` / UMMA, Tensor Memory, 2-CTA MMA); Hopper `wgmma` is `sm_90a`-only. Their Tensor Cores use warp-level `mma.sync`, including block-scaled FP4 / FP6 / FP8 variants (`kind::mxf8f6f4`, `kind::mxf4nvf4`), which require the architecture-specific target (`sm_120a` / `sm_121a`). Kernels tuned for B200 will not simply port.
2. **Respect the 64 KiB SMEM / L1 carveout cliff.** The SM has 128 KiB unified L1 / SMEM; the SMEM carveout is chosen from `{0, 8, 16, 32, 64, 100}` KiB. Once resident CTAs need more than 64 KiB, the driver switches to 100 KiB and L1 drops to **28 KiB**. Budget per CTA (static + dynamic SMEM **+ 1 KiB reserved**): `(smem + 1 KiB) × CTAs/SM ≤ 64 KiB` → `≤ ~20.3 KiB` for 3 CTAs/SM, `≤ 31 KiB` for 2. Set `cudaFuncAttributePreferredSharedMemoryCarveout` explicitly `[idea]` and confirm achieved occupancy in Nsight Compute. *Worked example:* the small-batch MoE `w1` kernel uses 12 KiB at 3 CTAs/SM → 39 KiB; `w2` uses 8 KiB at 2 CTAs/SM → 18 KiB. Both stay under the cliff.
3. **TMA for regular tiles, `cp.async.cg` / `uint4` for irregular gathers; avoid `L2::cache_hint` on CUDA 13 `ptxas`.** TMA (`cp.async.bulk.tensor`) shines for regular attention / prefill tiles; plain `cp.async.cg.shared.global` or 128-bit loads are simpler and faster for irregular MoE / decode gathers. We saw miscompiles / odd uniform-register allocation with the `L2::cache_hint` variant under CUDA 13 `ptxas`; re-test when upgrading the toolkit.
4. **Keep stack spills at zero.** Local-memory spills become DRAM traffic and eat decode bandwidth (LPDDR5X on GB10, GDDR7 on discrete `sm_120`).
5. **Unified memory on GB10.** See [§12](#12-memory-loading-and-storage).
6. **Discrete `sm_120` cards differ.** Larger L2, GDDR7 bandwidth, PCIe between host and device. Query `cudaDevAttrL2CacheSize` and bandwidth at startup instead of hard-coding GB10 numbers; host-resident tables cost PCIe transfers there.

---

## 14. Quality Gates

Every speed change must pass the same gates before it is kept:

- **Fidelity:** NLL on a short and a long (32K) reference text against the previous build; **0** non-finite values; needle-in-a-haystack retrieval at several context lengths.
- **Task quality:** tool calling, code and structured output on a fixed prompt set; for chat models, check for repetition loops.
- **Speculation health:** average accepted tokens per step (`mtp_avg`, `df_avg`). A kernel that adds tiny numeric noise can cut acceptance and lose more than it gains ([§15](#15-negative-results-index) #8, #29).
- **Bit-identity where promised:** greedy output should be identical with and without speculation, and before and after a pure performance refactor (unless the change intentionally alters reduction order).
- **Speed:** uninstrumented wall-clock throughput, several runs, fresh server per config ([§1D](#d-benchmark-hygiene)).

---

## 15. Negative Results Index

Things that were implemented, measured, and reverted. Numbers refer to entries in [`EXPERIMENTS.md`](EXPERIMENTS.md).

| Ref | Tried | Why it lost | Lesson |
| :--- | :--- | :--- | :--- |
| #5 | 16-row `uint4` grouped MoE down with `atomicAdd` | Flat: L2 atomic contention was the bottleneck, not load width | Remove the contention (zero-atomic reduce) before widening loads |
| #6 | Moving per-thread arrays to SMEM | Registers rose (72 → 80) and a `__syncthreads()` was added | Lower stack use can still cost occupancy |
| #8 | NVFP4 × NVFP4 `mma.sync` grouped MoE (4-bit activations) | Kernel faster, but acceptance fell (`df_avg 2.67 → 2.42`), net tok/s down | For small-M TC MoE, keep BF16 activations |
| #18 | L2-bypass loads on MoE experts | +6–8% slower | Hot experts are reused across verify steps; let them live in L2 |
| #20 | `m16n8k16` Tensor Core grouped MoE at 1–2 tokens/expert | 75–87.5% of each tile was padding; SIMT already at DRAM peak | Use Tensor Cores only above the measured tokens-per-expert crossover |
| #24 | Custom `mxf4nvf4` 128×128×64 grouped prefill GEMM | 83 TFLOPS vs cuBLASLt 140 | Beat cuBLASLt only with fusion or irregularity it can't handle |
| #25 | Smaller hyper-connection tile / MXFP8 HC | More launches or quantize overhead | Check launch count before shrinking tiles |
| #27 | In-loop `atomicAdd` scatter-reduce into a 167 MB prefill accumulator | −26% prefill | Atomics into a buffer far larger than L2 become DRAM read-modify-writes |
| #29 | On-the-fly 3-bit Lloyd-Max re-quantization of NVFP4 experts | Acceptance fell a third; LUT unpack overhead | Re-quantizing already-quantized weights compounds error |
| Step 8 | Grouped MXFP4 MoE at `T = 4` (512 experts, top-10) | 24.6 ms vs 21.2 ms: too little sharing for the atomics and register cost | Measure routing overlap first; always keep a singleton fast path |
| Step 11 | 8-warp SMEM `w1`/`w2`; dual NVFP4 / FP8 on BF16-trained layers | Fewer `w2` CTAs (slower); argmax flips → repetition | More warps ≠ faster; BF16-trained weights stay FP8 |

---

## 16. Technique Status Summary

Ideas worth evaluating next, roughly in order of expected value for this engine:

1. **Measure the small-batch grouped MoE path** ([§4C](#c-small-batch-t--216-verify-and-multi-slot)) against per-slot kernels at `T = 2..16` with real drafts, and record routing overlap.
2. **PDL inside the decode graphs** ([§10](#10-launch-overhead-fusion-and-concurrency)): overlap kernel prologues with predecessor tails at `T = 1`.
3. **Shared expert on a parallel stream** ([§4B](#b-decode-t--1)).
4. **Decode piggybacking into prefill chunks** ([§9](#9-batching-scheduling-and-serving)) for mixed multi-agent load.
5. **Paged KV + GPU-resident prefix cache** ([§5E](#e-kv-memory-management)) for concurrency and multi-turn agents.
6. **Single-launch grouped GEMM for medium batches** ([§4D](#d-medium-batch-t--171023)), currently deferred.
7. **FSM structured output + jump-forward** ([§9](#9-batching-scheduling-and-serving)) for tool-calling agents.
8. **Expert prefetch / pre-gating** ([§4F](#f-expert-storage-and-offloading)) when SSD tiering is active.
