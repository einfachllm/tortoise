# Tortoise Optimization Playbook (Blackwell `sm_121` / `sm_120`)

A reference catalog of the **weight quantization, CUDA kernel, KV cache, speculative decoding, and scheduling techniques** tested and applied in Tortoise across `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `NemoChonk-Nano-95B` on NVIDIA Blackwell (DGX Spark GB10 `sm_121`, `273 GB/s` LPDDR5X, `24 MiB` L2, `48` SMs).

For chronological benchmark runs and raw numbers, see [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) and [`benchmarks/PERFORMANCE_LOG.md`](../benchmarks/PERFORMANCE_LOG.md).

---

## 1. Weight Representation & Quantization

| Technique | Where Applied | Result | Notes & Guardrails |
| :--- | :--- | :--- | :--- |
| **Native NVFP4 (`E2M1` + FP8 block-16)** | `Qwen4`, `Flash-Next` MoE & Dense (`M <= 32`) | **2–3×** faster decode vs FP8/BF16 | Use native Blackwell Tensor Cores (`cublaslt_gemm_nvfp4_nt`) and dual-resident `NVFP4/FP8` weights. |
| **Native MXFP4 (`E2M1` + `UE8M0` block-32)** | `NemoChonk` 512-expert Latent MoE | `uint4` 128-bit loads + hardware `__nv_cvt_fp4x2_to_halfraw2` | Zero spills; decode hits ~`188 GB/s` sustained LPDDR5X. |
| **Exact MXFP4 → MXFP8 (`E2M1 → E4M3` LUT + `128×4` swizzle)** | `NemoChonk` prefill MoE (`cnt >= 32`) | **`172+ TFLOPS`** Blackwell MXFP8 TC, **`3.0 MiB`** L2-resident (½ of BF16), **zero quantization loss** | Every `E2M1` value `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` is **exact** in `E4M3` (`0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c`). Zero FP math in conversion! |
| **Lossless `Q2/BF16` Rescore LM-Head** | `K=2048` (`Qwen4`), `K=2560` (`Flash-Next`), `K=3072` (`NemoChonk`) | LM-head **`6.75 → 1.16 ms`** (`5.8×` faster), **bit-exact argmax** | Screen 248K–262K vocab in 2-bit (`~0.1 GB`), rescore top-1024 + special/control tokens (`0..40`) in exact BF16. For `M > 16`, switch to cuBLAS BF16 GEMM. |
| **4-bit NF4 PLE Engram Table (`--ple-dtype nf4`)** | `Qwen4` (default), `Flash-Next` (opt-in) | **`-9.24 GiB`** RAM on Qwen4 (`-23.25 GiB` on Flash-Next), **lossless NLL** (`Δ -0.00019`) | Quantize once to `<model_dir>/ple_ngram_nf4.bin` (`66 B/row` = BF16 scale + 64B NF4) and zero-copy `mmap`. Keep `fp8` default on Flash-Next for peak quality. |
| **FP8 for BF16-Trained Weights** | `NemoChonk` GDP, DSA, Dense FFN, Shared Experts | **`+37.3%`** decode & **`4.9×`** prefill vs BF16, **100% bit-exact** | **PRUNED:** Dual 4-bit NVFP4 on BF16-trained GDP/Dense/Shared caused greedy repetition loops — keep BF16-trained linear layers in `FP8`. |

---

## 2. MoE Kernel Optimizations (Decode & Prefill)

### Kept
1. **Zero-Idle-Lane Sub-Warp SMEM-X `w1` (`cuda/nemochonk.cu`):**
   - For `K = 768` (`24` MXFP4 blocks of 32), a 32-lane warp leaves 8 lanes (25%) idle.
   - Using **8-lane sub-warps** (`4` rows/warp, `16` rows/CTA, `3` blocks/lane) + loading `x_row` (`1.5 KB`) into SMEM once per CTA gives **100% lane utilization**, `4×` fewer CTAs, and 3-step shuffle reductions.
2. **Slot-Parallel SMEM-H `w2` (`cuda/nemochonk.cu`):**
   - Instead of looping sequentially over `slot = 0..9` per warp (`576` CTAs), launch `Grid = (N/8, T*TOPK)` (`2,880` CTAs), load each expert's `h_row` (`8 KB`) into SMEM once per CTA, and `atomicAdd` into FP32 scratch (`10` atomics/elem = zero contention) → **`-1.0 ms/step`** on `T=3`.
3. **L2-Resident Expert-Bucketed Tensor Core Prefill MoE (`max_t = 4096`):**
   - Single-block 512-thread GPU expert bucketing (`nemo_moe_bucket_experts_kernel`, `18` regs) + per-expert gather → exact MXFP4→MXFP8 (`3.0 MiB` L2-resident) → `cublaslt_gemm_mxfp8_nt` (`172+ TFLOPS`) → scatter-add.
   - Increasing chunk size `2048 → 4096` doubles tokens/expert (`~40 → ~80`), halving per-token weight-load & dequant overhead (`210.8 → 1,973.4 tok/s` 32K cold prefill = **`9.36×`**).
4. **L2-Resident MoE Prefill Expert-Batching (`TORTOISE_MOE_L2_ROWS=6144`, `Qwen4`/`Flash-Next`):**
   - Processes `gather → GateUp → SiLU+Quant → Down` in ~15 MB L2-resident groups instead of spilling `419 MB` intermediate buffers to DRAM (`+3.5%` wall prefill).

### Pruned (and Why)
- **On-the-fly grouped MXFP4 decode (`E=512, top_k=10, T=4`):** 4 tokens share too few experts out of 512 to amortize `atomicAdd` + register pressure (`21.2 → 24.6 ms` regression).
- **Scalar `M_tile=8` batched MXFP4 prefill MoE:** Hit a `4,994 ms` scalar FMA compute wall at `T=1024`; replaced with Tensor Core cuBLAS/MXFP8 (`~580 ms` at `T=4096`).
- **8-warp SMEM `w1`/`w2` decode:** Halved `w2` grid blocks and slightly regressed `MTP-3` (`45.9 → 44.0 tok/s`).
- **`ldcs_u4` (L2-bypass) on MoE decode:** Hurt L2 reuse on shared activations; standard cached loads won.

---

## 3. Recurrent / Linear Attention (GDN & Rank-3 Householder GDP)

1. **Register-Resident State (`rS[64]` → 4-Warp `rS[32]`):**
   - Holding SSM state in registers instead of SMEM/GMEM eliminated SMEM traffic (`3.0×` faster prefill `458 → 152.5 ms`, `2.1×` faster decode `2.97 → 1.38 ms`).
   - Splitting `d = 0..127` across **4 warps (`rS[32]`/thread, `Block=128`)** halved register pressure (`95 → ~50` regs, `0` spills) and cut 4K prefill `gdp_rec` another `-54 ms` (`646 → 592 ms`).
   - **Pitfall:** Always place `__syncthreads()` at the end of every Householder loop and after `if (wid == 0)` writes so warps don't race on `s_vec`/`s_red`.
2. **Fused `w_qkvz` Projection (`[wq; wk; wv; wo_gate]`):**
   - Concatenating 4 FP8 projections at load time into `[18432, 3072]` saved `96` launches/step and boosted DRAM coalescing (`11.2 → 10.47 ms`).
3. **Zero-Rollback History Snapshots + 1-Launch GPU Restore:**
   - Saving per-step SSM/Conv snapshots during MTP verify eliminates replay on rejection.
   - Replacing `128` `cudaMemcpyAsync` calls (`32` layers × `4` buffers = `0.68 ms`) with **1 GPU kernel** reading a persistent `2 KB` pointer table cut restore `3.0×` (`0.68 → 0.23 ms`).

---

## 4. Sparse Attention, Indexers & KV Cache

1. **Tensor-Core DSA Lightning Indexer (`launch_nemo_dsa_indexer_reduce_f32`):**
   - Replacing scalar `Q·K` indexer loops with cuBLAS BF16 Tensor Core GEMM (`[sub_t*4, 128] × [seq_end, 128]^T`) + fused ReLU-weighted head reduction sped up the indexer **`15–50×`** at `4K–64K` with exact FP32 parity.
2. **16-Warp Shared-KV MQA Attention (`nemo_dsa_mqa_attn_bf16_shared_kernel`):**
   - For MQA (`16` Q heads / `1` KV head), putting all 16 Q heads in one `512`-thread CTA and cooperatively staging 16 KV pairs in `16 KiB` SMEM (`<= 20.8 KiB` Blackwell cliff) cuts KV DRAM/L2 traffic **`16×`** (`dsa` `475 → 317 ms` at 4K, `684 → 511 ms` at 32K).
3. **Dynamic-Chunk 1M Sparse Indexer (`idx_scores_elems`):**
   - Keeping a fixed `1.11 GB` score buffer (`2048 * 135168` floats) and dynamically shrinking prefill chunk size past ~135K keeps sparse top-2048 indexing active all the way to **`1,048,576` (1M) tokens** with zero extra VRAM.
4. **Hadamard-Rotated 4-bit Lloyd-Max QSA KV (`--kv-dtype q4`, opt-in on Qwen4/Flash-Next):**
   - 256-point warp-register FWHT + 16-level Lloyd-Max codebook cuts KV VRAM **`-50%`** (`~5.5 GiB`/slot at 1M context, `24/24` Needles), with one inverse FWHT at merge. Keep `--kv-dtype fp8` default for peak DFlash2 acceptance and RigMark quality.

---

## 5. Speculative Decoding & Continuous Batching Scaling Laws

1. **512-Expert MoE Bandwidth Law on GB10 (`273 GB/s`):**
   - At `B=1`, dense/GDP weights (`~3.7 GB`) dominate over 10 experts (`~0.94 GB`), so **MTP-2 (`T=3`)** is the sweet spot (`+3.4%` to `+13.1%` faster than `MTP-3` on prose/code/JSON because each extra draft token streams `+0.94 GB` of 10 fresh experts; `MTP-4` regresses).
   - At `B >= 3`, `10 × B` experts saturate DRAM — verifying rejected drafts wastes huge bandwidth. **MoE-aware dynamic MTP** (`B=1 → MTP-2`, `B=2 → MTP-1`, `B>=3 → MTP-0`) boosted `C4` from `68.5 → 76–80 tok/s` and `C8` to `96–102 tok/s`.
2. **MTP Prompt KV Prefill (`prefill_mtp_kv_from_streams`):**
   - Populating the MTP layer's KV cache during prompt prefill (only 3 tiny projections, `<0.2 ms`/chunk) lets the drafter attend to the full prompt instead of starting blind — lifting `B=1` decode from `40.7 → 45.9–56.6 tok/s`.
3. **CUDA-Graphed Batched Speculation & Rollback (`Qwen4`/`Flash-Next`):**
   - Moving batched DFlash2 verify + rollback into persistent CUDA Graphs with GPU-side `d_n_accept` early-exit and per-slot variable-length adaptive trimming (`d_row`/`d_len`/`d_active_t`) lifted `Flash-Next` `C8` by **`+15.5%`** (`128.3 → 148.2 tok/s`).
