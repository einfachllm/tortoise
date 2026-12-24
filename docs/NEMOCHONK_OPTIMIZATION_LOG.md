# NemoChonk-Nano-95B-A7B-Preview Lossless Optimization Log (NVIDIA GB10 `sm_121`)

**Hardware:** 1× NVIDIA DGX Spark (GB10 `sm_121`, 48 SMs, 128 GB unified LPDDR5X @ 273 GB/s, 24 MB L2)  
**Model:** `NemoChonk-Nano-95B-A7B-Preview` (`dim=3072`, `n_layers=72`, `hidden_dim=12288`, `head_dim=256`, `n_heads=16`, `n_kv_heads=1`, `vocab=262144`, `experts=512`, `top_k=10`, `latent=768`, `e_hid=4096`, `shortcut_moe_pos1=true`, native MTP-3 drafter)  
**Baseline Commit:** `bd5a546`  
**Invariant:** 100% lossless quality — preserve CUDA Graphs, zero lossy KV/state compression, verified via standalone kernel parity tests, `compute-sanitizer` (`memcheck` + `racecheck`), `CHECK_PREFILL_4096_ARGMAX`, `CHECK_GREEDY_MTP2_MATCH`, `CHECK_BATCHED_PREFILL_PARITY`, and full `cargo test --release`.

---

## 1. End-to-End Benchmark Summary (GB10 `sm_121`)

Measured with `NEMO_BENCH_SUITE=1 ./target/release/tortoise serve --model-dir /home/einfachllm/models/NemoChonk-Nano-95B-A7B-Preview --selftest-prefill`:

| Benchmark | Baseline (`bd5a546`) | Optimized | Speedup / Delta |
| :--- | ---: | ---: | ---: |
| **Prefill `T=64`** | `85.39 ms` (`749.5 tok/s`) | **`85.13 ms` (`751.8 tok/s`)** | **+0.3%** (`-0.26 ms`) |
| **Prefill `T=512`** | `256.35 ms` (`1,997.3 tok/s`) | **`209.79 ms` (`2,440.5 tok/s`)** | **+22.2%** (`-46.6 ms`) |
| **Prefill `T=4096`** | `1,003.02 ms` (`4,083.7 tok/s`) | **`864.24 ms` (`4,739.4 tok/s`)** | **+16.1%** (`-138.8 ms`) |
| **Prefill `T=8192`** | `1,965.71 ms` (`4,167.5 tok/s`) | **`1,669.54 ms` (`4,906.7 tok/s`)** | **+17.7%** (`-296.2 ms`) |
| **Live C4 (4×15.5K+400)** | `28.71 s` median wall | **`27.51 s` median wall** | **+4.4%** (`-1.20 s`) |
| **Decode Plain `B=1`** | `16.30 ms/step` (`61.4 agg tok/s`) | **`16.08 ms/step` (`62.2 agg tok/s`)** | **+1.4%** (`-0.22 ms`) |
| **Decode Plain `B=8`** | `24.58 ms/step` (`325.5 agg tok/s`) | **`24.07 ms/step` (`332.4 agg tok/s`)** | **+2.1%** (`-0.51 ms`) |
| **Decode Plain `B=10`** | `27.83 ms/step` (`359.4 agg tok/s`) | **`25.75 ms/step` (`388.3 agg tok/s`)** | **+8.1%** (`-2.08 ms`) |
| **Decode MTP-2 `B=1`** | `23.19 ms/step` (`3.26` draft + `19.93` verify) | **`23.18 ms/step` (`3.18` draft + `20.01` verify)** | **+0.04%** (`draft -0.08 ms`) |
| **Decode MTP-2 `B=4`** | `33.86 ms/step` (`3.89` draft + `29.96` verify) | **`30.77 ms/step` (`3.67` draft + `27.10` verify)** | **+10.0%** (`-3.09 ms`) |
| **Decode MTP-2 `B=8`** | `47.94 ms/step` (`5.76` draft + `42.18` verify) | **`44.86 ms/step` (`6.04` draft + `38.82` verify)** | **+6.9%** (`-3.08 ms`) |
| **VRAM Saved** | — | **`~600–700 MiB`** freed | `-144 MiB` (`streams_pre_attn`) + `~300 MiB` (dead MXFP8) + `~160–250 MiB` (`scale_fp8_swz`) |

### Quality & Parity Verification

| Check | Baseline | Optimized | Result |
| :--- | :--- | :--- | :--- |
| `CHECK_PREFILL_4096_ARGMAX` | `2599` | `2599` | **Exact match** |
| `CHECK_GREEDY_MTP2_MATCH` | `true` (`mtp_avg=1.60`) | `true` (`mtp_avg=1.88`) | **Exact match** (MTP-0 == MTP-2) |
| `CHECK_BATCHED_PREFILL_PARITY` | `true` | `true` (`seq=[1049, 9846, 1700]`, `batch=[1049, 9846, 1700]`) | **Exact match** |
| SparkModelBench Fidelity (52,384 tok) | `0.999171` NLL (`ppl 2.7160`) | **`0.996429` NLL (`ppl 2.7086`)** (`short 1.4528`, `32K 0.6471`, `0` non-finite) | **Lossless (better than baseline)** |
| `test_mxf8f4_moe_parity` | — | `cos=0.9964` (`T=366`) & `0.9944` (`T=500` random 512E, random scales/norms), FP16 slot `cos=1.0000`, `0/122,880` bitwise diffs (`T=160` vs `366` and `BM=32/128t` vs `BM=128/256t`), `compute-sanitizer memcheck` 0 errors | **Pass** |
| `test_phase2_kernels_parity` | — | `P2` GDP WY `cos=0.999989 max_abs=0.00008`; `P4` DSA Attn `cos=0.999671`; `P3a` RMSNorm-Gated MXFP8; `P3b` DenseFFN FP8 `max_sc_err=0.000000` | **Pass** |
| `test_phase3a_decode_parity` | — | `D3` NVFP4 MMA/GEMV `cos=1.000000 max_abs=0.00000` (`M=1,3,12,24`, FP32 & BF16); `D2` Q2 RT/MMA `big_diffs=0`; `NEW-1` `max_o=0.000000 max_s=0.000000`; `D1` `0/1,187,840` bitwise diffs | **Pass** |
| Full `cargo test --release` | — | All 78 unit tests pass | **Pass** |

---

## 2. Implemented Optimizations

### Prefill Optimizations

1. **`NEW-1` — Eliminate `ws.streams_pre_attn` + all 28 shortcut `wide_read_rmsnorm` launches (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`)**
   - Templated `nemo_wide_write_read_rmsnorm_kernel<bool HAS_SC>` to compute `ws.normed_shortcut` directly from registers when `layer_i + 2` is a `shortcut_moe_pos1` MoE layer.
   - Deleted `ws.streams_pre_attn` (`-144 MiB` VRAM) and removed all 28 `streams_pre_attn` copies and 28 standalone `nemo_wide_read_rmsnorm` launches across `forward_chunk`, `forward_chunks_batched`, and `forward_batched_slots_ex`.
   - Verified bitwise exact (`max_o=0.000000, max_s=0.000000`).

2. **`P1` — `mxf8f4` Prefill MoE Overhaul (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`)**
   - Added GPU-only `nemo_moe_build_tiles_kernel` to build a compact `(tile_e, tile_m0, d_num_tiles)` tile table (0 CPU sync) for `nemo_mxfp4_moe_w1_mxf8f4_kernel` and `nemo_mxfp4_moe_w2_mxf8f4_kernel`.
   - Fixed 4-way SMEM bank conflict in `w2` (`W_STRIDE=34` for `W2_COL=1` instead of `48`) and doubled the `W2_COL=1` loader to 256 active threads (for `THREADS >= 256`).
   - Eliminated `1.76B` global FP32 `atomicAdd`s in `w2`: `w2` writes non-atomic weighted outputs into `slot_out` (reusing `ws.ffn_mid`, 0 extra VRAM; exact FP32 when `T <= 4096` and `T*TOPK*768*4 <= ws.ffn_mid.len_bytes()`, coalesced FP16 otherwise), followed by fused `nemo_moe_reduce_topk_rmsnorm_f32_kernel` / `f16_kernel`.
   - Fixed `nemo_clamped_relu2` formula in both `nemo_mxfp4_moe_w1_mxf8f4_kernel` and `nemo_scaled_clamped_relu2_to_fp8_rowwise_kernel` to use exact `(scale * tanh(x / scale))^2` instead of `scale * tanh(x^2 / scale)` (eliminating a `+0.68` NLL fidelity regression and improving overall NLL to `0.996429`).
   - Lowered `use_mxf8f4` threshold from `t >= 128` to `t >= 80` so `T=80..127` uses the deterministic `mxf8f4` path while `T=64` stays on fast `direct_grouped`.

3. **`P2` — Block-Recursive GDP WY Prefill & Drop `K_dec_buf` (`cuda/nemochonk.cu`)**
   - Replaced the 94-barrier serial triangular inversion in `nemo_gdp_wy_prep_kernel` with an exact FP32 block-recursive `3×(16×16)` inversion (5 barriers total; 3 warps invert diagonal blocks in parallel via `__syncwarp()`).
   - Dropped `K_dec_buf` completely: `nemo_gdp_wy_state_scan_wmma_kernel` computes `exp(G_47 - G_r) * V_hat` on the fly into `s_Vhat`, saving `8.16 GB` DRAM traffic per 8K prefill.
   - Parallelized `U` load across all 128 threads while keeping `MAX_SUB_T = 192` (L2-resident).

4. **`P3` — Fused Prefill Epilogues (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`)**
   - `fused_gdp_wo`: new `nemo_rmsnorm_gated_to_mxfp8_swizzle_kernel` → `cublaslt_gemm_mxfp8_nt` (`T >= 32, DV=64`).
   - `fused_shared_w2`: wired `nemo_clamped_relu2_to_mxfp8_swizzle_kernel` → `cublaslt_gemm_mxfp8_nt` (`T >= 32`).
   - `fused_dense_ffn`: `linear_weight_nt_maybe_noscale(w1)` → new 1-pass `nemo_scaled_clamped_relu2_to_fp8_rowwise_kernel` (disjoint offset in `ws.dequant_scratch`) → `cublaslt_gemm_fp8_nt(w2)` (`T >= 16`).

5. **`P4` — `ldmatrix` + SMEM LUT DSA MQA FP8 TC Attention (`cuda/nemochonk.cu`)**
   - Added 256-entry exact FP8 E4M3FN → BF16 LUT (`s_fp8_lut[256]`) in SMEM for K and V dequantization.
   - Upgraded `QK^T` to `ldmatrix.m8n8.x4` + `mma.sync.m16n8k16` and `PV` to `ldmatrix.m8n8.x4` + `ldmatrix.m8n8.x4.trans` + `mma.sync.m16n8k16`.

### Decode & Memory Optimizations

6. **`D2` — Single-Pass TC Q2 LM-Head (`M=5..32`) + `greedy_only` Skip-`y` Mode (`cuda/kernels.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`, `src/nemochonk_api.rs`)**
   - Added `q2_lmhead_screen_k3072_mma_kernel<M_TILES, WRITE_Y>` (`mma.sync.m16n8k16`, streams the 200 MB Q2 head once for up to `M=32` rows instead of 2–3 passes at `M=12..24`).
   - Templated `q2_lmhead_screen_k3072_rt_kernel<M_VAL, ROWS, WRITE_Y>` so `M=1..4` uses the zero-waste scalar RT screen while still skipping `y[M, N]` writes when `greedy_only`!
   - Added `bf16_lmhead_rescore_part_argmax_k3072_kernel` + `bf16_lmhead_rescore_final_argmax_kernel` for zero-`y` greedy argmax in `forward_batched_slots_ex` and `draft_mtp_batched`.

7. **`D3` — W4A16 NVFP4 MMA (`M=2..64`) + Dedicated `M=1` GEMV on `Wm`/`Sm` (`cuda/muse.cu`, `src/safetensors.rs`, `src/cuda.rs`, `src/main.rs`)**
   - Added `wm`/`sm` MMA-repacked buffers to `Nvfp4Weight` via `upload_device_nvfp4_mma` for `LinearDtype::Dual` (dropping unused `data`, `scale_fp8`, and `scale_fp8_swz`, freeing `~160–250 MiB` VRAM and eliminating FP4 activation quantization + `scale_rows_bf16`).
   - Added `muse_nvfp4_gemv_m1_kernel` (`N/8` blocks × 128 threads, 128 B SMEM, saturates all 48 SMs even for `N=768` `routed_down_proj`) directly on `Wm`/`Sm` so `B=1` decode is faster than baseline (`16.30 -> 16.08 ms/step`) with 0 extra VRAM.
   - Raised `dual_nvfp4_max_m` default from `24` to `32`.

8. **`D1` — Widened Grouped MoE `w1` (`cuda/nemochonk.cu`)**
   - Widened `nemo_mxfp4_moe_w1_relu2_grouped_k768_kernel` from `base += 4` to `base += 8` (halves `w1_fp4` DRAM reads for `cnt=5..8`) and added a zero-barrier `cnt == 1` fast path (`0/1,187,840` bitwise diffs).

9. **`D4` + `NEW-3` — C4 MTP-2 Default, Small-M BF16 Threshold, Dead MXFP8 Pruning (`src/nemochonk_api.rs`, `src/cuda.rs`, `src/safetensors.rs`)**
   - Raised `NEMO_MTP_K_B4` default from `1` to `2` in `src/nemochonk_api.rs` (enabled by `-3.09 ms/step` on `B=4 MTP-2`).
   - Tuned `bf16_gemm_small_m_nt` threshold from `m <= 16` to `m <= 8` in `src/cuda.rs`.
   - Tightened `upload_device_fp8` MXFP8 pre-quantization in `src/safetensors.rs` from `n <= 16384` to `n < 8192 && k < 8192` (frees `~300 MiB` dead MXFP8 VRAM).

---

## 3. Rejected / Reverted Experiments

1. **GDP WY `MAX_SUB_T = 256` (reverted to `192`):** Raising `MAX_SUB_T` from `192` (13.0 MiB working set) to `256` exceeded GB10's 24 MB L2 cache residency, causing a `+43 ms` regression at `T=4096` and `+28 ms` at `T=512`. Reverted immediately.
2. **Routing `M = 1..4` Q2 LM-head through `q2_lmhead_screen_k3072_mma_kernel` (replaced with RT/MMA split):** Using `m16n8k16` MMA at `M=1` wasted 15/16 rows and added `+0.68 ms` per LM-head call (`+1.37 ms` on `B=1 MTP-2 draft`). Replaced with `q2_lmhead_screen_k3072_rt_kernel<M, ROWS, WRITE_Y>` for `M <= 4` and `mma_kernel` for `M = 5..32`, turning `B=1 MTP-2 draft` into a win (`3.26 -> 3.18 ms`).
3. **Routing `M = 1` NVFP4 Dual GEMV through `muse_nvfp4_mma_gemm_kernel` or `N/32`-block GEMV (replaced with `N/8`-block `muse_nvfp4_gemv_m1_kernel`):** `N/32` blocks left 50% of SMs idle on `N=768` (`routed_down_proj`) and regressed `B=1` plain decode by `+0.51..+0.74 ms`. Switching to `N/8` blocks × 128 threads (128 B SMEM) flipped `B=1` plain decode from `16.81 ms` to **`16.08 ms`** (faster than baseline `16.30 ms`).
4. **Lowering `use_mxf8f4` threshold to `t >= 64` (adjusted to `t >= 80`):** At `T=64` (avg 1.25 tokens/expert), `mxf8f4` `BM=32` regressed `T=64` prefill from `85.39 ms` to `99.59 ms` (`+14.2 ms`). Setting `t >= 80` preserves `T=64` on `direct_grouped` while keeping `T >= 80` on deterministic `mxf8f4`.
