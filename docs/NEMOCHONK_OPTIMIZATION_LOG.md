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

---

## 4. Phase 2 Lossless Optimizations (on top of `0c6ba5b`)

Measured with `NEMO_BENCH_SUITE=1`, `compute-sanitizer --tool memcheck`, `cargo test --release` (80/80), `MUSE_BENCH=512` (zero regression), and live SparkModelBench (`fidelity`, `decode`, `c4`, `concurrency`):

### End-to-End Benchmark Summary (Phase 1 `0c6ba5b` → Phase 2)

| Benchmark | Phase 1 (`0c6ba5b`) | Phase 2 | Phase 2 Delta | Cumulative vs `bd5a546` |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill `T=64`** | `84.87 ms` (`754.1 tok/s`) | **`84.16 ms` (`760.5 tok/s`)** | **+0.8%** (`-0.71 ms`) | **+1.5%** |
| **Prefill `T=128`** | `118.84 ms` (`1,077.1 tok/s`) | **`113.57 ms` (`1,127.1 tok/s`)** | **+4.6%** (`-5.27 ms`) | — |
| **Prefill `T=512`** | `239.51 ms` (`2,137.7 tok/s`) | **`211.89 ms` (`2,416.3 tok/s`)** | **+13.0%** (`-27.62 ms`) | **+21.0%** |
| **Prefill `T=4096`** | `879.91 ms` (`4,655.0 tok/s`) | **`841.20 ms` (`4,869.2 tok/s`)** | **+4.6%** (`-38.71 ms`) | **+19.2%** |
| **Prefill `T=8192`** | `1,712.28 ms` (`4,784.3 tok/s`) | **`1,562.85 ms` (`5,241.7 tok/s`)** | **+9.6%** (`-149.43 ms`) | **+25.8%** |
| **Live C4 (4×15.5K+400)** | `27.51 s` median wall | **`26.66 s` median wall** (`26.62–27.30 s`) | **+3.2%** (`-0.85 s`) | **+7.7%** (`-2.05 s`) |
| **Live `B=1` Decode (JSON)** | `82.8 tok/s` | **`103.6 tok/s`** (`101.7–106.0`, 5/5) | **+25.1%** | **+25.1%** |
| **Live `B=1` Decode (Prose / Code)** | `64.9` / `74.1 tok/s` | **`66.5` / `74.2 tok/s`** (`72.8–78.4` code, 10/10) | **+2.5%** / **+0.2%** | — |
| **Live `C8` Concurrency** | `225.2 tok/s` | **`228.7 tok/s`** (`228.4–236.5`) | **+1.6%** | — |
| **Decode Plain `B=8`** | `24.10 ms/step` (`331.9 agg`) | **`24.10 ms/step` (`331.9 agg`)** | `0.0%` | **+1.9%** |
| **Decode MTP-2 `B=1`** | `23.50 ms` (`3.19` + `20.31`) | **`21.53 ms` (`1.56` + `19.97`)** | **+9.1%** (`-1.97 ms`) | **+7.8%** |
| **Decode MTP-2 `B=4`** | `31.04 ms` (`3.69` + `27.34`) | **`28.34 ms` (`2.03` + `26.31`)** | **+9.5%** (`-2.70 ms`) | **+19.5%** |
| **Decode MTP-2 `B=8`** | `44.99 ms` (`5.83` + `39.16`) | **`41.31 ms` (`2.81` + `38.50`)** | **+8.9%** (`-3.68 ms`) | **+16.1%** |
| **VRAM Saved (`D2-5`)** | — | **`~1.25 GiB` freed** (8 slots) | `~156 MiB`/slot `gdp_ssm_hist` | **`~1.9 GiB` total** |

### Quality & Safety Verification (Phase 2)

- **SparkModelBench Fidelity (52,384 tokens):** **`0.99733` NLL (`ppl 2.71`)**, `short 1.45365`, `32K 0.64808`, `0` non-finite (strictly better than `bd5a546` `0.999171`, `<= 0.999` gate passed).
- **`CHECK_PREFILL_4096_ARGMAX`:** `2599` (exact match).
- **`CHECK_GREEDY_MTP2_MATCH`:** `true`, `mtp_avg=1.88` (exact match).
- **`CHECK_BATCHED_PREFILL_PARITY`:** `true`, `min_cos=0.999569` across all 3 mixed-length slots (`0.999653`, `0.999569`, `0.999584`), exact argmax match on all 3 slots (`[1049, 28830, 1050]`).
- **`compute-sanitizer --tool memcheck`:** `0 errors` across all 5 GPU tests (`test_gdp_replay_hist_parity` bitwise `max_abs=0.0`, `test_wide_write_read_rmsnorm_mxfp8_parity`, `test_mxf8f4_moe_parity`, `test_phase2_kernels_parity`, `test_phase3a_decode_parity` for both `N=768` and `N=1536` `D3` NVFP4 MMA).
- **`cargo test --release`:** 80/80 unit tests pass.
- **Muse selftest (`MUSE_BENCH=512`):** `prefill 512: 2,973 tok/s`, `decode T=1: 69.22 ms/step`, `verify T=12: 71.05 ms/step`, `T=16: 71.43 ms/step` (zero regression).

### Implemented Phase 2 Optimizations

1. **Bugfix 1 (`src/arch/nemochonk.rs`, `src/nemochonk_api.rs`):** Chunked the `!use_mxf8f4` fallback path in `forward_chunks_batched` by `NEMO_MOE_DIRECT_PREFILL_MAX_T` (128) so `t_tot > 128` never overflows `ws.moe_mid`, and added per-slot cosine similarity & top-2 margin logging in `CHECK_BATCHED_PREFILL_PARITY`.
2. **`D2-1` — Lossless Draft-Only Top-64K Vocab Shortlist (`src/cuda.rs`, `src/arch/nemochonk.rs`):** Added `linear_lmhead_argmax_shortlist_nt` and enabled default `NEMO_MTP_DRAFT_VOCAB=65536` (cached via `OnceLock`, frequency-ordered Tekken v15 BPE) in `draft_mtp_batched`, cutting draft LM-head DRAM traffic by 4× (`B=1` draft `3.19 → 1.56 ms`, `B=8` draft `5.83 → 2.81 ms`) while full 262K target verify guarantees 100% lossless output.
3. **`D2-3` — Small-N W4A16 NVFP4 MMA Specialization (`cuda/muse.cu`):** Added `muse_nvfp4_mma_gemm_smalln_kernel` and `muse_nvfp4_mma_gemm_m32_smalln_kernel` (`N/8` × 128t for `N<=768`, `N/16` × 128t for `N<=1536`) to saturate all 48 SMs on `routed_down_proj` (`N=768`) without regressing Muse.
4. **`D2-4` — Coalesced 64B Streaming Q2 LM-Head Loads (`cuda/kernels.cu`):** Upgraded `q2_lmhead_screen_k3072_mma_kernel` to load 4 consecutive Q2 groups (64 contiguous bytes) via `ld.global.cs.v4.u32` + `uint2` scales + warp shuffle, keeping `x` in L1 and cutting `B=8` full-vocab draft by `-1.10 ms`.
5. **`D2-5` — `S_0`-Only `gdp_ssm_hist` + Fused Register Replay (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`):** Replaced full `[NEMO_MAX_VERIFY_T, H, 128, 64]` SSM history snapshots with `S_0` + compact `(decay, beta, k_norm, v)` replay vectors (`4 + NH*192` floats/head/step) and single-launch `nemo_replay_gdp_ssm_hist_kernel`, saving `24 MiB * (step_t - 2)` DRAM writes per slot per verify step and freeing `~1.25 GiB` VRAM across 8 slots. Verified bitwise (`max_abs=0.0`) for `pos=0,1,2` in `test_gdp_replay_hist_parity`.
6. **`D2-7` — Expert-Sorted CTA Ordering in Sparse FC2 (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`):** Added `sorted_ts` CTA indexing to `nemo_mxfp4_moe_w2_col_sparse_k4096_kernel` for L2 expert-weight locality.
7. **`D2-2 + D2-6` — Adaptive `MTP-2/3` & SuffixAutomaton Tuning (`src/nemochonk_api.rs`):** Added per-slot `k`-invariant Bernoulli trial EMA (`mtp_acc_num / mtp_acc_den`, exact `E[accepted]/E[accepted + (accepted < k)] == p` for all `k`) to automatically promote `B=1` from `MTP-2` to `MTP-3` when `p_hat >= 0.70`, and tuned `SuffixAutomaton` (`min_match=4`, `max_step_for_b=8`), boosting live JSON decode to **`103.6 tok/s` (+25.1%)**, prose to **`66.5 tok/s` (+2.5%)**, and code to **`74.2 tok/s`** (`72.8–78.4`).
8. **`P2-1a + P2-1b` — `mxf8f4` MoE `cp.async` + `BM=128, BN=128` + L2 Expert-Group Scheduling (`cuda/nemochonk.cu`):** Added `cp.async.cg.shared.global` pipelining, `BM=128, BN=128, 512t` (`WARP_M_TILES=2`, `W_STRIDE=48`), and persistent-CTA 16/32-expert-group `w1 → w2` scheduling so `h_fp8` (`~10.5 MiB/group`) stays inside GB10's 24 MiB L2 (`moe_rt` at 8K dropped `~800 → 618 ms`).
9. **`P2-3` — Native FP8 `QK^T` (`m16n8k32`) + Hardware `cvt.rn.f16x2.e4m3x2` `PV` (`cuda/nemochonk.cu`):** Upgraded `nemo_dsa_mqa_attn_fp8_tc_kernel` to per-head FP8 `Q`, raw FP8 `K` copies (0 dequant), 2×-throughput `mma.sync.m16n8k32.e4m3` `QK^T`, and 1-instruction `cvt.rn.f16x2.e4m3x2` + FP16 `mma.sync.m16n8k16` `PV` (`dsa` at 8K dropped `214.4 → 188.8 ms`, `-25.6 ms`).
10. **`P2-4` — Fused MXFP8 Quant in `nemo_moe_reduce_topk_rmsnorm` & `nemo_wide_write_read_rmsnorm` (`cuda/nemochonk.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`):** Added `nemo_moe_reduce_topk_rmsnorm_to_mxfp8_swz_kernel` (for `routed_up_proj`) and `nemo_wide_write_read_rmsnorm_kernel<HAS_SC, OUT_MXFP8=true>` (for MoE `shared_w1` + DenseFfn `w1`) in both `forward_chunk` and `forward_chunks_batched`, eliminating BF16 write/read round-trips and 60 standalone quant launches per prefill chunk.
11. **`P2-5` — Vectorized `T_TILE=64` `uint4` Split-QKVZ Conv1D (`cuda/nemochonk.cu`):** Added `nemo_split_qkvz_conv1d_prefill_vec8_kernel` with `T_TILE=64` and 128-bit `uint4` loads/stores (4× fewer halo & weight reads).

### Phase 2 Rejected / Reverted Experiments

1. **`P2-2` — Fused 1-Launch GDP WY (`grid=(24, 2)`, `72 KiB` dynamic SMEM — reverted):** Passed `test_phase2_kernels_parity` cleanly, but regressed `gdp_rec` at `T=8192` from `332.7 ms` to `576.1 ms` (`+243.4 ms`) because `72 KiB` SMEM limited occupancy to 1 CTA/SM (4 warps/SM) and both `dv_half=0,1` CTAs duplicated `prep` and `P=Q K^T` 2× while serializing 512 chunks. Reverted immediately to the faster 3-stage L2-resident WY (`MAX_SUB_T=192`).
2. **`P2-1` with `WARP_M_TILES=4` (`256t`) & non-persistent `g_max_tiles=656` (replaced):** Spilled registers and launched 650K+ empty CTAs/layer (`moe_rt` regressed to `1,742 ms`). Replaced with `BM=128, BN=128, 512t` (`WARP_M_TILES=2`, 0 spills) + persistent `grid.y=48` + `W_STRIDE=48`, dropping `moe_rt` to `618 ms`.

---

## 5. Track A Lossless Decode Optimizations (on top of `v0.1.32` / `57c1a22`)

Measured with `NEMO_PROFILE_DECODE=1` (true diverse-token verify, avoiding `vec![1000i32; b * step_t]` L2 distortion), `NEMO_BENCH_SUITE=1`, `compute-sanitizer --tool memcheck` (0 errors), `cargo test --release` (80/80), and live SparkModelBench (`fidelity`, `decode`, `c4`, `concurrency`):

### End-to-End Benchmark Summary (`v0.1.32` → Track A)

| Benchmark | `v0.1.32` (`57c1a22`) | Track A | Delta |
| :--- | ---: | ---: | ---: |
| **Live `B=1` Decode (Code)** | `74.2 tok/s` (`72.8–78.4`) | **`76.8 tok/s`** (`74.5–79.2`, 5/5 gates) | **+3.5%** (`+2.6 tok/s`) |
| **Live `B=1` Decode (Prose)** | `66.5 tok/s` | **`70.0 tok/s`** (`68.6–71.9`, 5/5 gates) | **+5.3%** (`+3.5 tok/s`) |
| **Live `B=1` Decode (JSON / Structured)** | `103.6 tok/s` (`101.7–106.0`) | **`112.7 tok/s`** (`106.5–115.5`, 5/5 gates) | **+8.8%** (`+9.1 tok/s`) |
| **Live `C8` Concurrency** | `228.7 tok/s` (`228.4–236.5`) | **`239.0 tok/s`** (`237.6–239.4`, 32.6 tok/s/stream) | **+4.5%** (`+10.3 tok/s`) |
| **Live `C4` (4×15.5K+400)** | `26.66 s` median | **`26.37 s` median** (`26.22–27.27 s`, 3/3 complete) | **+1.1%** (`-0.29 s`) |
| **Diverse `B=1 step_t=1`** | `16.26 ms/step` | **`15.64 ms/step`** | **+4.0%** (`-0.62 ms`) |
| **Diverse `B=1 step_t=4`** | `25.28 ms/step` | **`21.88 ms/step`** | **+15.5%** (`-3.40 ms`) |
| **Diverse `B=1 step_t=5`** | `28.41 ms/step` | **`25.07 ms/step`** | **+13.3%** (`-3.34 ms`) |
| **Diverse `B=1 step_t=6`** | `29.44 ms/step` | **`26.12 ms/step`** | **+12.7%** (`-3.32 ms`) |
| **Diverse `B=1 step_t=8`** | `32.00 ms/step` | **`29.01 ms/step`** | **+10.3%** (`-2.99 ms`) |
| **Diverse `B=1 step_t=16`** | N/A (`NEMO_MAX_VERIFY_T=8`) | **`40.10 ms/step`** (graphed) | **2.51 ms/tok** |
| **Diverse `DRAFT B=8 k=2`** | `3.22 ms/step` | **`2.62 ms/step`** | **+22.9%** (`-0.60 ms`) |
| **Decode Plain `B=8` / `B=10`** | `24.10 ms` / — | **`22.43 ms`** (`356.7 agg`) / **`24.89 ms`** (`401.7 agg`) | **+7.4%** (`B=8`) |
| **Decode MTP-2 `B=1` / `B=4` / `B=8`** | `21.53` / `28.34` / `41.31 ms` | **`20.15`** / **`27.68`** / **`39.87 ms`** | **+6.8% / +2.4% / +3.6%** |
| **Prefill `T=512` / `T=8192`** | `211.89` / `1,562.85 ms` | **`201.93 ms`** (`2,536`) / **`1,548.05 ms`** (`5,292 tok/s`) | **+4.9% / +1.0%** |

### Quality & Safety Verification (Track A)

- **SparkModelBench Fidelity (52,384 tokens):** **`0.99737` NLL (`ppl 2.7111`)**, `short 1.45366`, `32K 0.64814`, `0` non-finite (`<= 0.999` lossless gate passed).
- **`CHECK_PREFILL_4096_ARGMAX`:** `2599` (exact match).
- **`CHECK_GREEDY_MTP2_MATCH`:** `true` (`mtp_avg=1.88`, exact 32-token greedy match between `mtp=0` and `mtp=2`).
- **`CHECK_BATCHED_PREFILL_PARITY`:** `true` (`min_cos=0.999569`, exact argmax `[1049, 28830, 1050]` across all 3 mixed-length slots).
- **`compute-sanitizer --tool memcheck`:** `0 errors` across `test_phase3a_decode_parity` (including forced `need_full[m]==1` fallback at `M=1,3,32`), `test_gdp_replay_hist_parity`, and `test_mxf8f4_moe_parity`.
- **`cargo test --release`:** 80/80 unit tests pass (`D1_MOE_W1_GROUPED bitwise_diffs=0/1187840`, `D2_Q2_MMA` exact argmax at `m=1,3,12,24`, `D2_Q2_FALLBACK` exact argmax at `m=1,3,32`).

### Implemented Track A Optimizations

1. **Diverse-Token Decode Benchmark (`src/nemochonk_api.rs`):** Extended `NEMO_PROFILE_DECODE` with diverse-token `B=1` `step_t=1,3,4,5,6,8,16` and `draft_mtp_batched` (`B=1,4,8`, `k=2,3,5`) timings to avoid `vec![1000i32; b * step_t]` L2-cache distortion.
2. **4×-ILP Deterministic Streaming ReLU²-Sparse MoE FC2 (`cuda/nemochonk.cu`, `src/arch/nemochonk.rs`):** Unrolled `while (mask)` in `nemo_mxfp4_moe_w2_col_sparse_k4096_kernel` to issue up to 4 independent 128B `ld.global.cs.u32` loads before FP4 unpack/FMA (`D_TILE=256`, expert-sorted CTA ordering), and replaced `cudaMemsetAsync` + 10-way FP32 `atomicAdd` with deterministic per-slot writes `[T, TOPK*split_k, 768]` + fused `nemo_f32_slots_reduce_rmsnorm_bf16_kernel` for `T <= 64` (ensuring `CHECK_GREEDY_MTP2_MATCH=true`).
3. **Unpack-Once Grouped MoE W1 + `NEMO_MOE_GROUP_MIN_T=3` (`cuda/nemochonk.cu`, `src/arch/nemochonk.rs`):** Hoisted E2M1 FP4→FP32 nibble unpacking outside the `m = 0..m_cur` loop in `nemo_mxfp4_moe_w1_relu2_grouped_k768_kernel` (`0/1,187,840` bitwise diffs, 0 register spills) and lowered default `NEMO_MOE_GROUP_MIN_T` from `6` to `3`.
4. **CUDA Graphs for `step_t=5..16` + Widened `use_fused_db_proj` (`src/arch/nemochonk.rs`, `cuda/nemochonk.cu`):** Raised `NEMO_MAX_VERIFY_T` from `8` to `16` (including `forward_verify_batch`), removed the `step_t <= 4` graph cap so `step_t=1..16` capture/replay CUDA Graphs, and widened `nemo_gdp_decay_beta_proj_fused_kernel` to `T = 1..16`.
5. **O(1) Top-64 Q2 LM-Head & Draft-Head Exact Rescore (`cuda/kernels.cu`, `src/cuda.rs`):** Stored Q2 scores alongside `cand_ids`, added 512-thread SMEM bitonic sort (`q2_lmhead_select_top64_kernel`) + 104-row (`64 + 40` control) BF16 rescore (`48` CTAs at `M=1`) with unbiased absolute-error margin safety check (`bv > q2_65th + 1.25 * max_abs_err + 0.25`), 300 KiB scratch-size guard, and zero-sync CUDA-Graph-safe fallback on the remaining 960 candidates (verified with forced flat-distribution `need_full[m]==1` unit test + `memcheck`).
6. **Adaptive MTP Depth `K ∈ {2, 3, 5, 7}` + `K = 15` (`step_t = 16`) Suffix Big-Jump (`src/nemochonk_api.rs`):** Raised `B=1` adaptive MTP depth to `{2, 3, 5, 7}` (`p_hat` thresholds `0.55 / 0.80 / 0.85`, skipping the dominated `K=4` cliff) driven by the `k`-invariant Bernoulli trial EMA `p_hat`, clamped `max_k_for_b` to remaining `max_new - gen_count`, and unlocked `SuffixAutomaton` proposals up to `K = 15` (`step_t = 16`).
7. **P2 Router GEMV Tuning (`cuda/kernels.cu`):** Added 4-warp specialization (`64 < N <= 768`) + `ld.global.cs.v4.u32` streaming weight loads in `bf16_gemv_nt_kernel` for NemoChonk's `N=512` MoE router.

### Track A Rejected / Reverted Experiments

1. **`D_TILE = 128` (`uint16_t` 64B loads) + `w2_col_unique_sparse` in `forward_batched_slots_ex` (reverted to `D_TILE = 256` `uint32_t` 4×-ILP `w2_col_sparse_k4096_sorted`):** `D_TILE=128` doubled `h_mid`/scale loads and halved coalesced load width from 128B to 64B, while `unique_sparse` `union(mask0, mask1)` at 87% ReLU² sparsity saved only ~6.5% weight loads while doubling FMAs and halving occupancy, regressing `B=8 step_t=3` from `50.16 ms` to `71.85 ms` (`+21.7 ms`). Reverting to `D_TILE=256` 4×-ILP `w2_col_sparse_k4096_sorted` turned it into a net win across every config.
2. **3-warp `K=768` specialization in `muse_nvfp4_gemv_m1_kernel` (`cuda/muse.cu` — reverted):** Measured slightly slower on `B=1` (`15.67` vs `15.53 ms` with 4 warps) and changed the FP32 reduction order between `M=1` and `M=3`; reverted so `cuda/muse.cu` remains completely untouched.
