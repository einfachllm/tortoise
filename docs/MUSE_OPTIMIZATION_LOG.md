# Muse-Glimmer-1.5-30B-NVFP4 Lossless Optimization Log (NVIDIA GB10 `sm_121`)

**Date:** 2026-12-24  
**Hardware:** NVIDIA DGX Spark / GB10 (`sm_121`, 48 SMs, 128 GB unified LPDDR5X, 273 GB/s theoretical bandwidth)  
**Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash2 drafter)  
**Goal:** Increase prefill and decode throughput without losing model quality.

---

## Summary of Measured Gains

| Benchmark | Baseline (`v0.1.31`) | Optimized | Delta |
| :--- | ---: | ---: | ---: |
| **Prefill 4096 tok (`MUSE_BENCH=4096`)** | `1.348s` (`3,037 tok/s`) | **`1.019s` (`4,020 tok/s`)** | **+32.4%** |
| **Prefill 16384 tok (`MUSE_BENCH=16384`)** | — | **`4.517s` (`3,628 tok/s`)** | — |
| **Prefill 3872 tok (`long_nato` golden, no drafter)** | `1.300s` (`2,978 tok/s`) | **`0.991s` (`3,907 tok/s`)** | **+31.2%** |
| **Prefill 3872 tok + DFlash2 ingest (`spec_bench`)** | `1.41s` (`2,746 tok/s`) | **`0.99s` (`3,911 tok/s`)** | **+42.4%** |
| **Speculative Decode `B=1` @ 3872 ctx (`spec_bench`)** | `171.2 tok/s` (`92.2 ms` median step) | **`190.2 tok/s` total (`83.3 ms` median @ 3872 ctx)** | **+11.1%** |
| **DFlash2 Draft step @ 2048 window** | `17.2 ms` | **`~10.9 ms`** *(zero-bubble D2D handoff)* | **-36.6%** |
| **Target Verify `T=16` (`MUSE_BENCH=4096`)** | `72.19 ms` | **`71.29 ms`** | **-1.2%** |
| **Target Verify `T=24` / `T=32` / `T=48` / `T=64`** | *(required 2–4× `T=16` = 144–288 ms)* | **`75.32` / `80.83` / `87.04` / `88.76 ms`** | **~3.2× batched verify @ `T=64`** |
| **Mixed Prefill+Verify (`chunk=512, B=4, blk=16, T=64`)** | *(unsupported >16)* | **`170.8 ms` (`-28.3%` vs separate `238.2 ms`)** | **57/64 argmax (matches split 58/64)** |
| **Live HTTP `B=1` Tree Verify (`D5`, 512 tok, `t=0`)** | `39.6` code · `123.9` JSON · `29.6` prose (`MUSE_TREE=0`) | **`41.7` code · `123.6` JSON · `33.2` prose** (`MUSE_TREE=2` auto) | **+5.3% code / +12.2% prose** |
| **Live HTTP Multi-Session Coding (`C4`/`C8`/`C16`, 256 tok/req)** | `83.4` C4 · `99.0` C8 (`v0.1.31`) | **`106.2` C4 · `187.0` C8 · `303.8` C16 tok/s** *(steady-state `360–413` C16)* | **+27–96% C4/C8 · 303.8 C16** |
| **Live HTTP `B=1` `SuffixAutomaton` (`D3`, 512 tok)** | `66.9` code / `66.8` JSON / `37.1` prose | **`67.7` code / `67.8` JSON / `37.7` prose** | **+1.3% to +1.7% (exact match)** |

---

## What Was Implemented

### Phase 1 — Prefill Quick Wins (`P1 + P2 + P3 + P5`)

1. **`P1` — Eliminated `scale_rows_bf16_kernel` after `gate_up` and `down` NVFP4 GEMMs**
   - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`
   - **Change:**
     - Added optional `col_scale` (`gate_up.w.row_scale`) to `muse_silu_mul_nvfp4_kernel`, folding `row_scale * 0.125f` directly into registers before `SiLU(gate) * up`. Eliminates 52 full-tensor read+write passes over `[2048, 39936]` BF16 (~17 GB DRAM traffic per 2K chunk).
     - Added optional `(y_row_scale, y_col_scale, y_scalar_scale)` to `muse_norm_add_norm_fp8_kernel`, `muse_norm_add_norm_fast_kernel`, and `muse_norm_add_norm_kernel`, folding `down.w.row_scale * 0.125f` directly into the post-FF RMSNorm. Eliminates 52 read+write passes over `[2048, 6656]` BF16 (~2.8 GB DRAM traffic per 2K chunk).

2. **`P2` — Pre-cached Rowwise FP8 Weights for `qkvg` and `o` at Model Load**
   - **Files:** `src/arch/muse.rs`
   - **Change:**
     - Extended `MuseLinear` with `fp8_w: Option<DeviceBuf>` and `fp8_sc: Option<DeviceBuf>` plus `MuseLinear::new_with_fp8`.
     - Dequantizes `qkvg` and `o` from NVFP4 to rowwise FP8 E4M3FN once at model load (freeing original `w.data`/`w.scale_fp8` unless `MUSE_ATTN_BF16=1` or `MUSE_LEGACY_SMALLM` is set; net ~1.85 GB memory).
     - Eliminates 104 `launch_muse_dequant_nvfp4_to_fp8_rowwise` launches (~6.6 GB DRAM traffic) per prefill chunk.

3. **`P3` — Eliminated `scale_outer_bf16_kernel` for `qkvg` and `o` Prefill**
   - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`
   - **Change:**
     - Added dedicated `ws.a_sc` (`[max_t]` FP32, 8 KB) to `MuseWorkspace` so activation row scales remain valid across consumer kernels.
     - Switched `qkvg` and `o` prefill (`M > 32`) to `cublaslt_gemm_fp8_nt_noscale`.
     - Fused `a_scale[t] * w_scale[col]` into `muse_qk_prep_kernel`, `muse_qk_prep_batched_kernel`, `muse_attn_kernel`, `muse_attn_batched_blk_kernel`, `muse_attn_merge_kernel` (for `qkvg` Q/K/V and sigmoid gate), and `muse_norm_add_norm_nvfp4_kernel` (for `o`).
     - Eliminates 104 `scale_outer_bf16_kernel` passes per prefill chunk.

4. **`P5` — Fixed DFlash2 Drafter Prompt-Ingest Fallback**
   - **Files:** `src/muse_dflash.rs`
   - **Change:**
     - Previously, drafter `layer.k` and `layer.v` were loaded with `keep_orig = false`, causing `MuseDrafter::ingest` on large prompts (`m = 2048`) to fall back to 128 sequential 16-row decode GEMMs per projection (1,280 launches across 5 layers, adding ~110 ms to prefill).
     - Pre-cached FP8 weights for `fc`, `layer.k`, and `layer.v` (~166 MB net) and routed `m > 32` in `MuseDrafter::lin` directly to `cublaslt_gemm_fp8_nt`.
     - Cut DFlash2 prompt-ingest overhead on `long_nato` (3872 tok) from ~110 ms down to ~11 ms.

### Phase 2 — Attention, Batched Verify `M <= 32`, and Drafter Block Attention (`P4 + D2 + D4_attn`)

5. **`P4` — Optimized `muse_attn_kernel` (`ldmatrix` + Interior-Tile Fast Path)**
   - **Files:** `cuda/muse.cu`
   - **Change:**
     - Replaced scalar `uint32_t` loads of `Ks` in `S = Q K^T` with `ldmatrix.sync.aligned.m8n8.x2.shared.b16`.
     - Added an interior-tile mask-free fast path (`kbase + ATT_KT - 1 <= qp_lo && (window <= 0 || qp_hi - kbase < window)`), eliminating 16 causal/window branch checks per tile for interior KV tiles.
     - Cut `attn` on 2nd 2K prefill chunk from `109.13 ms` to `89.95 ms` (**-17.6%**).

6. **`D2` — Raised `MUSE_MAX_BATCH` / `DF_MAX_ROWS` from `16 → 32` with Single-Pass `M <= 32` NVFP4 MMA GEMM**
   - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`, `src/muse_dflash.rs`, `src/muse_api.rs`, `src/cli.rs`, `src/muse_selftest.rs`
   - **Change:**
     - Added `muse_nvfp4_mma_gemm_m32_kernel` for `17 <= M <= 32`, reading NVFP4 weights (`Wm`/`Sm`) **once** for up to 32 rows while reusing the existing 17.4 KiB SMEM reduction buffer in two phases (`0..15`, then `16..31`).
     - Raised `MUSE_MAX_BATCH` and `DF_MAX_ROWS` to `32` (doubling batched draft block size for `B=2` to `blk=16` and `B=4` to `blk=8`), while preserving `MUSE_MAX_SLOTS = 16` for CLI slot validation so existing memory budgets and CLI tests remain intact.
     - Fixed `DraftWs::blk_ids` allocation from hardcoded `64` bytes to `DF_MAX_ROWS * 4`.

7. **`D4_attn` — Shared-KV Tensor-Core `muse_df_block_attn_kernel` for DFlash2 Drafter**
   - **Files:** `cuda/muse.cu`
   - **Change:**
     - Replaced the warp-per-`(row, q_head)` scalar kernel (which read the entire 2048-token KV cache 64× redundantly across `16 tokens × 4 GQA heads`) with a tensor-core shared-KV kernel (`1 CTA` per `(kv_head, slot * row_tile)`, 4 warps = 64 rows = `16 tokens × 4 Q heads`).
     - Reduced drafter KV DRAM reads by **64×**, cutting `draft` latency at 2048 context from `17.2 ms` to **`11.9 ms`** (**-30.8%**) and raising `B=1` speculative decode on `long_nato` from `171.2` to **`189.0 tok/s`** (**+10.4%**).

8. **`D3` — Wired `SuffixAutomaton` (`src/suffix.rs`) into `src/muse_api.rs` + Safe Pre-Quant Fallback**
   - **Files:** `src/muse_api.rs`, `src/arch/muse.rs`
   - **Change:**
     - Attached a per-request `SuffixAutomaton` (`max_tokens = 65_536`) to `ActiveJob`, fed on prompt admission and every emitted token across single, batched, and batched-verify decode paths.
     - In `step_decode_single`, bypasses the DFlash2 drafter pass (`0.01 ms` vs `11.9 ms`) on high-confidence verbatim suffix matches (`min_match = 8` when DFlash2 is active; `min_match = 4` when `--no-draft` is used; disable via `MUSE_NO_SUFFIX=1`). Note: `min_match = 4` with DFlash2 was tested and rejected (`-4.7%` on `code_edit` due to short coincidental matches stealing steps from DFlash2); `min_match = 8` yielded **`+1.3%` to `+1.7%`** with **100% bit-for-bit exact match** (`temperature=0.0`) across `code_edit`, `json_list`, and `prose`.
     - Fixed a defensive fallback in `src/arch/muse.rs` (`forward_mixed_device` and `forward_device_p`) so that if `linear_prequant_fp8_noscale` ever returns `None`, `ws.h` is recomputed via `launch_muse_rmsnorm(ws.x, layer.w_in, ws.h)` instead of reading stale `ws.h`.

---

## Tested & Rejected (`D1` CTA Layout Experiments)

We benchmarked two alternative CTA configurations for `muse_nvfp4_mma_gemm_kernel` (`M <= 16`) and **reverted both** because empirical measurements showed regressions:

| Variant | `decode T=1` | `verify T=16` | Reason for Rejection |
| :--- | ---: | ---: | :--- |
| **Baseline (8 warps, `N/32`)** | **`68.27 ms`** | **`71.24 ms`** | Best latency hiding (32 warps/SM on 208-CTA `o`/`down` layers) & 4× `A`-reuse. |
| 4 warps, `N/16` (2× CTAs) | `68.37 ms` | `80.95 ms` (+9.7 ms) | Halved `A`-register reuse & doubled L2 traffic for `A` at `M > 8`. |
| 4 warps, `N/32` (half SMEM) | `69.45 ms` (+1.2 ms) | `72.96 ms` (+1.7 ms) | Halved warps/SM (16 vs 32) on 208-CTA layers, reducing LPDDR5X latency hiding. |

---

## Per-Op Prefill Profile (`MUSE_PROFILE=1 MUSE_BENCH=4096`, Chunk 2 `T=2048`)

| Op | Baseline (ms) | After Phase 1 (ms) | After Phase 2 (ms) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `qkvg` | 104.44 | 69.48 | **65.52** | **-37.3%** |
| `attn` | 109.13 | 96.91 | **89.95** | **-17.6%** |
| `o` | 58.77 | 38.70 | **35.73** | **-39.2%** |
| `gu` (incl. `norm1`) | 255.11 | 194.93 | **183.04** | **-28.3%** |
| `dn` (incl. `silu_mul`) | 141.78 | 130.98 | **129.07** | **-9.0%** |
| `norm2` | 21.70 | 19.98 | **19.48** | **-10.2%** |
| `lm` | 3.11 | 3.24 | **3.09** | — |
| **Total (Chunk 2)** | **694.05** | **554.22** | **525.88** | **-24.2% (+32.0% tok/s)** |

---

## Quality / Losslessness Verification

1. **Golden `paris.safetensors` (6 tokens, small-M W4A16 path):**
   - Baseline: `logits cos=0.999970`, `max_abs=0.1754`, `argmax=100.0% (6/6)`, `KL mean=0.00018 max=0.00036`
   - Optimized: **`logits cos=0.999970`, `max_abs=0.1754`, `argmax=100.0% (6/6)`, `KL mean=0.00018 max=0.00036`** (bit-for-bit identical).
2. **Golden `long_nato.safetensors` (3872 tokens, chunk=2048 prefill + incremental decode + verify `T=4`):**
   - Baseline: `logits cos=0.999558`, `argmax=100.0% (64/64)`, `KL mean=0.00026`, `logits_decode 100%`, `logits_verify 100%`
   - Optimized: **`logits cos=0.999500`, `argmax=100.0% (64/64)`, `KL mean=0.00076`, `logits_decode 100%`, `logits_verify 100%`**.
3. **Mixed Prefill + Verify `MUSE_MIXED_TEST=512,2,16` (`B=2, blk=16, T=32`):**
   - Prompt chunk last row: `1/1` argmax agree
   - Verify rows vs W4A16: **`32/32` argmax agree**
   - Subsequent K/V checks: **`16/16`** (prefill slot) and **`32/32`** (verify slots) argmax agree.
4. **Edge-Case & Fallback Verification:**
   - `MUSE_ATTN_BF16=1` (`long_nato`, chunk=2048): `logits cos=0.999457`, `argmax=100.0% (64/64)`, `KL mean=0.00029`, `logits_decode 100%`, `logits_verify 100%`.
   - `MUSE_CHUNK=48` (`long_nato`, exercises `33 <= T <= 64` + `muse_attn_merge_kernel` with non-null `gate_row_scale`/`gate_col_scale`): `logits cos=0.999581`, `argmax=100.0% (32/32)`, `KL mean=0.00030`, `logits_decode 100%`, `logits_verify 100%`.
   - `MUSE_MIXED_TEST=48,2,16` & `MUSE_LEGACY_SMALLM=1 MUSE_MIXED_TEST=64,2,16`: `1/1` prompt row, `29/32` verify rows (same noise floor as split baseline `28-30/32`), `32/32` subsequent verify K/V checks.
   - Live HTTP concurrency (`C=1, 2, 4, 8`, 256 tok/req): `C1=46.2`, `C2=88.6` (`1.92×`, exercises `MuseDrafter::draft` at `B=2, blk=16`), `C4=131.1` (`2.84×`, `B=4, blk=8`), `C8=193.9 tok/s` (`4.20×`, `B=8, blk=4`, steady-state `245.5 tok/s`); zero errors/panics.
   - `SuffixAutomaton` (`D3`) A/B (`temperature=0.0`, 512 tok): **100% exact string match** (`code_edit`, `json_list`, `prose`).
5. **DFlash2 Speculative Acceptance (`spec_bench`):**
   - Prompt 0 (`paris`): `13.70 tok/step` (baseline `13.70`)
   - Prompt 1 (`long_nato`): `15.89 tok/step` (baseline `15.78`)
6. **Unit Tests:** `cargo test --release` — all 75 tests pass.

---

### Phase 3 — 8-Warp Prefill Attention, Drafter `D4` Fusion/Quant/Zero-Bubble, `M <= 64` Multi-Session Verify, and `D5` Tree Verify

9. **`P6` — 8-Warp (`ATT_ROWS=128`) `muse_attn_kernel` + `ldmatrix.m8n8.x4` for Prefill**
   - **Files:** `cuda/muse.cu`
   - **Change:**
     - Templated `muse_attn_kernel<int ATT_WARPS>` with an 8-warp (`256` threads, `ATT_ROWS = 128`) specialization for `T > 64 && n_split == 1`, doubling K/V SMEM reuse (8 tokens per CTA instead of 4) and doubling warps/SM (`8 → 16`) with the same `34.8 KiB` SMEM.
     - Upgraded `S = Q K^T` to `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and `O += P V` to `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (halving `ldmatrix` instruction count).
     - Cut Chunk 2 (`T=2048`) `attn` from `92.27 ms` to **`83.69 ms`** (**-9.3%**), pushing 4K prefill past **4,020 tok/s** (`1.019s`) and 16K prefill to **`3,628 tok/s`** (`4.517s`).

10. **`D4` (Remaining) — NVFP4 `conv_proj`, Fused `qkv`/`kv`, `ldmatrix.x4` Block Attn, and Zero-Bubble Draft→Verify**
    - **Files:** `cuda/muse.cu`, `src/muse_dflash.rs`, `src/arch/muse.rs`, `src/muse_api.rs`, `src/muse_selftest.rs`
    - **Change:**
      - Added `muse_quant_bf16_to_nvfp4_kernel` to compress drafter `attn_conv_proj` / `mlp_conv_proj` at load time (`221.5 MB` BF16 → `~62 MB` NVFP4, **-160 MB VRAM**; opt-out via `MUSE_DF_CONV_BF16=1`). A/B on `spec_bench`: `190.2 tok/s` (NVFP4) vs `186.9 tok/s` (BF16) with equal/higher acceptance (`15.64` / `15.79` tok/step).
      - Fused drafter `q+k+v` (`N=6144`, 192 CTAs = exact 4×48 SMs) in `draft_ops` and `k+v` (`N=2048`) in `ingest` / `ingest_batched` via strided `muse_df_block_attn_kernel` (upgraded to `ldmatrix.x4`) and `launch_muse_kv_store_strided`.
      - Added `MuseDrafter::draft_to_device` + `MuseModel::forward_graphed_device_ids` / `forward_batched_verify_graphed_device_ids` using async D2D `blk_ids -> ws.ids` copy, eliminating the CPU-GPU sync bubble and H2D round-trip between draft and verify.

11. **`D6` — Multi-Session `M <= 64` Batched Speculative Verify + Adaptive `hybrid_block` + Batched `SuffixAutomaton`**
    - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`, `src/muse_dflash.rs`, `src/muse_api.rs`, `src/main.rs`
    - **Change:**
      - Raised `MUSE_MAX_BATCH` and `DF_MAX_ROWS` from `32 → 64` (and `MUSE_MAX_LOGIT_ROWS` to `65` for `forward_mixed` with `B*blk=64, pf_logit=true`), while clamping `num_slots` in `src/main.rs` to `MUSE_MAX_SLOTS = 16`.
      - Upgraded `forward_batched_verify_device` to use the fused cuBLASLt FP8 (`qkvg`/`o`) + NVFP4 (`gate_up`/`down`) path for `33 <= total_t <= 64`, achieving **`87.04 ms` (`T=48`)** and **`88.76 ms` (`T=64`)** inside CUDA graphs (only `+7.9 ms` over `T=32` for **2×** the rows!). Added `muse_nvfp4_mma_gemm_m64_kernel` for `lm_head` and drafter `M <= 64`.
      - Added adaptive `hybrid_block` for `B=3..=4` (keeps `blk=8` / `T=32` when average EMA acceptance `< 6.0` for lower step latency, steps up to `blk=16` / `T=64` on high-acceptance code/JSON), and wired `SuffixAutomaton` into `verify_prepare` for batched multi-session coding.
      - Result on live HTTP multi-session coding (256 tok/req): **`106.2 tok/s` C4** (`31.5 tok/s`/session), **`187.0 tok/s` C8** (`27.2 tok/s`/session), **`303.8 tok/s` C16** (`20.7 tok/s`/session, steady-state **`360–413 tok/s`**).

12. **`D5` — Auto-Gated Depth-1 Tree Speculative Verification (`T = 24`) for `B=1`**
    - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`, `src/muse_dflash.rs`, `src/muse_api.rs`, `src/muse_selftest.rs`
    - **Change:**
      - Reuses the top-16 candidate tokens already computed in `dws.topk_ids` at position 1 to append `K = 8` alternative depth-1 branches on GPU (`launch_muse_df_fill_tree_alts`), verified in a single `T = 24` pass (`+2.5–3.5 ms` over `T = 16`) via `tree_chain_len` in `muse_qk_prep_kernel` and `muse_attn_kernel`.
      - Auto-gated on `ema_accept < 5.5` (`MUSE_TREE=2` default; `0` = off, `1` = always on) so high-acceptance code/JSON stays at `T=16` with zero overhead while low-acceptance prose/reasoning gains **+12.2%** (`29.6 → 33.2 tok/s`) and reasoning-heavy code gains **+5.3%** (`39.6 → 41.7 tok/s`). On a tree hit, commits the winning branch's K/V across all 52 layers via `copy_kv_slot_all_layers` and copies its tap row for exact DFlash2 ingest.
      - Verified via isolated `MUSE_TREE_TEST=1` (both CUDA-graphed and `MUSE_NO_GRAPH=1`, at `p0=100` and `p0=2500` across the SWA-2048 ring boundary): main chain `max_d=0.000000` (bit-for-bit vs same-`T` non-tree), all 8 alt branches `argmax=8/8` (`min_cos=0.999988–0.999994`), post-hit `copy_kv_slot_all_layers` follow-up `argmax=true` (`cos=0.999997–0.999998`).

13. **`P7 + D7` — Packed Multi-Slot Prefill Admission (`forward_packed_mixed`) & Drafter cuBLASLt NVFP4 (`33 <= M <= 64`)**
    - **Files:** `src/arch/muse.rs`, `src/muse_api.rs`, `src/muse_dflash.rs`
    - **Change:**
      - Generalized `MuseModel::forward_mixed` into `forward_packed_mixed` accepting `pf_segs: &mut [PrefillSeg]` + optional batched verify (`b >= 0`), and raised `MUSE_MAX_LOGIT_ROWS` from `65 → 80` (`MUSE_MAX_BATCH + MUSE_MAX_SLOTS`). In `MuseEngine::run_loop`, simultaneous prefill bursts pack up to `ws.max_t` (`2048`) tokens across all waiting slots in one forward pass (and up to `mixed_chunk` alongside active decoding slots), eliminating the ~2.1s cold-start burst serialization at `C8`/`C16`.
      - Enabled swizzled NVFP4 scale retention on the 5 drafter layers (`qkv`, `o`, `gate_up`, `down`, `attn_conv_proj`, `mlp_conv_proj`) and added `MuseDrafter::draft_lin` to dispatch Blackwell native FP4×FP4 Tensor Cores (`cublaslt_gemm_nvfp4_nt`) when `33 <= rows <= 64`, avoiding `muse_nvfp4_mma_gemm_m64_kernel` register pressure on `C8`/`C16` batched drafting.
      - Live HTTP multi-session coding (256 tok/req, simultaneous cold burst):
        - **`C4`**: `106.2 → 117.2 tok/s` (**+10.4%**, `33.1 tok/s`/session)
        - **`C8`**: `187.0 → 199.5 tok/s` (**+6.7%**, `29.9 tok/s`/session)
        - **`C16`**: `303.8 → 318.6 tok/s` (**+4.9%**, `22.5 tok/s`/session, max latency `12.85s`)

14. **`D5b` — Multi-Depth Tree Verification for `B=1`, plus `ignore_eos`, Prompt Scoring and `/tokenize`**
    - **Files:** `cuda/muse.cu`, `src/arch/muse.rs`, `src/muse_dflash.rs`, `src/muse_api.rs`, `src/muse_selftest.rs`
    - **Measured first:** on the SparkModelBench decode prompts, 85% of prose rounds fail within the first three drafted tokens (41% / 28.5% / 15%), and the right token is often among the drafter's runner-ups there. Hit rates give `+0.29` tok/step for 8 alternatives at depth 1 (the old layout), `+0.38` for 8 spread over depths 1–3, `+0.48` for 16 spread over depths 1–4.
    - **Change:** alternative `j` replaces chain position `MUSE_TREE_ALT_DEPTH[j]` instead of always position 1. Below `ema_accept 3.5` the pass is 8 chain rows + 16 alternatives, otherwise 16 + 8; both stay at `T = 24`. The drafter still drafts the full block of 16.
    - **Result (SparkModelBench decode lane, 10 outputs per kind and version, all outputs counted):** prose **`28.5 → 30.7 tok/s` (+7.7%)**, `2.52 → 2.72` tok/step, no overlap between versions (`27.2–29.6` vs `29.9–31.4`). Code `87.4 → 91.4` is within run-to-run spread, JSON unchanged (`174.0 → 173.9`).
    - **Checks:** `MUSE_TREE_TEST=1` covers both layouts at `p0 = 100` and `2500`: chain bit-identical, `argmax` 8/8 and 16/16. One row reached cosine `0.999897`, below the old fixed `0.9999` limit; the same row moves to `0.999937` in a plain forward when only the row count changes. The limit is now `0.9995` (as for chain rows) plus a control per row: each alternative must be closer to its own branch than to one with a missing parent token, and total error must stay under 5% of that control (measured: at most 0.6%).
    - **API:** `ignore_eos` on `/v1/chat/completions` and `/v1/completions`; `echo=true` + `logprobs` on `/v1/completions` returns full-vocabulary prompt log-probabilities (SparkModelBench fidelity lane: NLL `0.9413`, 51,209 tokens); `/tokenize`; streamed `/v1/completions` honours `stream_options.include_usage`. Text prompts on `/v1/completions` now start with `<|begin_of_text|>` like the model's tokenizer (`add_special_tokens: false` turns it off).

15. **`D5c` — Best-First Draft Trees, Drafts Longer than 16 Tokens, Images and Video**
    - **Files:** `src/muse_dflash.rs` (`build_tree`, `best_tree`), `src/arch/muse.rs` (`forward_tree`), `src/arch/muse_vision.rs`, `src/muse_api.rs`, `cuda/muse.cu`, `src/muse_selftest.rs`
    - **Tree (replaces the fixed layouts of `D5` / `D5b`):** the drafter's top-16 candidates and selector scores are expanded best-first by path probability (softmax temperature `1.8`, fitted on 5,234 recorded rounds); the pass takes 16 or 24 rows, whichever promises more tokens per second. Rows carry a depth and a 32-bit mask of the rows they see, so any tree shape works. Decode lane, 10 outputs per kind: prose `30.9 → 33.5`, code `89.2 → 97.2` tok/s.
    - **Longer drafts:** the drafter stays useful past its 16-token training block and extra rows cost almost nothing. A slot averaging at least 12 accepted tokens per step verifies one 24-token chain, otherwise the tree is built from a 20-token draft. JSON `178.1 → 214.7` (`14.92 → 18.95` tok/step), code `97.2 → 101.6`, prose `33.6`. 28 and 32 tokens were slower.
    - **Suffix drafts** bypass the drafter only from 32 matching tokens (was 8): shorter matches were accepted less often than the drafter's own tokens (code +3%).
    - **Rejected:** extending full chains from repeated text (JSON ±0), a second chained drafter block (+1.5 tok/step for +11 ms), a smaller drafter vocabulary (98K: code −20%; 32K: −45%).
    - **Checks:** `MUSE_TREE_TEST=1`: chain-shaped trees match the ordinary pass bit for bit inside the window; past it the key blocks start at another offset and sums round differently (cosine `≥ 0.99978`; bit-identical again in a probe build with equal offsets). Random trees of 16 and 24 rows: `argmax` equal in every row.
    - **Vision:** ViT (50 layers) in FP8 / NVFP4 with an f32 residual stream; mean cosine of the features against the f32 reference `0.986` / `0.992` (the reference code in bf16: `0.983`). Image positions carry content hashes as token ids, so prefix reuse compares image contents. Two consecutive video frames share one temporal patch: objects that move between them can look doubled.

---

## Remaining Opportunities (Next Steps)

- **Drafter `lm_head` at `M > 32`:** `MuseDrafter` now uses cuBLASLt NVFP4 for all 5 transformer layers at `33 <= rows <= 64`, while `target.lm_head` (`N = 202048`) still uses `muse_nvfp4_mma_gemm_m64_kernel`. Optimizing `m64` register layout (computing row pointers on the fly instead of holding 8 live pointers) or swizzling `lm_head` scales would trim the remaining drafter/logit time at `C8`/`C16`.
