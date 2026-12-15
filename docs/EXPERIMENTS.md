# Optimization & Experiment Log (`v0.1.11` – `v0.1.13` Exploration)

This document records every kernel, quantization, drafting, and memory optimization tested on NVIDIA GB10 (`sm_121`, DGX Spark, `Qwen4-35B-A3B-NVFP4`) during the `v0.1.11`–`v0.1.13` tuning cycle—including **what shipped**, **what worked on silicon but was reverted**, and **what was pruned** with exact measurements and root causes so future sessions do not repeat dead ends.

- **Current release baseline:** `v0.1.12` (`fd5c5b9`); `v0.1.13` candidate adds §2 A–D
- **Hardware:** NVIDIA GB10 (`sm_121`, unified LPDDR5X, 24 MB L2, `cudaDevAttrPageableMemoryAccess = 1`)
- **Model:** `Qwen4-35B-A3B-NVFP4` (`--dense-dtype fp8`, DFlash2 FP8 64K + SAM suffix)

---

## 1. What Worked & Is Shipped (`v0.1.11` – `v0.1.12`)

| Optimization | Release | Silicon Result | Notes |
| :--- | :--- | :--- | :--- |
| **Warp-level MoE softmax + top-k** (`moe_softmax_topk_warp_kernel<256\|512>`) | `v0.1.11` | **6.7×** decode (`0.656 → 0.098 ms`), **11.6×** prefill (`4.01 → 0.35 ms`) | `34–48` regs, `0` spills, `0` memcheck errors. |
| **16-row `uint4` NVFP4 MoE down-reduce** (`moe_nvfp4_down_reduce_i512_kernel`) | `v0.1.11` | **+40.6%** (`1.75 → 1.25 ms`) | Transposed smem + `uint4` loads. |
| **Zero-spill Q2 LM-head screen** (`q2_lmhead_screen_k2048_kernel<1..8>`) | `v0.1.11` | **2.0×–3.6×** faster at `M=5..8` | `80–255` regs + `2.4 KB` spills → `30–48` regs, `0` spills (smem top-2, rolled loops). |
| **Batched prefill MoE + 4-stream overlapped `cublaslt_gemm_nvfp4_nt_moe_multi`** | `v0.1.11` | **+72.2%** short prefill; **`5,003–5,054 tok/s`** 32K cold prefill | `8K: 5,013`, `32K: 5,034`, `64K: 4,927`, `128K: 4,394`, `262K: 4,254 tok/s` cold. |
| **`MAX_VERIFY_K = 16` CUDA-graphed verify + hybrid DFlash2 + `--suffix` (SAM)** | `v0.1.11` | Structured decode `170.2 → 177.3 tok/s` | Extends verify graph for longer suffix matches. |
| **Exact FP32 GDN prefill (`launch_gdn_recurrent_bf16`)** | `v0.1.12` | 32K NLL **`0.6183 → 0.6153`** (`20.0/20.0` Fidelity) | Reverted FP16 Chunk-64 WY GDN prefill. |
| **Auto sequential PLE page-cache pre-warm** (`MADV_SEQUENTIAL` + `MADV_WILLNEED`, 8 threads) | `v0.1.12` | Cold 19.07 GiB PLE warm **`30.07 s → 5.46 s`** (`3.75 GB/s`) | Eliminated `3.6–19.1 ms/step` (`avg 7.62 ms/step`) random 4 KiB NVMe page faults in `compute_ple_embeddings_into`. Gated by `MemAvailable >= ple_bytes + 24 GiB` and `TORTOISE_PLE_WARM=0/1`. |

---

## 2. What Worked on Silicon (Shipped in `v0.1.13`)

These optimizations were verified bit-exact / `0` memcheck errors and delivered genuine speedups. They were originally evaluated as `v0.1.13` candidates and are now shipped in `v0.1.13`.

### A. Zero-Atomic Grouped MoE Down-Projection + Coalesced L2 Slot Reduction
- **Change:** Replaced `atomicAdd` contention + `cudaMemsetAsync` in `moe_nvfp4_down_grouped` with direct `[T*top_k, H]` FP32 writes into existing L2-resident `ws.moe_acc_f32` followed by `moe_reduce_slots_f32_to_bf16_kernel`.
- **Result:** `14.989 → 14.006 ms` (**`-0.98 ms/step`** microbench), `64` regs, `0` spills, `0` memcheck errors, `max_abs_diff = 0.000000` (bit-exact).

### B. 4-Warp/Row `hc_mix_down_silu_inject_fp8_kernel`
- **Change:** Raised occupancy from `5.4 → 21.7 warps/SM` (`grid=260, block=128`, `128 B` smem reduction).
- **Result:** `0.984 → 0.657 ms` (**`+49.8%`** across 80 calls at `M=6`), `31–58` regs, `0` spills, `0` memcheck errors, exact checksum `2.2040`.

### C. Fused In-Kernel GDN SSM Backup & Rollback (`B=1`)
- **Change:** Reused `launch_gdn_recurrent_bf16_io` to eliminate 60 `cudaMemcpy` calls (`240 MB` D2D traffic per verify+rollback step).
- **Combined A+B+C SparkModelBench 7-lane result (`v0.1.13` prototype):**
  - `decode/code`: `106.7 → 120.8 tok/s` (**+13.2%**, peak `125.8`)
  - `decode/prose`: `74.5 → 77.0 tok/s`
  - `decode/structured`: `177.3 → 185.6 tok/s`
  - `C4`: `128.1 → 155.2 tok/s` (**+27.1**)
  - `C8`: `175.0 → 202.4 tok/s` (**+27.4**)
  - `Fidelity`: **`20.0 / 20.0`**, `Needles`: **`24 / 24`**
  - *Note on SparkIndex (`64.6` vs `v0.1.8` `66.6`):* Quality scored `8/12` and `decode/code` passed `2/5` gates because Qwen4-35B-A3B's thinking chain hit the 8,192-token cap on both Go tasks and 3/5 code runs (confirmed via 3-way parity test as benign near-tie GEMM/GEMV rounding divergence, not numerical corruption).

### D. Zero-Copy GPU HMM/ATS PLE Gather (GB10 Unified Memory)
- **Change:** Direct GPU kernel reading page-warmed `mmap` PLE pointers inside the verify & decode CUDA Graphs (leveraging `cudaDevAttrPageableMemoryAccess = 1`; note `cudaHostRegisterReadOnly` is unsupported on GB10 ARM64 mmap, whereas direct hardware ATS/HMM access works natively).
- **Result:**
  - PLE gather latency: `842 µs` CPU → **`2.2 µs`** GPU (**380× faster**, zero extra RAM, zero H2D copy).
  - Selective A/B (1,024-tok Go prompt): `97.7 → 100.9 tok/s` (**+3.3%**, `-0.87 ms/step`), **100% bit-exact** across all 1,024 tokens (`369` DFlash2 + `8` SAM steps identical).

---

## 3. What Did NOT Work / Was Pruned

| # | Experiment | Silicon Measurement | Root Cause / Why Pruned |
| :--- | :--- | :--- | :--- |
| 1 | **`--dense-dtype outer12` / `nvfp4` dense projections** | `short_nll = 1.34945 (+0.0330)`, `32k_nll = 0.64255 (+0.0343)` | Broke `20.0 / 20.0` Fidelity. Keep `--dense-dtype fp8`. |
| 2 | **FP16 Chunk-64 WY GDN prefill** (`v0.1.11`) | Only `+50 tok/s` on 32K prefill; 32K NLL `0.6161 → 0.6183` | Negligible speedup for measurable NLL drift; reverted in `v0.1.12`. |
| 3 | **FP8 Tensor-Core tiled `HC_TILE=512` prefill** | Profiled: HC `578 → 464 ms`; **uninstrumented 32K prefill regressed `5,060 → 4,919 tok/s`** | 2,592 extra quantize kernel launches outweighed TC gain; instrumentation hid launch overhead. |
| 4 | **`launch_fp8_gemm_skinny_tc_nt` for `M = 2..8`** | `0.20×–0.80×` vs `launch_fp8_gemm_small_m_nt` on every shape | Tensor-Core setup/padding overhead dominates at skinny `M ≤ 8`. |
| 5 | **16-row `uint4` grouped MoE down WITH `atomicAdd` + 8 KB SMEM** | Flat in `nsys`: `5.889 → 5.842 ms` | L2 `atomicAdd` contention was the real bottleneck, not `uint2` vs `uint4` loads (solved only by removing atomics in §2A). |
| 6 | **Moving `tks[8]`/`toks[8]` to SMEM in `moe_nvfp4_gate_up_silu_grouped_kernel`** | Regressed `14.006 → 14.209 ms` | Cut local stack `128 → 64 B`, but raised registers `72 → 80` and added `__syncthreads()`. |
| 7 | **Quantizing DFlash2 body+head to NVFP4 and/or shrinking hot vocab `64K → 48K/32K`** | `FP8 64K`: **`98.4 tok/s`** (`df_avg 2.67`)<br>`FP8 32K`: `94.2` (`2.54`)<br>`NVFP4 48K`: `90.3` (`2.37`)<br>`NVFP4 64K`: `87.6` (`2.35`)<br>`NVFP4 32K`: `86.5` (`2.28`) | Saved `-1.4 ms/step` (`27.6 → 26.2 ms`), but dropped `df_avg` by `-12%`. DFlash2's 5-layer conv body + CandidateSelector are sensitive to 4-bit quantization, and code/Go tokens live in `[32K..64K]`. |
| 8 | **`sm_121a` `mma.sync...kind::mxf4nvf4.block_scale...m16n8k64` NVFP4×NVFP4 grouped MoE** | Uncoalesced: `19.470 ms` (`α = 4.0`).<br>Coalesced SMEM: **`14.006 → 11.345 ms`** microbench (`-2.66 ms/step`, `0` spills/memcheck), live **`26.68 → 25.55 ms/step`**, **but net `101.8 → 94.3 tok/s`** | Quantizing BF16 activations (`x` and post-SiLU `out_inter`) to 4-bit E2M1 added rounding noise that dropped `df_avg` (`2.67 → 2.42`).<br>**Lesson:** If revisiting small-M TC MoE, use **BF16-activation `mma.m16n8k16`** with in-register NVFP4 weight dequant instead of 4-bit activations. *(Also requires `-gencode arch=compute_121a,code=sm_121a` for `ptxas`.)* |
| 9 | **Apache-2.0 `DSpark-16` (`dspark16_v3_q3`, `gamma=16`) + `WideEngram-56` with linear verification** | Causal: `66.7–83.2` CODE.<br>Bidirectional + WideEngram-56: `df_avg 2.54 → 2.82`, `99.8 → 102.5` CODE, `105.7–115.0` JSON.<br>**Still behind `DFlash2 FP8 64K` (`106.2` CODE / `124.4` JSON, `df_avg 2.91`)** | `DSpark-16` is trained for **branching tree speculative verification (`M=12..16`)**, not a single linear verify chain. Without tree attention/verification, DFlash2 FP8 64K wins on both acceptance and throughput. |
| 10 | **Disabling DFlash2 adaptive trimming (`TORTOISE_DFLASH_TRIM_THRESH=0.0`)** | Regressed `code`: `115.1 → 87.1`, `prose`: `85.3 → 57.5 tok/s` | Always verifying full draft depth wastes verify compute on low-confidence tails. |

---

## 4. Benchmarking & Process Lessons

1. **Always benchmark the uninstrumented binary:** `TORTOISE_PROFILE_PREFILL=1` / sync timers can make launch-heavy changes look faster while regressing real wall-clock throughput (see §3 #3).
2. **Gate every decode optimization on both `ms/step` AND `df_avg`:** Lowering kernel latency at the cost of even slight activation noise (NVFP4 activations in MoE or NVFP4 DFlash2) can drop speculative acceptance enough to regress net `tok/s` (see §3 #7, #8).
3. **Sync `appliance.json` and save `server.log` BEFORE running SparkModelBench:** `run.py` embeds `appliance.json` metadata directly into `result.json` / `rigmark.json`. Always update `appliance.json` to match the exact commit/version and preserve the startup log before starting a benchmark run.
