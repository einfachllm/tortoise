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
| 11 | **Zero-Copy GPU HMM/ATS PLE Gather (`TORTOISE_PLE_GPU`)** | Selective A/B: gather `842 µs → 2.2 µs`, `97.7 → 100.9 tok/s` (+3.3%), bit-exact. Full A/B on same binary `0f053b1`: code `102.3` GPU vs `119.6` CPU, prose `67.3` vs `77.2`, C4 `142.5` vs `161.1`, C8 `176.8` vs `220.5` | Kernel was faster in isolation but regressed end-to-end decode/concurrency; CPU worker pool retained for `v0.1.13` (default removed). Also unvalidated for Flash-Next's non-prewarmed PLE table. |
| 12 | **Transposed SMEM `s_x[M][8][32]` + 4-reg streaming in `fp8_gemm_small_m_nt_kernel`** | `nsys` `B=1` code decode: `M=2`: `28.3 → 29.3 µs` (+3.5% slower), `M=4`: `29.1 → 30.7 µs` (+5.5% slower) | `x` (`4–16 KB`) already fits in L1/L2 cache; 8 `__syncthreads()` barriers per `K=2048` added more latency than L1 reads. Reverted. |
| 13 | **Uniform `--dense-dtype nvfp4 --hc-dtype nvfp4` (existing HC kernels)** | `nsys`: `nvfp4_gemm_small_m_nt<8,2>` was **-26% faster** (`20.9` vs `28.3 µs`), **but `hc_*_nvfp4_kernel<0>` was 1.7× slower** (`22.6` vs `12.9 µs` FP8 HC), netting only `79.5 → 83.7 tok/s` (+5.3%) | Slow dynamic-M `<0>` NVFP4 HC kernels wiped out most NVFP4 dense gains, and uniform NVFP4 breaks prefill NLL (§3 #1). Solved by **Dual-Resident `--dense-dtype dual` + `--hc-dtype fp8`** (§2E). |
| 14 | **`--lm-head-dtype fp8` vs `q2bf16` Quality A/B** | Both scored **9/12** RigMark Quality (`go-transfer-ledger` PASS; `go-worker-pool` missed only `gofmt`); `fp8` was slower and lost `json_fields` on `security-boundary` | Confirmed `q2bf16` LM-head is not hurting agent quality while staying faster than `fp8`. |
| 15 | **Extending `nvfp4_gemm_small_m_nt` from `M <= 5` to `M <= 8`** | `structured`: `195.2 → 135.8 tok/s` (-30.4%), `C4`: `173.6 → 167.7`, `C8`: `225.8 → 218.1` | At `M=6..8`, SIMT `nvfp4_gemm_small_m_nt` (`38.1 µs`) is slower than `cublaslt_gemm_nvfp4_nt` Tensor Cores (`20.6 µs`). Keep `M <= 5` crossover. |
| 16 | **Extending QSA sparse per-token loop from `T <= 8` to `T <= 16`** | Contributed to `structured` regression (`195.2 → 135.8 tok/s`) on `--suffix` `T=9..16` matches | Launching 4 kernels per token (`64` launches at `T=16`) is slower than the single fused kernel. Keep `T <= 8`. |
| 17 | **NVFP4 `hc_mix_up_streams_nvfp4_kernel` (static `M=1..8`)** | `nsys`: `13.8 / 19.8 / 24.6 µs` at `M=2/3/4` vs FP8 `13.4 / 16.4 / 18.3 µs` | `mix_up` weight is only `1 MB` (100% L2-resident on GB10), so FP4 dequant + SMEM bank conflicts make it compute-bound vs FP8. Keep FP8 `mix_up` inside `--hc-dtype dual`. |
| 18 | **`ld.global.cs.v4.u32` (L2 cache-bypass) on MoE experts** | `nsys`: `moe_nvfp4_gate_up` `118.3 → 125.7 µs` (+6.3%), `moe_nvfp4_down` `71.0 → 76.5 µs` (+7.7%) | Hot experts reuse the 24 MB L2 across consecutive verify steps; bypassing L2 hurts MoE. Reverted on MoE, kept on Dense + HC `mix_down` (§2F). |
| 19 | **Wide-M `cublaslt_gemm_fp8_nt` (removing `4*M < 3*K` guard at `M=8192`)** | 30K cold prefill regressed `5,099 → 5,025 tok/s` (`-1.4%`) | `sm_121` cuBLASLt FP8 does not support fused `OUTER_VEC` epilogue on wide `M=8192`, falling back to `scale_outer_bf16_kernel` (`268 MB` extra DRAM). Reverted. |
| 20 | **`mma.sync.aligned.m16n8k16` FP16 & Coalesced BF16 Grouped NVFP4 MoE (Option B)** | SIMT baseline: **`111.4`** `B=1` (`df_avg 2.90/4`), **`156.3`** `C4`, **`186.9`** `C8`.<br>FP16 MMA v1 (4w/blk, scalar byte loads): `89.3` `B=1` (`-19.8%`, `df_avg 2.48/4`).<br>BF16 MMA v2 (2w/blk, 32B-coalesced `uint2` + `__shfl_sync(4)`): `86.5` `B=1` (`-22.4%`, `df_avg 2.37/4`), `135.4` `C4` (`-13.4%`), `171.2` `C8` (`-8.4%`) | With 256 experts (`top_k=8`), average tokens per active expert is only `1.1–1.5` across `B=1..C8`; `m16n8k16` wastes `75–87.5%` of its `N=8` tile on zero padding while paying SMEM + `__syncthreads()` + weight-dequant overhead. Our existing `uint4` (512B/warp) coalesced SIMT grouped MoE with `count==1` fast path already saturates GB10's `273 GB/s` DRAM bandwidth. Reverted. |
| 21 | **Raising `LinearWeight::Dual` NVFP4 threshold `M <= 8` → `M <= 32` in `verify_batch_dflash`** | `C2`: `126.3 → 125.5`, `C4`: `146.0 → 142.1` (`-2.7%`), `C8`: `191.6 → 187.3` (`-2.2%`); `avg_accept` dropped `2.18/3 → 2.11/3` and `2.11/4 → 2.01/4` | At `M > 5`, `cublaslt_gemm_nvfp4_nt` quantizes BF16 activations to 4-bit NVFP4, adding activation noise that drops batched DFlash2 speculative acceptance more than the GEMM speedup. Keep `M <= 8` (`FP8` for `M > 8`). Reverted. |
| 22 | **MXFP8 on `HC_TILE=1024` (`mix_down` + `mix_up`) in `run_hc_pre_with_inject`** | 46K cold prefill regressed `5,426.0 → 5,169.3 tok/s` (`-4.7%`) | `HC_TILE=1024` (`hyper_norm` 16 MB + `act_fp8` 8 MB + `hc_mix_pre` 16 MB = 40 MB) spilled GB10's 24 MB L2 cache and quantized `8192`-wide `hyper_norm` 8× per HC block. Keep L2-resident `HC_TILE=512` BF16 for HC while using MXFP8 for dense projections (§2I). Reverted. |
| 23 | **Dynamic-SMEM Batched `Q2` LM-Head (`M = 12, 16, 24`)** | `M<=8` baseline: `C4 163.4`, **`C8 210.8`** (`9.72 s`).<br>`M<=16`: `C4 161.0`, `C8 203.5` (`-3.5%`).<br>`M<=24`: `C4 164.6`, `C8 195.6` (`-7.2%`) | At `M=12..16`, `48–64 KB` dynamic SMEM drops occupancy to 1 block/SM and SIMT 2-bit unpack × `M` FMAs becomes slower than cuBLAS BF16 Tensor Cores (`4.49 ms`). Keep `M <= 8` crossover. Reverted. |
| 24 | **Custom `sm_121a` `mma.m16n8k64.kind::mxf4nvf4` `128×128×64` Grouped NVFP4 MoE GEMM (Flash-Next 512 experts)** | Bit-exact (`max_abs_diff = 0.000000`).<br>16K Gate+Up: `12.86 ms/L` (`83.5 TFLOPS`) vs 4-stream `cuBLASLt` **`7.66 ms/L`** (`140.1 TFLOPS`).<br>16K Down: `7.37 ms/L` vs `cuBLASLt` **`6.25 ms/L`** (`85.9 TFLOPS`). | 4-stream `cuBLASLt` FP4 TC already runs at `140 TFLOPS` (`668 ms` total across 48 layers); the rest of the `1,494 ms` MoE prefill time is intermediate DRAM traffic (`eg_all` / `moe_ed_all`) + shared expert + router. Keep `cuBLASLt` + L2 expert-batching (§2N). |
| 25 | **`HC_TILE=256` and `TORTOISE_HC_MXFP8=1` on Flash-Next (`H=2560`)** | `HC_TILE=256`: 32K prefill regressed `3,246 → 3,068 tok/s`.<br>`HC_MXFP8=1` (`HC_TILE=512`): `3,254 tok/s` vs BF16 HC + L2 MoE **`3,309 tok/s`**. | `HC_TILE=256` doubled cuBLAS launches; `HC_MXFP8` added 3,072 quantize launches/16K chunk. Keep `HC_TILE=512` BF16 default (`TORTOISE_HC_MXFP8=1` available for A/B). |
| 26 | **Flash-Next `B=1` `TORTOISE_DFLASH_TRIM_THRESH=0.15` / `0.40`** | `0.25`: **`52.8–55.0 tok/s`**.<br>`0.40`: `50.1 tok/s`; `0.15`: `49.3 tok/s`. | `0.25` remains optimal for `B=1` adaptive DFlash2 on Flash-Next. |
| 27 | **In-loop L2 MoE `atomicAdd` scatter-reduce (`moe_scatter_add_batched_bf16_to_f32`, `l2_row_budget=2048`)** | Bit-exact (`short=1.45271`, `32K=0.61813`, `0` non-finite).<br>32K cold prefill regressed **`3,294 → 2,444 tok/s` (`-26%`)**. | Scattering FP32 `atomicAdd` into a 167 MB `moe_acc_f32` buffer (7× larger than GB10's 24 MB L2) causes ~20B uncoalesced DRAM RMW atomics across 48L, much slower than zero-atomic `moe_gather_reduce_bf16`. Reverted. |
| 28 | **`TORTOISE_HC_TILE=2048` + `TORTOISE_HC_MXFP8=1` on Flash-Next (`H=2560`)** | 32K cold prefill regressed **`3,294 → 3,227 tok/s` (`-2.0%`)**. | `HC_TILE=2048` (`hyper_norm` 42 MB) spills GB10's 24 MB L2 cache. Keep `HC_TILE=512` BF16 default. |
| 29 | **On-the-fly NVFP4 → 3.25-bpw Hadamard-32 Lloyd-Max MoE Decode** | `code`: `116.8 → 84.4 tok/s` (`14/15` gates), `prose`: `81.1 → 60.2`, `struct`: `149.5 → 84.6`; `df_avg` dropped **`~2.9 → 1.94/4`**. | Re-quantizing NVFP4→scalar 3-bit (`15.38 dB` SNR, no BF16 Hessian/LDLQ) adds ~3% weight error that drops DFlash2 acceptance by -33%, plus 32-reg LUT unpack overhead. Reverted. |
| 30 | **Register-Q TC Indexer (`8,448 B` SMEM, `0` spills) + Union-SMEM Bitonic Top-512 (`16,416 B` SMEM, `0` spills)** | `32K`: `6,167 → 6,143`, `64K`: `6,203 → 6,130`, `128K`: `6,162 → 6,125`, `262K`: **`6,089 → 6,102 tok/s`** (`-89 ms`); 32K NLL `0.62136 → 0.61865` (`0` nf). | Indexer + Top-512 is already `< 0.3%` of 262K prefill (`117 ms / 43 s`); SMEM bitonic sort barriers slightly slowed L2-resident `32K–128K`. Reverted. |

---

## 2D–2E. What Worked on Silicon (`v0.1.14` & Next)

### D. Official `encoding_qwen4.py` Tool-JSON & Reasoning-Trim Parity (Shipped in `v0.1.14`, PR #104)
- **Change:** Enabled `serde_json` `preserve_order`, added `format_json_python_style` matching Python's `json.dumps(..., ensure_ascii=False)` (`", "` / `": "` separators + preserved key order in `<tools>` and `<parameter>`), and trimmed outer whitespace on historical `reasoning_content` (`src/responses_api.rs`, `src/chat_completions.rs`).
- **Result:** Lifted RigMark Quality from **8/12 → 9/12** (`go-transfer-ledger` **PASS**; `go-worker-pool` reasoning dropped from `8,409` cap-exhaustion to `446` tokens across 9 steps, passing all code checks). Full 7-lane SparkModelBench `v0.1.14` (`eaa3688`): **`67.4`** composite (`+0.8` vs `v0.1.8` `66.6`, **#20** in `Qwen4-35B-A3B` `tp1-128gb`), **20.0/20.0** Fidelity (`0.92569` NLL, `24/24` needles), `122.1` code / `77.2` prose / `185.0` struct (`14/15` gates), `5,011` 32K prefill (`4.67M` 262K replay), `33.25 s` C4, `159.1` C4 / `211.5` C8 agg.

### E. Dual-Resident `--dense-dtype dual` (`LinearWeight::Dual { fp8, nvfp4 }`) + `--hc-dtype fp8` (Implemented, Ready for `v0.1.15`)
- **Change:** Stores both `Fp8Weight` (used for prefill `M > 8` and prompt-logprob NLL) and `Nvfp4Weight` (used for decode `M <= 8`, ~750 MiB extra RAM) for all 160 dense projections, paired with the fast 4-warp `--hc-dtype fp8` kernels.
- **Silicon A/B (`nsys` + 5-lane SparkModelBench verification vs `v0.1.14`):**
  - Single-prompt decode (`df_avg = 2.06/4` identical): `79.5 → 88.2 tok/s` (**+10.9%**)
  - RigMark Decode: **`126.7`** code (+3.8%) / **`81.9`** prose (+6.1%) / **`195.2`** structured (+5.5%, peak `198.4`) — **ALL `15/15` gates passed**!
  - RigMark Concurrency: **`109.0`** C1 (+6.0%) / **`111.1`** C2 (+9.0%) / **`173.6`** C4 (+9.1%) / **`225.8`** C8 (+6.8%) tok/s
  - Staggered C4: **`31.60 s`** median (best `30.73 s`, max visible gap **`0.55 s`** across all rounds vs `0.99 s` in `v0.1.14`, 4/4 full)
  - Fidelity: **`0.92527`** overall NLL (`1.32616` short / `0.61689` 32K, `0` non-finite) — **exact `20.0 / 20.0`!**
  - RigMark Quality: **`9/12`** (`go-worker-pool` **PASS** incl. `gofmt: true` in `65.7 s`; `python-expiry` `9.4 s`, `node-idempotency` `17.7 s`)
  - **Projected SparkIndex:** **~68.7** (`+1.3` vs `v0.1.14` `67.4`, **+2.1** vs `v0.1.8` `66.6` → **#18** in `Qwen4-35B-A3B` `tp1-128gb`).

### F. 4-Warp Static-`M` NVFP4 HC `mix_down` (`--hc-dtype dual`) + Selective `ld.global.cs.v4.u32` on Dense/HC
- **Change:** Upgraded `hc_mix_down_silu_inject_nvfp4_kernel` to 4 warps/row (`21.7` warps/SM) + static `M=1..8` + 16-reg reuse (`22.6 → 10.0 µs`, **-22.5% faster than FP8 HC** `12.9 µs`), paired with coalesced FP8 `mix_up` inside `--hc-dtype dual` (`M <= 8` decode, FP8 prefill `M > 8`). Added `ld.global.cs.v4.u32` streaming loads to `nvfp4_gemm_small_m_nt` (`20.9 → 19.6 µs`, **-6.2%**) and `hc_mix_down_silu_inject_nvfp4` (keeping `hc_mix_up_fp8` hotter in L2: `16.4 → 15.2 µs`, **-7.3%**).
- **Silicon Verification (`--dense-dtype dual --hc-dtype dual` vs `v0.1.14`):**
  - Single-prompt decode: `79.5 → 93.9 tok/s` (**+18.1%**)
  - RigMark Decode: **`131.2`** code (+7.5%, peak `138.0`) / **`82.9`** prose (+7.4%, peak `87.8`) / **`204.3`** structured (+10.4%, peak `207.6`)
  - RigMark Concurrency: **`117.1`** C2 (+14.9%) / **`170.0`** C4 (+6.9%) / **`218.6`** C8 (peak **`230.8`**)
  - Staggered C4: **`31.59 s`** median (best `31.21 s`, max gap **`0.55 s`** across all 4 rounds, 4/4 full)

### G. Fused `hc_inject + group_rmsnorm` (128-bit `uint4`, 1-pass `ws.hyper`) + 16K Prefill Chunks
- **Change:** Fused `launch_hc_inject_bf16` + `launch_group_rmsnorm_1pw_bf16` into `hc_inject_and_group_rmsnorm_1pw_h2048_bf16_kernel` (eliminating 79 full-tensor `ws.hyper` passes = `~10.6 GB` DRAM saved per 8K prefill + 79 fewer kernel launches/step in decode; 100% bit-exact) and raised `MAX_PREFILL_BATCH_TOKENS` to `16384`.
- **Silicon Verification (uninstrumented 30K cold prefill + 256-tok code decode):**
  - 30K cold prefill (`8192` chunks): `5,099 → 5,202 tok/s` (`-117 ms`, **+2.0%**)
  - 30K cold prefill (`16384` chunks): **`5,328 tok/s`** (`-252 ms` total, **+4.5%**)
  - Code decode (same prompt): `93.9 → 97.2 tok/s` (**+3.5%**, now **+22.3%** over `v0.1.14`'s `79.5 tok/s`)

### H. Persistent CUDA-Graphed Batched DFlash2 (`draft_batch` + `verify_batch_dflash`, `B = 2..8`)
- **Change:** `nsys` on `C4` showed `4,327` ungraphed kernel launches + `344` `cudaMemcpyAsync` calls per step (`~38%` of wall time). Added persistent CUDA-Graph capture for both `verify_batch_dflash` (`src/model.rs`, including GDN/PLE rollback backups + `d_batch_pos`) and `draft_batch` (`src/dflash2.rs`, using 8-slot `d_pos` / `d_ctx_len`), with canonical `active.sort_by_key(|a| a.slot_idx)` (`src/scheduler.rs`) and a 2-hit capture threshold so 1-step tail transitions don't waste capture time.
- **Silicon Verification (uninstrumented 2-round `C2` / `C4` / `C8`, 256 tok/req):**
  - **`C2`:** `112.1 / 116.3` → **`127.7 / 126.3 agg tok/s`** (**+8.6% to +13.9%**)
  - **`C4`:** `144.2 / 142.5` → **`157.7 / 155.9 agg tok/s`** (**+9.4%**)
  - **`C8`:** `181.0 / 187.3` → **`200.0 / 207.3 agg tok/s`** (**+10.5% to +10.7%**)

### I. Native Blackwell `sm_121` MXFP8 (`VEC32_UE8M0`) Dense Prefill + 16K Default Prefill Chunks
- **Change:** Microbenchmarking `[8192, 8192, 2048]` on GB10 `sm_121` showed `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` (MXFP8) runs at **`172.6 TFLOPS`** (`1.593 ms` vs `3.004 ms` BF16 = **1.89× faster**, zero `scale_outer_bf16` kernel, `0.22%` rel L2 error). Added 1-warp-per-32-block `quantize_bf16_to_mxfp8_swizzle_kernel` + `cublaslt_gemm_mxfp8_nt` (`cuda/kernels.cu`, `src/cuda.rs`, `src/safetensors.rs`) for `Fp8Weight` prefill (`M >= 32`) and raised default `--prefill-batch-tokens` to `16384` (`src/main.rs`).
- **Silicon Verification (uninstrumented 46K cold prefill + official SparkModelBench Fidelity NLL + Quality + Concurrency + Decode):**
  - `GDN_proj` (`T=8192`): `264.4 → 202.9 ms` (**-23.3%**); `QSA_proj`: `71.7 → 60.9 ms` (**-15.1%**)
  - 46K cold prefill (`8K` chunks): `5,099.4 → 5,311.9 tok/s` (**+4.2%**)
  - 46K cold prefill (`16K` chunks): **`5,426.0 tok/s`** (`8.558 s` vs `9.106 s`, **+6.4%**)
  - Official Fidelity NLL: `short = 1.33074` (`4.000/4.0`), `32k = 0.61772` (`4.000/4.0`), `overall = 0.92773`, `0` non-finite — **exact `8.0/8.0` NLL**, wall time `53.39 → 49.39 s` (**-7.5%**)
  - Official RigMark Quality: **`10/12`** (4/4 coding incl. both Go `gofmt: true`), Concurrency **`C2 132.9 / C8 236.7`** (peak `237.1`), Decode **`133.3 code / 83.5 prose`** (`15/15` gates)

### J. Re-enabled Chunk-64 WY GDN Prefill on 16K MXFP8 (`TORTOISE_GDN_CHUNKED=1`)
- **Change:** Wired `launch_gdn_chunked_wy_bf16` into `execute_forward_ops_segs` (`src/model.rs`) for non-rollback prefill segments `len >= 64`.
- **Silicon Verification:** 46K cold prefill `5,399.1 → 5,437.0 tok/s` (**+0.7%**) AND improved Fidelity NLL (`short 1.33074 → 1.32818`, `32k 0.61772 → 0.61649`, `overall 0.92773 → 0.92592`, exact **`8.0/8.0` NLL**).

### K. L2-Resident `TILE_CHUNKS=6` + 2-Level Exact FP32 Block-Triangular WY GDN + Vectorized `Ks`
- **Change:** Reduced `launch_gdn_chunked_wy_bf16` tile size from `24` (`56.6 MB` > 24 MB L2, causing `37.3 GB` DRAM spill) to **`6` (`14.2 MB` < 24 MB L2, 192 blocks = 4 blocks/SM)**; replaced the 126-barrier stride-64 bank-conflicted triangular inversion in `gdn_chunk_wy_prep_kernel` with an exact FP32 **2-level (`4×16×16 → 2×32×32 → 64×64`) block-triangular inversion** (5 barriers, padded `[64][65]` zero bank conflicts); vectorized `Ks` loads (`uint2`) in `gdn_chunk_inter_tc_kernel`.
- **Silicon Verification (uninstrumented 46K cold prefill + official SparkModelBench Fidelity + Staggered C4):**
  - `GDN_rec` (`T=16384`): `576.4 → 497.7 ms` from `TILE_CHUNKS=6` alone, then dropped further with 2-level block inversion + `uint2` `Ks`!
  - **46K Cold Prefill:** `5,437.0 → 5,847.4 tok/s` (`7.941 s` — **+7.5%** over `ee003f3`, **+14.7%** over `v0.1.15`'s `5,099 tok/s`!)
  - **Official Staggered C4:** `31.54 s` (`v0.1.15`) → **`28.01 s` median** (best **`27.75 s`**, **-3.53 s / -11.2%**, max visible gap **`0.48–0.49 s`** across all 4 rounds, 4/4 full!)
  - **Official Fidelity NLL:** `short = 1.32757` (`4.000/4.0`), `32k = 0.61891` (`4.000/4.0`), `overall = 0.92703`, `0` non-finite, wall **`48.98 s`** — **exact `8.0/8.0` NLL!**

### L. Tensor-Core Prefill Indexer Scoring + 48-Tile Batches (`qsa_idx_score_prefill_tiles_tc_kernel`)
- **Change:** Replaced the SIMT FP32 indexer scorer (4 FMAs + a 5-step warp-shuffle reduction per (block, group, head)) with BF16 `mma.m16n8k16`: the 4-token-averaged index queries are split into BF16 hi + lo parts (two MMAs into one FP32 accumulator), FP8 E4M3 keys are exact in BF16, and the K dimension is permuted so each lane does 2× `uint4` key loads and one conflict-free 64-bit LDS per k-step. Each CTA scores 4 tiles per key fragment; launches now cover 48 tiles instead of 8 (`ws.idx_scores` grows to `[48, idx_max_blocks]`, ~13 MB at 270K ctx), so `qsa_idx_topk512_kernel` fills the GPU. Grid width tuned to 8 (≈2 CTAs/SM). Old path: `TORTOISE_IDX_SIMT=1`.
- **Microbench** (16K chunk at `start_pos = 245,760`): score + top-k `131.0 → 11.7 ms` per QSA layer (score alone `116.8 → 8.5 ms`, **~11×**); scores within `3.6e-6` abs / `2.5e-4` rel of the FP32 kernel; top-512 selections differ in **1 / 524,288** blocks (near-tie).

### M. GPU-Side Prefill MoE Routing (`launch_moe_route_build`)
- **Change:** The `t > 64` MoE path no longer downloads `T × top_k` expert ids, counting-sorts on the CPU and uploads `moe_tok_idx` / `moe_inv_row` with blocking copies (512 KB down + 1 MB up per layer at 16K). Three tiny kernels (per-chunk histogram, scan, stable warp-ranked scatter via `__match_any_sync`) build the same arrays on the GPU in **35 µs**; only the per-expert counts (1 KB) come back for the cuBLASLt launch plan. Output is **bit-identical** to the CPU sort (32/32 randomized cases, incl. skewed routing and `top_k = 10` / 512 experts). SSD-tiered experts keep the CPU path (they need host ids for slot remap). Old path: `TORTOISE_MOE_CPU_ROUTE=1`.

**L + M silicon A/B** (same binary, fresh server per config, server-reported prefill compute, cold prompts, 2 runs each; baseline = `TORTOISE_IDX_SIMT=1 TORTOISE_MOE_CPU_ROUTE=1`):

| Prompt | Baseline | L only | M only | L + M |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 5,430–5,788 tok/s | 5,988–6,006 | 5,853–5,861 | **6,020–6,027** (+8%) |
| 128K | 4,763–5,103 tok/s | 5,969–5,976 | 5,387–5,391 | **5,991–5,993** (+20%) |
| 262K | 4,828–4,853 tok/s (54.2 s) | 5,916–5,935 | 4,834–4,853 | **5,937–5,958** (44.1 s, +23%) |

- Prefill throughput is now flat (~6,000 tok/s) from 32K to 262K. Almost all of the gain is L; M is within noise once L is in (its value is removing the host sort and being the prerequisite for a single-launch grouped MoE GEMM).
- **Fidelity** (SparkModelBench `fidelity.py`): short NLL `1.32757` (identical), 32K NLL `0.618171 → 0.617955`, `0` non-finite. `--selftest-prefill` output identical to the old paths.
- **Benchmark hygiene:** a concurrent `hf download` or a large `cp` of model files evicts the 19 GiB PLE page cache and makes runs 20–100% slower; on the same build, back-to-back 262K runs drifted from 54 s to 110 s. Benchmark on a quiet machine with a fresh server.

### N. Flash-Next (`qwen4_exp`, 512 Experts) Decode & Prefill Tuning
- **Profiled 16K prefill breakdown (Flash-Next `H=2560`, 48L):** `4,857 ms` = `MoE 1,494 ms (31%)` + `HC 1,191 ms (25%)` + `GDN_proj 768 ms (16%)` + `GDN_rec 713 ms (15%)` + `QSA_attn 451 ms (9%)` + `QSA_proj 239 ms (5%)`. `PLE_GATHER` = `1.0–2.3 ms/step` (`B=1`), `3.1–4.6 ms/step` (`C4`), `15–47 ms` per 16K prefill chunk.
- **Changes shipped:**
  1. **512-expert batched DFlash2 `blk_sz = (8 / b).max(2)` (`src/scheduler.rs`):** For `B=4`, `blk_sz=2` (`T=8`) keeps all 48 layers inside the `M <= 8` NVFP4 Dual Dense + NVFP4 HC + Q2 LM-Head fast path and halves unique MoE expert reads (`~75` vs `~138` experts/layer). Lifted `C4` wall throughput **`71.67 → 80.70–83.27 agg tok/s` (+12.6% to +16.2%, steady-state ~85–90 tok/s)**.
  2. **L2-resident MoE prefill expert-batching (`TORTOISE_MOE_L2_ROWS=6144` for 512-expert `t >= 2048`):** Runs `gather -> GateUp -> SiLU+Quant -> Down` in ~15 MB L2-resident groups instead of spilling `419 MB` `eg_all` to DRAM, plus fused `hc_mix_streams_and_inject_bf16_kernel<2048|2560>`. Lifted 36K cold prefill **`3,175 → 3,287 tok/s` wall (`3,246 → 3,309 tok/s` compute, +3.5% wall)**.
  3. **Removed accidental `ldcs_u4` (L2-bypass) on MoE decode kernels** (`moe_nvfp4_gate_up_silu_grouped_kernel`, `moe_nvfp4_down_grouped_noatomic_4lane_kernel`) and added batched DFlash2 PLE anchor prefaulting (`src/scheduler.rs`).
  4. **Flash-Next `v0.1.17` chat template + tiered 8-slot KV (`4×270,336 + 4×32,768`) + memory-aware prefix cache cap (`c719389`):** Implemented exact `Qwen3.8-Flash-Next` `chat_template.jinja` (`reasoning_effort` instructions + `<tool_response>` user turns), lifting `decode/code` from `0/5` @ `55.5 tok/s` to **`5/5` @ `74.7–76.3 tok/s`**, eliminated 262K prefill OOM via dynamic `/proc/meminfo` `prefix_cache_cap` + pre-snapshot LRU eviction, and added tiered 8-slot KV (`C8`: `89.0 → 118.9 tok/s`, TTFT `6.03s → 0.90s`). Official 7-lane SparkModelBench (`PR #109`): **`69.2` composite (#4/10 unique engines in `tp1-128gb`)**, `18.8/20` Fidelity (`1.4528` short, `0.6197` 32K NLL, `23/24` needles), `9/12` Quality (`10/12` in run 1).
  5. **`M <= 32` Dual NVFP4 + Chunked Fused HC + `blk_sz=4` (`e11eca9`):** Extended `LinearWeight::Dual` NVFP4 TC to `M <= 32` (`TORTOISE_DUAL_NVFP4_MAX_M`) and tiled `H=2560` Dual HC for `T <= 32` in L2-resident chunks of `<= 8`, enabling `blk_sz=4` for `B=2..8` on Flash-Next (`avg_accept 2.98–3.32/4`). Lifted **`C4` `88.2 → 97.4 tok/s` (+10.4%, peak `97.9`)** and **`C8` `118.9 → 128.0 tok/s` (+7.7%, peak `133.0`)**; passed `13/13` `B=1/4/8` code-execution checks.
  6. **Fused BF16 Tensor-Core HC `mix_up` + stream reduction (`hc_mix_up_streams_tc_bf16_kernel`, `TORTOISE_HC_FUSE_UP=1`):** Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`64×64` CTA tile, loads `hc_mid` into SMEM once across all 4 streams) and fuses `sigmoid(mix_pre) * hyper_norm` in FP32 registers — eliminating the `[T, 4*H]` `hc_mix_pre` buffer (`~64 GB` DRAM R/W per 16K prefill). Lifted 32K cold prefill **`3,294 → 3,334–3,365 tok/s`** (`9.95 s → 9.74 s`, **+2.2%**) while *improving* Fidelity NLL (`short 1.45280 → 1.45031`, `32K 0.61971 → 0.61864`, `0` non-finite).
  7. **1-Pass NVFP4 TC HC (`T = 9..64`) + Batched DFlash2 Ingest (`ingest_context_batch`) + CUDA-Graphed Batched Rollback (`rollback_batch_dflash`) + Per-Slot Varlen Adaptive Verify (`B = 3..4, blk_sz = 6`):** `nsys` on `C8` (`blk_sz=4, T=32`) showed chunked `<= 8` HC re-reading `mix_down`/`mix_up` 4× (`~21 ms/step`), sequential `ingest_context_ptr` reading DFlash2 `fc` + `k/v_proj` 8× (`3.7 ms/step`), and ~864 ungraphed per-slot rollback launches + 288 `conv_state` restore memcpys (`6.5 ms/step`). Switching `t > 8` to 1-pass NVFP4 TC HC, batching DFlash2 ingest across all `B` slots, moving rollback into a single persistent CUDA Graph (with GPU-side `d_n_accept` early-exit), and enabling per-slot variable-length adaptive trimming (`d_row`/`d_len`/`d_active_t`, zero dummy MoE experts) for `B = 3..4` (`max_blk = 6`) lifted official SparkModelBench concurrency from **`69.8 C2 / 100.7 C4 / 128.3 C8` → `72.8 C2 (+4.3%) / 112.6 C4 (+11.8%, peak 114.7) / 148.2 C8 (+15.5%, peak 148.4, 20.4 tok/s/stream)`**. *(Pruned: FP8 LM-head for `M > 16` regressed `C8` `148.2 → 143.9` due to `scale_outer_f32` overhead on 248K vocab + 635 MB VRAM; `blk_sz=3` scored `128.4`, fixed `blk_sz=6` scored `138.3–143.8`.)*

### O. 4-bit NF4 PLE Engram (`--ple-dtype nf4`, Default) + Opt-In Hadamard 4-bit Lloyd-Max QSA KV (`--kv-dtype q4`)
- **Change:**
  1. **4-bit NF4 PLE Engram (`src/arch/qwen4.rs`, default):** Quantizes the 128 FP8 PLE n-gram shards once into `<model_dir>/ple_ngram_nf4.bin` (`66 B/row` = `bf16` per-row absmax scale + `64 B` packed NF4 nibbles, `20.34 dB` SNR on `shard_0`, `9.83 GiB` vs `19.07 GiB` FP8 = **`-9.24 GiB`** on `Qwen4-35B-A3B`). Built in `17.9 s` once, then zero-copy mmap'd.
  2. **Hadamard-Rotated 4-bit Lloyd-Max QSA KV (`cuda/kernels.cu`, `src/arch/qwen4.rs`, opt-in `--kv-dtype q4`):** Applies a 256-point warp-register randomized Walsh-Hadamard transform (FWHT + Rademacher signs) to `Q`, `K`, and `V`, quantizes rotated `K`/`V` with the 16-level Lloyd-Max $\mathcal{N}(0,1)$ codebook + per-head RMS scale (`128 B/head` vs `256 B` FP8 = **`-50%` KV VRAM** and `-50%` prefix-cache snapshot KV), and applies one inverse FWHT at the attention merge/output (zero inverse FWHTs in the inner KV loop).
- **4-Way Silicon A/B (`Qwen4-35B-A3B-NVFP4`, `4×270K` slots, GB10 `sm_121`):**
  - **Baseline (`FP8 PLE + FP8 KV`):** `VmRSS = 41.63 GiB`, `MemAvail Δ = 43.43 GiB`, `short = 1.33040`, `32K = 0.61848`, `overall = 0.92802`, `0` non-finite, `101.0 tok/s` `B=1`.
  - **`PLE NF4` only (new default):** **`VmRSS = 32.39 GiB (-9.24 GiB)`**, `short = 1.32894`, `32K = 0.61929`, **`overall = 0.92783 (-0.00019)`**, `0` non-finite.
  - **`KV Q4` only:** **`MemAvail Δ = 38.20 GiB (-5.23 GiB)`**, `short = 1.32812`, `32K = 0.62246`, **`overall = 0.92927 (+0.00125)`**, `0` non-finite.
  - **Full 7-lane SparkModelBench (`PLE NF4 + KV Q4`, `8×270K`):** **`24 / 24` Needles** (`302.4 s`), **`5,926 tok/s`** 262K cold / **`5.58M tok/s`** 262K warm replay, **`29.78 s`** staggered C4, **`227.9 tok/s`** C8, `47 GiB` used (`73 GiB` free), **but** RigMark Quality dropped `10/12 → 8/12` (`node-idempotency`, `security-boundary`) and `decode/code` dropped `125.3 → 104.7 tok/s` (`C2/C4` `-8%` to `-11%`) due to slight Q4 attention noise reducing DFlash2 acceptance.
  - **Decision:** Keep **`--ple-dtype nf4` as default** (lossless NLL, `-9.24 GiB` RAM, no speed/quality cost) and keep **`--kv-dtype fp8` as default** (preserving `10/12` Quality and peak decode speed), with **`--kv-dtype q4`** available as an opt-in flag for `1M` context (`~5.5 GiB`/slot) or full `8×270K` slots on `Flash-Next`.

### P. Mistral 5 / NemoChonk-Nano-95B-A7B-Preview Bring-Up & Optimization Log
- **Architecture (`src/arch/nemochonk.rs`, `src/tekken.rs`, `cuda/nemochonk.cu`, `src/nemochonk_api.rs`):** 95.2B total / 6.7B active hybrid (`72` sublayers: `32` Rank-3 Householder GDP + `8` NoPE Sparse MQA DSA `16Q/1KV` + `4` Dense Clamped Squared-ReLU FFN + `28` Shortcut Latent MXFP4 MoE `512E/top-10/latent-768` + 3-stream Wide Residual + native MTP-3 + Tekken v15 `262,144` vocab).
- **Step 0 — First Live Bring-Up Baseline (`BF16` dense/GDP/DSA/shared/LM-head + scalar `MXFP4` MoE, no CUDA graph, no MTP-3):**
  - Load time: `~30–46 s` (`63.4 GB` weights + MTP-3).
  - Correctness: `--selftest-prefill` PASSED with exact coherent greedy output (`"The capital of France is"` → `" Paris. It is the largest city in France and one of the most visited cities in the world..."`).
  - Speed (GB10 `sm_121`, `B=1`): **`17.4 tok/s`** (`57.5 ms/tok`, `32` tokens in `1.84 s`).
  - Active DRAM traffic budget (`B=1`, `273 GB/s` GB10): `~9.29 GB/tok` (`3.95 GB` BF16 GDP + `1.61 GB` BF16 LM-head + `1.41 GB` BF16 shared experts + `0.94 GB` MXFP4 routed experts + `0.60 GB` BF16 dense FFN + `0.43 GB` BF16 DSA + `0.35 GB` BF16 routed projections).
- **Step 1 — Vectorized `uint4` (128-bit) + Hardware `__nv_cvt_fp4x2_to_halfraw2` MXFP4 MoE (`cuda/nemochonk.cu`):**
  - Replaced scalar byte loads in `nemo_mxfp4_moe_w1_relu2_kernel` and `nemo_mxfp4_moe_w2_accum_kernel` with 1-lane-per-32-element-block `uint4` loads + hardware FP4x2 unpack (`0` spills).
  - Result: **`17.4 → 20.1 tok/s` (`+15.5%`, `57.5 → 49.7 ms/tok`)**, prefill `0.34 s → 0.29 s`, bit-identical 32-token greedy output.
- **Steps 2 & 3 — Lossless `Q2/BF16` Rescore LM-Head + `FP8` Dense/GDP/DSA/Shared/Routed Projections (`src/arch/nemochonk.rs`):**
  - Switched `output.weight` (`[262144, 3072]`) to `LinearDtype::Q2Bf16` (`1.61 GB` → `~0.1 GB` active) and all large BF16 linear projections (GDP `wq/wk/wv/wo/wo_gate`, DSA `wq/wk/wv/wo/idx_wq_b`, Dense FFN `w1/w2`, Shared `w1/w2`, Routed `down/up`) to `LinearDtype::Fp8` (keeping `w_decay`, `w_beta`, `gate`, `idx_wk`, `idx_weights_proj` in BF16).
  - Result: **`20.1 → 27.6 tok/s` (`+37.3%` step, `+58.6%` cumulative vs baseline; `49.7 → 36.2 ms/tok`)**, prefill `0.29 s → 0.07 s` (**`4.9×`** vs baseline), **100% bit-identical** 32-token greedy output.
- **Step 4 (Pruned) — Dual `NVFP4/FP8` on GDP/DSA/Dense/Shared (`src/arch/nemochonk.rs`):**
  - Speed rose **`27.6 → 31.9 tok/s` (`+15.6%`)**, **but** 4-bit NVFP4 on the 32 BF16-trained GDP linear-attention layers degraded greedy output into repetition (`"Paris. The capital of France is Paris. Paris is..."`). **Reverted** to `LinearDtype::Fp8` (100% bit-identical to BF16).
- **Step 5 (Kept) — Zero-Barrier 1-Warp-Per-Head `uint4` DSA MQA Attention (`cuda/nemochonk.cu`):**
  - Rewrote `nemo_dsa_mqa_attn_bf16_kernel` so 1 warp (`32` lanes × `8` elements = `256` head_dim) holds `Q`/`O` in registers with 128-bit `uint4` KV loads and **zero `__syncthreads()`** in the 2048-key loop (`0` spills).
- **Step 6 — Native Zero-Rollback MTP-3 Speculative Decoding (`src/arch/nemochonk.rs`, `src/nemochonk_api.rs`, `cuda/nemochonk.cu`):**
  - Added native `mtp_layers.0` drafting (`draft_mtp_k`) + `forward_verify_batch` + per-step GDP SSM & Conv1D state history snapshots (`gdp_ssm_hist`, `gdp_conv_*_hist`) so rejected draft tokens restore in `~0.6 ms` with **zero replay** (100% bit-identical greedy output).
  - Initial `MTP-3` (`T=4`) with naive rollback was `17.4 tok/s`; zero-rollback jumped to `23.1 tok/s` (`mtp_avg = 2.13`), still bottlenecked by `47.5 ms/step` spent in the LM-head (discovered via `NEMO_PROFILE=1`!).
- **Step 7 (Kept — Huge Win) — Native `K=3072` Q2/BF16 Rescore LM-Head + Batched `M=4` Verify (`cuda/kernels.cu`, `src/cuda.rs`, `src/arch/nemochonk.rs`):**
  - `NEMO_PROFILE=1` revealed `LinearWeight::Q2Bf16` only dispatched `K=2048` and `K=2560`, silently falling back to full BF16 cuBLAS (`6.75 ms`/call) on NemoChonk's `K=3072`!
  - Added `q2_lmhead_screen_k3072_kernel<1..4>` (6 coalesced 128B warp loads/row, zero idle lanes) + `bf16_lmhead_rescore_k2048_kernel<M, 3072, 0>` (always rescoring Tekken v15 control tokens `0..40` in exact BF16) + batched `forward_verify_batch` into a single `M=4` LM-head + `launch_argmax_batched_f32` call.
  - Result (`lm`: `6.75 → 1.16 ms`, `draft`: `22.7 → 5.77 ms`, 100% bit-identical):
    - **`T=1` (`NEMO_NO_MTP=1`):** **`27.6 → 34.1 tok/s`** (`+23.6%`, `29.3 ms/tok`).
    - **`MTP-3` (`T=4`):** **`23.1 → 40.7 tok/s`** (`+76.2%`, `2.34×` vs Step 0 baseline).
- **Step 8 (Mixed — Kept SMEM GDP, Pruned Grouped MXFP4 MoE) (`cuda/nemochonk.cu`):**
  - **Kept — 48-CTA SMEM-Resident Rank-3 Householder GDP (`nemo_gdp_recurrent_smem_d128v64_kernel`):** `Grid=(H=24, 2)` (48 CTAs = 100% GB10 SMs), 1 warp/CTA, `s_S[128][32]` (`16.9 KB` SMEM, `28` regs, `0` spills, `0` `__syncthreads()`), loading/storing SSM state **once** per chunk instead of 15×. Cut `gdp_rec` nearly in half (**`5.55 → 2.96 ms`** at `T=4`).
  - **Pruned — On-the-Fly Grouped MXFP4 MoE (`w1/w2_grouped_t4`):** With `512` experts and `top_k=10`, 4 tokens share too few experts to offset `atomicAdd` + register pressure (`24.6 ms` vs `21.2 ms` lean non-grouped). Reverted MoE dispatch to lean non-grouped `w1_relu2`/`w2_accum`.
- **Step 9 (Kept) — MTP KV Prompt Prefill + SSE Streaming MTP (`src/arch/nemochonk.rs`, `src/nemochonk_api.rs`):**
  - Added `prefill_mtp_kv_from_streams` (populates `cache.mtp_k`/`mtp_v` during prompt prefill using only 3 tiny projections — zero attention/MoE, `<0.2 ms`/chunk — so `mtp_layers.0` attends to the full prompt history instead of starting blind) and wired zero-rollback MTP directly into the SSE streaming endpoint (`/v1/chat/completions` `stream: true`).
  - Result (GB10 `sm_121`, 32-token selftest, **100% bit-identical**):
    - **`NEMO_MTP_K=3`:** **`45.9 tok/s`** (`mtp_avg = 2.29 tok/step`, `0.70 s` — **`2.64×`** vs Step 0 baseline).
    - **`NEMO_MTP_K=2`:** **`49.4 tok/s`** (`mtp_avg = 2.13 tok/step`, `0.65 s` — **`2.84×`** vs Step 0 baseline).
  - **Private RigMark `decode` Lane (`B=1`, `NEMO_MTP_K=3`, BF16 KV cache, `reasoning_effort=low`, 5 runs each, up to 6,785 tokens/run):**
    - **`15 / 15` basic output gates PASSED**
    - **Prose:** **`37.6 tok/s`** (`34.4–38.7 tok/s`)
    - **Code:** **`41.4 tok/s`** (`40.7–46.1 tok/s`, across 4,522–6,785 tokens — **`>2.0×`** faster than pre-optimization `20.4 tok/s`)
    - **Structured JSON:** **`68.7 tok/s`** (`66.4–69.6 tok/s`)
- **Step 10 (Kept — Huge Prefill Win) — L2-Resident cuBLAS BF16 Tensor Core Prefill MoE (`cuda/nemochonk.cu`, `src/arch/nemochonk.rs`):**
  - Baseline `1,024`-token prefill (`T=256` chunks) profiled at **`210.8 tok/s`** (`4.86 s`), with **`moe_rt = 994 ms / 1,140 ms` (`87.2%`)** spent in scalar MXFP4 GEMVs.
  - Added single-block GPU expert bucketing (`nemo_moe_bucket_experts_kernel`, `18` regs, `0` spills) + coalesced MXFP4→BF16 dequantizer (`nemo_dequant_mxfp4_to_bf16_kernel`) into GB10's `24 MiB` L2 cache (`6.0 MiB` per active expert `w1`/`w2`) + cuBLAS BF16 Tensor Core GEMM (`100+ TFLOPS`) for `t >= 16` (pruned a scalar `M_tile=8` batched MXFP4 kernel that hit a `4,994 ms` scalar FMA compute wall).
  - Result: **`210.8 → 723.3 tok/s`** cold 1K (`3.43×`), **`828.1 tok/s`** cold 2K (`3.93×`), `moe_rt` cut `7.6×` (`4,994 → 657 ms`).
- **Step 11 (Pruned) — 8-Warp SMEM `w1`/`w2` & `Dual` NVFP4/FP8 on Dense FFN + Shared Experts:**
  - 8-warp SMEM `w1`/`w2` slightly regressed `MTP-3` (`45.9 → 44.0 tok/s`) by halving `w2` grid blocks — reverted to lean 4-warp `w1`/`w2`.
  - `Dual` NVFP4/FP8 on BF16-trained `DenseFfn` + `Shared` experts (`-1.95 ms/step`) sat on the argmax boundary and triggered repetition on 4-warp `w2` — reverted permanently to exact `FP8` for all BF16-trained weights.
- **Step 12 (Kept — Huge Win) — 2-Warp Register-Resident `rS[64]` Rank-3 Householder GDP (`cuda/nemochonk.cu`):**
  - Replaced `s_S[128][32]` SMEM state with **2 warps/CTA × 48 CTAs** holding `rS[64]` directly in registers (`95` regs, `0 B` stack, `0` spills, `784 B` SMEM — zero SMEM traffic for the SSM state).
  - Result (100% bit-identical): **`gdp_rec` cut `3.0×` on prefill** (`458 → 152.5 ms` at `T=1024`) and **`2.1×` on decode** (`2.97 → 1.38 ms` at `T=4`), pushing 2K cold prefill to **`1,074 tok/s`** and `MTP-3` decode to **`47.5 tok/s`**.
- **Step 13 (Kept) — Fused GDP `w_qkvz` (`[wq; wk; wv; wo_gate]`) + `max_t = 2048` Prefill Chunks (`src/safetensors.rs`, `src/arch/nemochonk.rs`, `cuda/nemochonk.cu`, `src/main.rs`):**
  - Concatenated `wq`, `wk`, `wv`, `wo_gate` at load time into a single `[18432, 3072]` `Fp8Weight` across all 32 GDP layers (`-96` launches/step, `gdp_lin` `11.2 → 10.47 ms`), shrunk `moe_mid` to `16` tokens (`1.3 MB`), and bumped prefill chunks to `max_t = 2048`.
  - Result (GB10 `sm_121`, **100% bit-identical**):
    - **4,096-token cold prefill:** **`1,371.6 tok/s`** (`2.986 s`, steady-state chunk 2 **`1,520 tok/s` = `7.21×` vs `210.8 tok/s` baseline**!).
    - **32,768-token cold prefill:** **`1,337.6 tok/s`** (`24.497 s` — **`6.35×` vs `210.8 tok/s` baseline**!).
    - **32-token `MTP-3` decode:** **`48.3 tok/s`** (`0.66 s`, `2.78×` vs Step 0 baseline `17.4 tok/s`).
    - **32-token `MTP-2` decode (`NEMO_MTP_K=2`):** **`55.3 tok/s`** (`0.58 s`, `3.18×` vs Step 0 baseline).
  - **Updated Private RigMark `decode` Lane (`B=1`, `NEMO_MTP_K=3`, BF16 KV cache, `reasoning_effort=low`, 5 runs each):**
    - **`15 / 15` basic output gates PASSED**
    - **TTFT:** **`0.509–0.590 s`** (down from `1.95–2.34 s` = **`3.5–3.9×` faster TTFT**!)
    - **Code:** **`43.0 tok/s`** (`42.4–44.4 tok/s`, up from `41.4 tok/s`, `4,000–5,684` tokens/run)
    - **Prose:** **`35.2 tok/s`** (`33.8–39.9 tok/s`)
    - **Structured JSON:** **`63.7 tok/s`** (`62.8–64.5 tok/s`)
- **Step 14 (Kept — Huge Concurrency Win) — True `B=1..8` Continuous Batching + MoE-Aware Dynamic MTP (`cuda/nemochonk.cu`, `src/arch/nemochonk.rs`, `src/nemochonk_api.rs`):**
  - Replaced single-request time-slicing with a dedicated GPU continuous-batching scheduler (`spawn_nemo_scheduler`) + 4 zero-spill batched per-slot state CUDA kernels (`conv1d_silu_batched`, 2-warp register-resident `gdp_recurrent_batched`, `kv_write_batched`, zero-barrier `dsa_mqa_attn_batched`) + `forward_batched_slots` & `draft_mtp_batched`.
  - **Key 512-expert MXFP4 MoE scaling discovery on GB10:** At `B=1`, dense/GDP weights dominate so `MTP-3` wins (`56.4 tok/s`). At `B=4` with `MTP-3`, `T=16` reads `15 GB/step` of MXFP4 experts (`~55%` rejected), capping `C4` at `68.5–71.2 tok/s`. Switching to **MoE-aware dynamic MTP** (`B=1 → MTP-3`, `B=2 → MTP-1`, `B>=3 → MTP-0`) jumped `C4` to **`79.7 tok/s`** wall (`~86 tok/s` pure decode) and `C8` to **`101.9 tok/s`** wall (`~115 tok/s` pure decode), with **100% bit-exact parity** across all 8 concurrent streams!
- **Step 15 (Kept) — Exact Prompt Logprobs (`/v1/completions` `echo: true` + `logprobs: 1`), Native Tekken v15 OpenAI Tool-Calling, & 128K DSA Indexer (`430a251`, `0238c5e`):**
  - Added exact BF16 LM-head prompt logprobs (`eval_prompt_logprobs` via `linear_weight_full_nt` + `launch_logprob_targets_f32`), full Tekken v15 tool-calling (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[CALL_ID]`, `[ARGS]`, `[TOOL_RESULTS]`) in `src/tekken.rs` + streaming & non-streaming `tool_calls` parsing in `src/nemochonk_api.rs`, and bumped `ws.idx_scores_cap` to `135,168` in `src/arch/nemochonk.rs`.
  - **Private SparkModelBench `fidelity` + `needles` + `quality` (`1× DGX Spark`, `NEMO_MTP_K=3`, BF16 KV cache, `140K` context, `runs/private-nemochonk-fnq-128k`):**
    - **Fidelity (NLL, `87.2 s`, `0` non-finite across `52,384` tokens):** Short `mean_nll = 1.4535` (`ppl = 4.28`) · **Long 32K `mean_nll = 0.6476`** (`ppl = 1.91`, `38.2 s`) · **Overall `mean_nll = 0.9970`** (`ppl = 2.71`).
    - **Needles (`414.1 s`):** **`18 / 18` (`100%`) PASSED** — `16K: 6/6`, `32K: 6/6`, `64K: 6/6` (`128K` skipped only because `context_limit: 131072` didn't leave output reserve).
    - **Quality (12 agentic tool-calling tasks):** **`10 / 12` PASSED** (`passed: true`, up from `2/12` before Tekken v15 tool-calling): 8 finished cleanly (`python-expiry`, `node-idempotency`, `stock-transfer`, `ticket-routing`, `evidence-revisions`, `multilingual-evidence`, `long-context-retrieval`, `security-boundary`), 2 Go tasks (`go-worker-pool`, `go-transfer-ledger`) passed all 4 code/test/gofmt checks before hitting the 300s wrap-up timeout, and 2 failed (`payment-recovery` passed all 4 ledger checks but emitted no final reply; `statement-redact` failed hidden tests).
- **Step 16 (Kept — `v0.1.22`) — `MTP=2` Default + Zero-Idle-Lane SMEM MXFP4 MoE Decode + Tensor-Core DSA Indexer + 16-Warp Shared-KV MQA DSA + 4-Warp `rS[32]` GDP + Exact MXFP4→MXFP8 Tensor-Core Prefill MoE + 1-Launch GPU Restore (`cuda/nemochonk.cu`, `src/arch/nemochonk.rs`, `src/cuda.rs`, `src/nemochonk_api.rs`):**
  - **`MTP=2` default:** A/B test on 300-token prose/code/JSON showed `MTP=2` beats `MTP=3` by `+3.4%` to `+10.4%` (`38.0` vs `35.4` prose, `39.8` vs `38.5` code, `43.4` vs `39.3` JSON, 100% bit-exact) because each extra draft token streams `+0.94 GB` of 10 fresh 512-expert MXFP4 weights on GB10's `273 GB/s` DRAM. (`MTP=4` pruned.)
  - **Opt #1 (MXFP4 MoE Decode):** Replaced 25%-idle-lane `w1_relu2` (`K=768 = 24` blocks) with 8-lane sub-warp SMEM-X `nemo_mxfp4_moe_w1_relu2_k768_kernel` (`0` idle lanes, `1.5 KB` SMEM) + slot-parallel SMEM-H `nemo_mxfp4_moe_w2_split_k4096_kernel` (`8 KB` SMEM, `5×` more CTAs) → `moe_rt` (`T=3`) dropped `17.2 → 16.2 ms`, `T=1`: `9.02 → 8.61 ms`.
  - **Opt #2 (Prefill TC DSA Indexer + `max_t = 4096` + Exact MXFP4→MXFP8 Blackwell TC Prefill MoE):** Replaced scalar DSA indexer with cuBLAS BF16 TC GEMM + fused ReLU-weighted reduction (`launch_nemo_dsa_indexer_reduce_f32`), bumped prefill chunk to `max_t = 4096` (fixing `linear_fp8_nt` dispatch when `n*k*2 > scratch`), and added exact 16-entry LUT MXFP4→MXFP8 (`E2M1 → E4M3` + `128×4` swizzled `UE8M0`, `3.0 MiB` L2-resident, zero FP math, zero quantization loss) feeding native Blackwell `cublaslt_gemm_mxfp8_nt` (`172+ TFLOPS`).
  - **Opt #3 (4-Warp `rS[32]` GDP + 16-Warp Shared-KV MQA DSA + 1-Launch GPU Restore):** Halved GDP register pressure (`rS[64] → rS[32]`, `Block=128`, `gdp_rec` `646 → 592 ms`), shared `16 KiB` SMEM KV across all 16 Q heads in `nemo_dsa_mqa_attn_bf16_shared_kernel` (`16×` less KV traffic, `dsa` `475 → 317 ms` at 4K / `684 → 511 ms` at 32K), and replaced `128` `cudaMemcpyAsync` calls in `restore_gdp_from_hist` with 1 GPU kernel (`0.68 → 0.23 ms`, `3.0×` faster).
  - **Verified End-to-End Results (GB10 `sm_121`, `runs/private-nemochonk-v0122`):**
    - **32K cold prefill:** **`1,973.4 tok/s`** (`16.604 s`, steady-state **`2,108 tok/s`** — **`+47.5%`** vs `v0.1.21` `1,337.6 tok/s`, **`9.36×`** vs initial `210.8 tok/s` baseline!).
    - **Fidelity (NLL, `52,384` tok, `0` non-finite):** **`0.9972` overall** (`short 1.4535`, `32K 0.6480` — `32K` wall time dropped `38.21 s → 26.20 s` = **`1.46×`** faster, zero quality loss).
    - **RigMark `decode` (`B=1`, `MTP=2`, BF16 KV):** **Prose `39.8 tok/s`** (`38.5–42.9`, **`+13.1%`** vs `35.2`, `5/5` gates, TTFT `0.494–0.505 s`) · **Code `43.5 tok/s`** (`42.7–45.6`, TTFT `0.532–0.543 s`) · **Structured JSON `63.7 tok/s`** (`63.5–64.4`, `5/5` gates, TTFT `0.462–0.488 s`).
    - **RigMark `concurrency` (official code workload, 3 rounds):** **`C1: 39.7`** (`43.2` stream) · **`C2: 61.2`** (`34.2` stream) · **`C4: 75.7–76.4`** (`21.0–21.2` stream) · **`C8: 95.6–95.8 tok/s`** (`13.4–13.5` stream).
- **Next planned steps:**
  17. Persistent CUDA Graph capture for `T=1`/`T=3`/`T=4`/`T=8` decode.

---

## 4. Benchmarking & Process Lessons

1. **Always benchmark the uninstrumented binary:** `TORTOISE_PROFILE_PREFILL=1` / sync timers can make launch-heavy changes look faster while regressing real wall-clock throughput (see §3 #3).
2. **Gate every decode optimization on both `ms/step` AND `df_avg`:** Lowering kernel latency at the cost of even slight activation noise (NVFP4 activations in MoE or NVFP4 DFlash2) can drop speculative acceptance enough to regress net `tok/s` (see §3 #7, #8).
3. **Sync `appliance.json` and save `server.log` BEFORE running SparkModelBench:** `run.py` embeds `appliance.json` metadata directly into `result.json` / `rigmark.json`. Always update `appliance.json` to match the exact commit/version and preserve the startup log before starting a benchmark run.
