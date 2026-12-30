# Tortoise — Performance Checklog

Versioned benchmark history for tracking throughput, interactivity, TTFT, and prefix-caching regressions across commits and releases.

## Version History Summary

| Date | Label | Base Commit | Hardware | Model | B=1 Decode (1K) | B=8 Peak Decode (1K) | B=1 Decode (32K) | B=8 Peak Decode (32K) | 32K Cached TTFT (B=1) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-30 | `v0.1.41` (Qwen4 FP8 E4M3 `m16n8k32` TC QSA prefill attn `-42%`, single-wave register-state `gdn_chunk_inter_tc` `-12%`, persistent work-stealing NVFP4 prefill & atomic-free deterministic small-T MoE, 4-tok/CTA L2-chunked FP8 & NVFP4 TC HC, canonical-slot graph gating, `rope_delta==0` graph guards) | `v0.1.41` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **163.6 code / 104.4 prose / 273.6 struct** *(0.92571 NLL, 0 non-finite, 45.2 s fidelity)* | **316.5–332.2 agg** *(C4 **253.3**, C2 **188.0** [199.5 peak], C1 **142.6**, staggered C4 **21.01 s**, gap `0.61 s`)* | — | — | **0.02 s** *(16K cold prefill **8,372 tok/s** [`1,957 ms`], +14.3% vs `v0.1.40`)* |
| 2026-12-30 | `v0.1.40` (Qwen4 W4A16 MMA NVFP4 HC `M<=64`, batched QSA sparse attn `T<=8` & varlen, Dual NVFP4/MXFP8 DFlash2 + single-sync trim + graphed ingest/rollback, coalesced `uint4` HC prefill + `uint4` GDN recurrence + multi-seg `noscale`, `dual_nvfp4_max_m=64`, fixed `cap_blk` varlen graphs, warm slot reuse, lossless FP8 PLE default) | `v0.1.40` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **158.3 code / 103.8 prose / 277.9 struct** *(15/15 gates; `11/12` RigMark Quality via lossless FP8 PLE)* | **339.3 agg** *(C4 **236.0**, C2 **185.4**, C1 **149.1**, staggered C4 **21.2 s**, gap `0.68 s`)* | — | — | **0.02 s** *(HC `-32 ms`/16K chunk, multi-seg `noscale` C4 prefill)* |
| 2026-12-29 | `v0.1.39` (Qwen4 L2-pinned `cp.async` FP8 TC HC `t>=16`, fused GDN/QSA `noscale`, 2×-occ GDN WY prep, zero-copy GDN rollback, transposed `m16n8k64` small-T MoE, MXFP8 DFlash2, native 27L Vision + 3D M-RoPE) | `v0.1.39` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **144.1 code / 93.7 prose / 225.2 struct** *(15/15 gates; **73.0** SMB [#14/44 all, #11/39 TP=1], `10/12` Quality, `24/24` Needles, `0.9277` NLL, Vision/Tools/Reasoning probes PASS)* | **288.3 agg** *(round 3 **300.7**; C4 **220.7**, C2 **146.4**, staggered C4 **24.57 s**, gap `0.41 s`)* | — | — | **0.03 s** *(cold prefill **7,221** @ 8K, **7,386** @ 32K, **7,390** @ 65K, **7,085** @ 131K, **6,890** @ 262K; replay **5.04M tok/s**)* |
| 2026-12-29 | `v0.1.39` (NemoChonk Dual NVFP4-MMA MTP-3, `W1` `ld.global.cs` + 3-blk prefetch + `cnt==2` fast path, 48-SM `w_decay_beta` `T<=32`, `t & !15` fused conv+WY, batched W4A4 `mxf4` MoE, Pixtral Vision) | `v0.1.39` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **94.3 code / 84.5 prose / 133.9 struct** *(15/15 gates; **86.0** SMB [#5/16 all, **#3/13 TP=1**], **12/12** Quality, `24/24` Needles, `1.0027` NLL, Vision/Tools/Reasoning probes PASS)* | **262.3 agg** *(C4 **188.2**, C2 **125.0**, staggered C4 **22.91 s**, gap `0.65 s`)* | — | — | **0.004 s** *(cold prefill **6,353** @ 8K, **6,338** @ 32K, **6,029** @ 65K, **5,586** @ 131K, **4,900** @ 262K; replay **28.5M tok/s**)* |
| 2026-12-29 | Working tree (GPU-graphed `t ~ p_target` stochastic verify, Qwen 32-draft suffix, Nemo 16K prefill chunks) | `66ee95e` (working tree) | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **138.2 code / 89.2 prose / 219.2 struct** *(15/15 gates; `0.92883` NLL; custom SSE `T=0.7` two-session mean +18.4% code / +13.4% prose / +18.2% JSON)* | — | — | — | Cold prefill ~unchanged (`5,620`–`5,736` 8K, `5,879`–`5,901` 32K server compute medians) |
| 2026-12-29 | `v0.1.38` (Qwen4 persistent `kind::mxf4nvf4` grouped MoE + L2-chunked fused HC + fused GDN/shared NVFP4 + GPU-graphed stochastic verify) | `v0.1.38` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **128.6–138.2 code / 87.9–89.2 prose / 217.9–219.2 struct** *(15/15 gates; `0.9262` NLL, `0` non-finite)* | — | — | — | Cold prefill **5,959** @ 8K / **6,022** @ 262K (`dual`, `0.019–0.051s` replay); **6,666–6,830** (`nvfp4`) |
| 2026-12-29 | `v0.1.38` (NemoChonk `kind::mxf4` W4A4 MoE + fused GDP WY + DSA v3 + `ldmatrix` indexer + Dual DSA decode + Pixtral vision) | `v0.1.38` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **92.6 code / 102.4 prose / 135.3 struct** *(+3.6% B=1/C4 decode; `1.0022` NLL, `0` non-finite; Pixtral vision E2E verified)* | **B=4 / B=8 MTP-2 +3.8% / +2.5%** *(24.89 / 37.25 ms/step)* | — | — | Cold prefill **6,424** @ 8K (**+25%**), **6,392** @ 32K, **6,097** @ 64K, **5,653** @ 131K, **4,937** @ 262K (**+25%**, `0.002–0.015s` replay) |
| 2026-12-29 | Working tree (`mlen`-gated `T<=16` suffix buckets, `NEMO_MAX_PREFILL_T=16384` default) | `66ee95e` (working tree) | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **93.8 code / 106.2 prose / 131.5 struct** *(15/15 gates; +7.8% / +15.9% / +4.6% vs `66ee95e` same-machine; `0.99741` NLL)* | — | — | — | Cold prefill **5,242** @ 32K (**+3.4%**), **5,027** @ 64K (**+3.5%**) |
| 2026-12-26 | `v0.1.36` (NemoChonk confidence-gated MTP + context rare-token draft shortlist, faster draft head, PRMT E2M1 unpack, 32-expert MoE groups, causal-prefix DSA skips) | `v0.1.36` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **81.6 code / 78.7 prose / 135.4 struct** *(same-prompt live: +7.1% / +5.9% / +27.3%; `0.9974` NLL)* | **B=4 / B=8 MTP-2 +4.1% / +3.4%** *(26.57 / 37.95 ms/step)* | — | — | **8K prefill 5,433** *(+2.7% vs 5,292)* |
| 2026-12-25 | `v0.1.35` (Qwen4 zero-logits `Q2Bf16` target & shared DFlash2 draft LM-heads, mixed Suffix/DFlash2 batching, Dual HC & NVFP4 fixes) | `v0.1.35` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **132.4 code / 86.0 prose / 209.0 struct** *(15/15 gates; `0.9297` NLL, `2.53` PPL, `0` non-finite)* | **252.2 agg** *(C4 **179.4**, C2 **147.7**, C1 110.0)* | — | — | — |
| 2026-12-25 | `v0.1.34` (NemoChonk ReLU²-0.05 sparse FC2, 196K/96K per-step draft head, fused `clamped_relu2` W4A16 MMA, zero-copy GDP z, sampled Q2 top-20 head, 96-CTA WY scan, native FP8 dense DSA, `cp.async` W2_COL) | `v0.1.34` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **82.9 code / 94.7 prose / 112.3 struct** *(15/15 gates; 10/12 RigMark Quality)* | **261.2 agg** *(C4 **183.7**, C2 117.8, C1 76.8; staggered C4 **25.67 s**, gap `1.69 s`, full streams)* | — | — | **0.00–0.01 s** *(8K cold **4,966** [5,324 raw], 32K **4,854**, 65K **4,676**, 131K **4,409**, 262K **3,943** [+13.9%]; replay **20.8M tok/s**)* |
| 2026-12-22 | `v0.1.31` (NemoChonk sparse MTP attention; Muse batched drafting + 4K rollback) | `v0.1.31` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B` & `Muse-Glimmer-1.5-30B` | unchanged at short context | **Muse 130–131 agg** *(C4 93.3, C2 50.2; mixed prompts, incl. prefill)* | **NemoChonk 50–52** *(25K; 48–53 @ 54K)* | — | **NemoChonk 0.08 s** *(24K follow-up turn)* |
| 2026-12-21 | `v0.1.30` (NemoChonk zero-score-table Fused FP8 TC DSA Indexer + FP8 K-cache + Selective Dual W4A16 GDP/FFN/MoE + NVFP4 MTP-2) | `perf/nemochonk-v0130` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **74.1 code / 64.9 prose / 82.8 struct** *(15/15 gates; B=1 MTP-2 `22.95 ms`, plain `16.17 ms`)* | **225.2 agg** *(C4 **172.7**, C2 108.7, C1 71.2; staggered C4 **29.73 s**, gap `1.987 s`, full streams)* | — | — | **0.00–0.02 s** *(8K cold **4,199**, 32K **4,134**, 65K **4,008**, 131K **3,818**, 262K **3,462** [+138%]; replay **14.9M tok/s**)* |
| 2026-12-21 | `v0.1.29` (NemoChonk 1.5–3.3× prefill, +72% concurrency, C4 interleaving & `enable_thinking: false`) | `v0.1.29` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **62.9 code / 55.7–67.5 prose / 70.8 struct** *(15/15 gates; B=1 MTP-2 `28.58 ms`)* | **206.0–211.8 agg** *(C4 **158.4–159.1**, C2 100.0, C1 59.4; staggered C4 **30.13 s**, gap `2.02 s`, full streams)* | — | — | **0.00–0.01 s** *(8K cold **4,152**, 32K **3,809**, 65K **3,177**, 131K **2,337**, 262K **1,454**; replay **14.7–18.4M tok/s**)* |
| 2026-12-20 | `v0.1.28` (NemoChonk & Muse CUDA prefill + decode speedups) | `v0.1.28` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B` & `Muse-Glimmer-1.5-30B` | **NemoChonk B=1 MTP-2 `32.47 ms/step`** *(+5.1%)* · **Muse `T=1` `69.52 ms`** *(+1.1%)* | **NemoChonk B=8 plain `168.4 agg`** *(+2.1%; B=10 **177.9 agg**)* | — | — | **Prefill 4K–8K:** NemoChonk **2,759–2,905 tok/s** *(+19.7–23.5%)* · Muse **2,838 tok/s** *(+38.4%)* |
| 2026-12-20 | `v0.1.26` (NemoChonk unique-expert grouped decode MoE) | `6f7b427` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **53.1 code / 61.2 prose / 62.4 struct** *(RigMark medians; B=1 path unchanged)* | **122.7 agg** *(C4 92.3, C2 71.9, C1 47.5; custom C10 **140.2**)* | — | — | — |
| 2026-12-20 | `v0.1.25` (NemoChonk 10 tiered slots + decode/prefill speedups) | `e5eb9ac` | NVIDIA GB10 (`sm_121`) | `NemoChonk-Nano-95B-A7B-Preview` | **53.1 code / 61.2 prose / 62.4 struct** *(RigMark medians)* | **115.8 agg** *(C4 91.5, C2 72.1, C1 48.0; custom C10 **131.4**)* | — | — | — |
| 2026-12-17 | `v0.1.19` (4-bit NF4 PLE Engram default + DFlash2 `trim_thresh=0.50` + opt-in Hadamard 4-bit QSA KV) | `WIP` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **133.9 code (peak 148.0) / 84.6 prose / 198.3 struct (peak 206.0)** *(SparkModelBench **71.4**, **10/12** Quality, **20.0/20** Fidelity, `24/24` Needles, `0.92700` NLL, 15/15 gates)* | **225.7 agg** *(peak 251.3; C4 144.6, staggered C4 **28.61 s**)* | — | — | **0.02 s** *(32K cold **6,131** / replay 1.37M; 262K cold **6,109** / replay **4.49M**)* |
| 2026-12-15 | `v0.1.15` (Dual NVFP4/FP8 Dense & HC + Fused HC-Inject+RMSNorm + 16K Prefill + CUDA-Graphed Batched DFlash2) | `0a3fb6d` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **125.3 code (peak 146.4) / 82.1 prose / 152.4 struct (peak 211.6)** *(SparkModelBench **69.4**, #16, **10/12** Quality, 15/15 gates)* | **222.9 agg** *(peak 234.4; C4 **187.6**, C2 122.6)* | — | — | **0.03 s** *(32K cold **5,165** / replay 1.31M; 262K **4.95M**)* |
| 2026-12-15 | `v0.1.14` (`encoding_qwen4.py` Tool-JSON Parity + `v0.1.13` Kernels) | `eaa3688` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **122.1 code / 77.2 prose / 185.0 struct** *(SparkModelBench **67.4**, 9/12 Quality)* | **211.5 agg** *(C4 159.1, C8 211.5)* | — | — | **0.03 s** *(32K replay 1.17M; 262K 4.67M)* |
| 2026-12-15 | `v0.1.13` (Zero-Atomic MoE Down + 4-Warp HC + Fused GDN Backup/Rollback) | `3ce6391` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **121.6 code / 76.9 prose / 185.0 struct** *(SparkModelBench)* | **223.3 agg** *(C4 163.8, C8 223.3)* | — | — | **0.03 s** *(32K replay 1.13M; 262K 4.19M)* |
| 2026-12-14 | `v0.1.8` (Zero-Scatter MoE Gather-Reduce + Pre-Quant NVFP4 Gather + `HC_TILE=512` + Adaptive DFlash2) | `0a48fd2` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **110.6 code / 74.7 prose / 170.2 struct** *(SparkModelBench)* | **181.8 agg** *(C4 147.4, C8 code)* | — | — | **0.03 s** *(32K replay 1.26M; 262K 4.59M)* |
| 2026-12-13 | `v0.1.7` (Adaptive DFlash2 `T=2..8` + Bank-Conflict-Free FP32 Q2 LM-Head + Coalesced FP8 HC) | `bea42a6` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **106.6 code / 72.9 prose / 178.5 struct** *(SparkModelBench)* | **177.5 agg** *(C4 145.7, C8 code)* | — | — | **0.03 s** *(32K replay, 1.27M tok/s; 262K 4.25M)* |
| 2026-12-13 | `v0.1.6` (FP8 Dense/HC + Q2/BF16 LM-head + DFlash2 + L2-HC + FP8 TC) | `f9d09c8` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **90.4 code / 126.3 struct** *(SparkModelBench)* | **175.7 agg** *(C8 code)* | — | — | **0.03 s** *(32K replay, 1.28M tok/s)* |
| 2026-12-13 | `v0.1.5` (FP8 Dense/HC + Q2/BF16 LM-head + `--mtp 1`) | `3bf62a4` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 85.0 code / 90.6 struct *(SparkModelBench)* | **162.7 agg** *(C8 code)* | — | — | **0.02 s** *(32K replay, 1.37M tok/s)* |
| 2026-12-12 | `v0.1.4` (`--mtp 1`, 8K prefill + FP4 TC fused MoE) | `1e2659e` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 69.3 tok/s *(86.8–92.4 real)* | **181.0 tok/s** (**156.0 avg**) | 69.2 tok/s | **172.3 tok/s** (**147.3 avg**) | **0.58 s** (14.4× vs 8.36 s cold) |
| 2026-12-12 | `feat/qsa-sparse-indexer` (Tortoise, QSA Sparse + 1M ctx) | `29c4cf3` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | **75.7 tok/s** | 171.3 tok/s (144.2 avg) | **73.9 tok/s** | 168.0 tok/s (137.2 avg) | 0.78 s (15.5× vs cold) |
| 2026-12-12 | `perf/decode-hc-smallm-moe` (Tortoise) | `30776b3` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 75.7 tok/s | 171.3 tok/s (144.2 avg) | 61.1 tok/s | 132.3 tok/s (107.7 avg) | 0.89 s (15.6× vs cold) |
| 2026-12-11 | `v0.1.1` (Tortoise) | `399166d` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 69.4 tok/s | 161.0 tok/s (133.0 avg) | 55.4 tok/s | 118.7 tok/s (94.3 avg) | 0.96 s (16.8× vs cold) |
| 2026-12-11 | `chat-api-bench-v1` (Tortoise) | `393e6f6` | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 67.4 tok/s | 148.0 tok/s (118.2 avg) | 52.8 tok/s | 108.0 tok/s (85.3 avg) | 1.37 s (18.9× vs cold) |
| 2026-12-11 | `sglang:qwen4` baseline (`a574b8c4d271`) | — | NVIDIA GB10 (`sm_121`) | `Qwen4-35B-A3B-NVFP4` | 35.2 tok/s | **192.0 tok/s** (189.7 avg) | 33.6 tok/s | 82.3 tok/s (31.9 avg) | 8.07 s *(0 cached on `tg=256` sweep; 0.30 s on `tg=3` check)* |

---

## `2026-12-29` — Working Tree: Exact Target Sampling on GPU in Verify Graphs, Suffix Jumps & 16K Nemo Prefill

Measured on 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified LPDDR5X). Same-machine baselines were built from unmodified commit `66ee95e` and run back-to-back with the modified release binary on the same machine. All 82 unit tests pass (`cargo test --release -- --test-threads=1`; 3 CUDA tests in parallel mode fail with pre-existing `invalid resource handle` cross-thread CUDA stream context errors, also reproducible without our changes).

- **Exact-target stochastic speculative verification (`t ~ p_target`):**
  - Replaces residual renormalization (`p[draft] = 0` resampling, mathematically biased for greedy drafters) with exact target sampling: draw `t` from the target's temperature/`top_p`/presence-penalty distribution and accept iff `t == draft_tok` (otherwise emit `t` as bonus and stop the block). Applied to Qwen batched DFlash2 verification and four Muse verification sites (Muse smoke-tested on greedy and `T=0.7` requests).
  - Qwen stochastic verify forward, top-20 logits, custom `tortoise_stoch_verify_kernel` (1-warp top-20 bitonic sort + nucleus filter + splitmix64 + exact target accept), and on-GPU state rollback now run inside persistent CUDA Graphs keyed by `(slot, k_blk, record_taps)`, eliminating host rollback launches and D2H round-trips. Also fixes a greedy verify graph key collision on `record_taps` and moves single-token `sample_next_token` sampling onto GPU.
- **Suffix decode & prefill chunk tuning:**
  - Qwen `MAX_VERIFY_K` `16 → 32` with `mlen`-gated suffix draft buckets `[31, 23, 15, 7]`.
  - Nemo suffix buckets `mlen`-gated `[15, 11, 7, 3]` kept inside the fast `T <= 16` fused GEMM regime (`T=32` verify buckets turned off Nemo's `use_fused_db_proj` and regressed suffix stochastic by −4%).
  - Nemo default `NEMO_MAX_PREFILL_T` raised `8192 → 16384` (env override still supported, clamp `4096..=16384`); verified clean startup on Nemo's default 10 tiered slots (`4×1M + 6×256K`) with ample RAM headroom.
- **SparkModelBench (`fidelity`, `decode`, `prefill` lanes):**
  - **Qwen4 (`--max-context 270336 --max-slots 8`):** greedy decode medians `138.17` code / `89.20` prose / `219.20` structured tok/s vs `66ee95e` `129.7 / 87.2 / 209.9` (**+6.5% / +2.3% / +4.4%**, `15/15` gates). `fidelity` NLL `0.92883` (`short 1.33073`, `32K 0.61968`, `0` non-finite).
  - **NemoChonk (`--max-context 262144 --max-slots 4`):** greedy decode medians `93.8` code / `106.2` prose / `131.5` structured tok/s vs `66ee95e` `86.99 / 91.59 / 125.73` (**+7.8% / +15.9% / +4.6%**, `15/15` gates). Cold prefill: `8K 5,147` (base `5,187`), `32K 5,242` (base `5,071`, **+3.4%**), `64K 5,027` (base `4,856`, **+3.5%**), `131K 4,705` (base `4,546`, **+3.5%**). (`262144` prefill reports the same `stream emitted no measurable output` harness limit as `66ee95e` at `--max-context 262144`.) `fidelity` NLL `0.99741` vs `66ee95e` `0.997303` (`short` NLL identical `1.453715`; tiny `long_32k` delta `0.00019` from 16K vs 8K chunk accumulation order; `0` non-finite).
- **Custom SSE decode A/B (`fast_decode_ab.py`, first-to-last content token rate):**
  - **Qwen stochastic `T=0.7, top_p=0.95` (two independent back-to-back pairs vs `66ee95e`):** session 1 code `90.53 → 119.86` (+32.4%), prose `84.65 → 96.89` (+14.5%), JSON `129.65 → 146.04` (+12.6%), suffix `78.32 → 106.28` (+35.7%); session 2 code `101.11 → 107.07` (+5.9%), prose `84.62 → 95.04` (+12.3%), JSON `126.34 → 156.59` (+23.9%), suffix `94.40 → 99.13` (+5.0%). Two-session mean: code `95.82 → 113.47` (**+18.4%**), prose `84.64 → 95.97` (**+13.4%**), JSON `128.00 → 151.32` (**+18.2%**), suffix `86.36 → 102.71` (**+18.9%**). Greedy SSE also improved (session 2 code `113.0 → 119.6`, JSON `139.8 → 153.3`).
  - **NemoChonk greedy SSE:** code `79.58 → 84.82` (+6.6%), prose `83.21 → 86.95` (+4.5%), JSON `93.15 → 100.73` (+8.1%), suffix `75.40 → 81.04` (+7.5%). Stochastic `T=0.7` roughly neutral within draw variance.
- **Evaluated and pruned (measured slower or neutral; removed from code):** own `kind::mxf4` W4A4 MoE kernel (`~26 TFLOP/s` / `28.8 ms` best per layer vs `19.7 ms` for existing `mxf8f4` microbenchmark; raw `kind::mxf4` hardware peak measured at `488.7 TFLOP/s`), cuBLASLt `CUBLASLT_BATCH_MODE_GROUPED` (`status=7` unsupported on GB10 CUDA 13.0 for NVFP4 and MXFP8), Nemo prefill CUDA Graphs (`~0%` prefill delta), Qwen HC prefill CUDA Graphs (`~0%` delta), `TORTOISE_HC_MXFP8=1` (`~0%` delta). Details in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) Steps 22–23.

---

## `2026-12-26` — `v0.1.36` (NemoChonk Confidence-Gated MTP + Rare Draft Shortlist, +2.7% 8K Prefill)

Measured on 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified LPDDR5X). Decode comparison is same-prompt live (`prompts.json` system + workload, `max_tokens=2048`, `temperature=0`, one slot) against the `v0.1.35+b5df0a9` binary; prefill uses `NEMO_BENCH_SUITE=1`.

- **Key engine optimizations:**
  - **Confidence-gated MTP draft depth:** per-step draft top-1 probabilities multiply into `cum_conf`; B=1 stops drafting once cumulative confidence falls below `NEMO_MTP_CONF_TAU` (default `0.5`), with `NEMO_MTP_CONF_MAXK=7`. Final draft step skips its D2H confidence sync unless `NEMO_TRACE_MTP=1`.
  - **Context rare-token draft shortlist:** draft head defaults to `32768` rows (`NEMO_MTP_DRAFT_VOCAB_FIRST/LATER`), with up to `NEMO_MTP_RARE_MAX=512` recent-token IDs (`>= 32768`) exact-rescored on top so rare code/JSON identifiers stay draftable. Full 262K target verify keeps output lossless.
  - **Faster draft head:** paired half-warp 128-bit `ld.global.cs.v4.u32` Q2 screening, online-softmax `part_sums` + top-1 confidence output, and `launch_q2_bf16_lmhead_argmax_mma_shortlist`.
  - **Grouped MoE W1 zero-SMEM path (`T <= 8`)** and **4-warp router small-M dispatch** (`64 < N <= 768`).
  - **Prefill tuning:** `PRMT`-based E2M1 nibble expansion, 32-expert MoE groups for `T > 4096`, and causal-prefix skips in DSA sparse attention/indexer.
- **Results (`v0.1.35` baseline → `v0.1.36`):**
  - **Same-prompt decode:** code `76.2 → 81.6` (+7.1%) · prose `74.3 → 78.7` (+5.9%) · structured/JSON `106.4 → 135.4 tok/s` (+27.3%).
  - **MTP-2 step time:** `B=1` `19.79 → 19.05 ms` (+3.9%) · `B=4` `27.67 → 26.57 ms` (+4.1%) · `B=8` `39.24 → 37.95 ms` (+3.4%); draft `B=1 k=2` `2.18 → 1.25 ms` (−42.7%).
  - **Prefill (`NEMO_BENCH_SUITE`):** `T=8192` `1,548.01 → 1,507.90 ms` (`5,292 → 5,433 tok/s`, +2.7%); `T=4096` `815.66 → 806.77 ms` (+1.1%); decode unchanged within noise.
- **Quality & verification:** `cargo test --release` 80/80 pass; parity tests pass (`test_phase3a_decode_parity`, `test_gdp_replay_hist_parity`, `test_phase2_kernels_parity`, `test_mxf8f4_moe_parity`); SparkModelBench Fidelity **`0.997368` NLL** (`2.7111` PPL, `0` non-finite) with greedy MTP-2 parity and batched prefill parity passing.

---

## `2026-12-25` — `v0.1.35` (Qwen4 Zero-Logits `Q2Bf16` Target & Shared DFlash2 Heads, Mixed Suffix/DFlash2, +9%–16% Multi-Agent)

Measured on 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified LPDDR5X) via **SparkModelBench** (`decode`, `concurrency`, `fidelity` lanes; `--max-context 270336 --max-slots 8 --draft-k 3 --suffix --dense-dtype dual --lm-head-dtype q2bf16 --hc-dtype dual --ple-dtype nf4 --kv-dtype fp8`):

- **Key engine optimizations & fixes:**
  - **Zero-logits `Q2Bf16` target LM-head (`K ∈ {2048, 2560, 3072}`)** (`launch_q2_bf16_lmhead_topk20_mma` / `argmax_mma`, Qwen4 control tokens `248044..248083`, chunked `M > 32`) wired into `verify_block_k`, `verify_block_k_stochastic`, `verify_batch_dflash`, `verify_batch_mtp1`, and `decode_batch_slots`; `--lm-head-dtype` default aligned to `q2bf16`.
  - **Shared zero-VRAM `Q2Bf16` DFlash2 `draft_lm_head`** (`launch_q2_bf16_lmhead_topk16_mma`, 4× less weight bandwidth than FP8, zero `unary_logits` DRAM traffic, `0` extra VRAM when sharing `target.lm_head()`).
  - **Mixed Suffix Automaton + DFlash2 batching** for `B=1` (greedy + sampled via `verify_block_k_stochastic`) and `B=2..8` (skips DFlash2 draft when all active slots hit SAM).
  - **Bugfixes:** Fixed pre-existing `hc_mix_down_silu_inject_nvfp4_kernel` illegal memory access (`cudaError 700`) under `--hc-dtype dual`, and `linear_nvfp4_nt` panic (`dequant_scratch too small`) under `--lm-head-dtype nvfp4` at `C4`/`C8`.
- **SparkModelBench (`v0.1.24` → `v0.1.35`):**
  - **Decode (`B=1`):** **`132.38`** code (+2.9%) · **`86.00`** prose (+5.7%) · **`208.98`** structured (+7.4%) tok/s (`15/15` gates).
  - **Concurrency:** `C1 109.97` (`115.39` stream) · **`C2 147.65`** (+15.5%) · **`C4 179.37`** (+9.8%) · **`C8 252.24 tok/s`** (+8.9%).
  - **Fidelity:** **`0.92972`** overall NLL (`1.33073` short / `0.62125` 32K, `2.53` PPL, `0` non-finite).

---

## `2026-12-25` — `v0.1.34` (NemoChonk Decode +8%–35%, C4/C8 +8%–9%, 262K Prefill +14%)

Measured on 1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified LPDDR5X) via full 7-lane **SparkModelBench** (`--max-context 1048576 --max-slots 10 --kv-dtype fp8 --mtp 2`, `appliance-nemochonk-v0134.json`):

- **Key engine optimizations:**
  - **Quadratic ReLU² magnitude pruning (`0.05` default, `NEMO_MOE_W2_THRESH=0` to disable)** in `nemo_mxfp4_moe_w2_col_sparse_k4096_kernel` (`-0.85 ms` B=1 MTP-2, `-1.32 ms` B=8 MTP-2, 32/32 bit-identical greedy parity).
  - **Per-step MTP draft vocabulary shortlists (`196,608` first draft / `98,304` later drafts)** reusing the existing 2-bit Q2 table with separate CUDA graphs (`NEMO_MTP_DRAFT_VOCAB_FIRST` / `NEMO_MTP_DRAFT_VOCAB_LATER`); full 262,144-token head untouched for verification.
  - **Fused `clamped_relu2` (`tanh.approx.f32`) in W4A16 NVFP4 GEMV/MMA** (`DenseFfn.w1`, `MoE.shared_w1`, `mtp.shared_w1`) + **zero-copy GDP `z` gating** (`nemo_rmsnorm_gated_strided`).
  - **Zero-logits-buffer sampled Q2 top-20 LM-head** (`launch_q2_bf16_lmhead_topk20_k3072_mma`, 10× less BF16 rescore traffic on `temperature > 0`) + **mixed per-slot Suffix/MTP batching** & `B=2..8` adaptive MTP.
  - **Prefill kernels:** 96-CTA `nemo_gdp_wy_state_scan_wmma_kernel`, native FP8 `m16n8k32` `QK^T` + hardware `cvt.rn.f16x2.e4m3x2` in `nemo_dsa_mqa_attn_fp8_dense_q4_kernel`, pipelined `cp.async.cg` `W2_COL=1` loader + `OUT_F16` `slot_out` at `T=4096`.
- **Full 7-lane SparkModelBench (`v0.1.33` → `v0.1.34`):**
  - **Decode (`B=1`):** **`82.89`** code (+7.9%) · **`94.72`** prose (+35.3%, range `74.9–101.8`) · **`112.28`** structured tok/s (`15/15` gates).
  - **Concurrency:** `C1 76.78` (`80.81` stream) · `C2 117.82` · **`C4 183.74`** (+7.8%) · **`C8 261.17 tok/s`** (+9.3%).
  - **Staggered C4:** **`25.67 s`** median wall, **`1.69 s`** longest visible gap, `Full streams: True`.
  - **Prefill (cold / replay):** `8K 4,966` (`5,324` raw `NEMO_BENCH_SUITE`) / `0.003 s` · `32K 4,854` / `0.003 s` · `65K 4,676` / `0.005 s` · `131K 4,409` / `0.009 s` · **`262K 3,943 tok/s`** (+13.9% vs `3,462`) / `0.013 s` (`20.8M tok/s`).
  - **Quality & Fidelity (100% lossless):** **`10/12`** RigMark Quality · **`24/24`** 2-hop needles (`199.4 s`) · **`0.99671`** overall NLL (`1.45372` short / `0.64693` 32K, `0` non-finite).

---

## `2026-12-22` — `v0.1.31` (Muse rollback room + batched DFlash2 drafting; NemoChonk sparse MTP attention)

Measured on GB10 over HTTP against the `v0.1.30` binary. Muse: greedy, `reasoning_effort: low`, 200 output tokens, 8 mixed prompts, 1–2 runs. NemoChonk: B=1, 256 output tokens, temperature 0.7 (speculation on) and 0.9 (off), 1–2 runs.

- **Muse prefix rollback (`MUSE_ROLLBACK_SLACK`, 64 → 4,160 tokens):** resending an 8.3K prompt after a 300-token reply: prefill `3,355 → 73 ms` (reused `0 → 8,291` tokens). Replay before and after a 1,500-token reply gives identical text. Costs ~0.23 GiB per slot.
- **Muse batched drafting and ingest:** one drafter pass for all slots instead of one per slot; C4 step ~`125 → 88 ms`. Aggregate including prefill: C2 `45.1 → 50.2`, C4 `79.5 → 93.3` tok/s.
- **Muse speculation at 6–8 sessions (block 2, was plain decode):** C8 `101.6 → 130–131` tok/s.
- **NemoChonk MTP layer uses its own top-2048 indexer past 2,048 tokens** instead of attending to the whole history. Greedy parity selftest passes.

  | Context | v0.1.30, speculation on | v0.1.31, speculation on | v0.1.31, off |
  | ---: | ---: | ---: | ---: |
  | 5.6K | 52–53 | 49–54 | 46 |
  | 25K | 37–38 | **50–52** | 44 |
  | 54K | 27–29 | **48–53** | 42 |

- **Removed `--prefix-max-tokens`** (also `prefix_max_tokens` and `TORTOISE_PREFIX_MAX_TOKENS`): the cap forced everything past it to be prefilled again on every turn. In a 24K conversation, follow-up turns start in `0.08 s`.

---

## `2026-12-21` — `v0.1.30` (NemoChonk Fused FP8 TC DSA Indexer + Selective Dual W4A16 Decode)

- **Zero-Score-Table Fused FP8 Tensor-Core DSA Indexer & FP8 Indexer K-Cache (`NEMO_IDX_FP8=1` default, `NEMO_IDX_FP8=0` BF16 fallback):**
  - Replaced prefill (`t >= 16`) cuBLAS BF16 `[T, 4, S]` GEMM + `nemo_dsa_indexer_reduce_f32` (`[T, S]`) + `nemo_dsa_topk_select` with a fused `sm_121a` `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` two-pass histogram + gather pipeline (`nemo_dsa_indexer_fp8_pass1_hist_kernel`, `nemo_dsa_indexer_fp8_find_thresh_kernel`, `nemo_dsa_indexer_fp8_pass2_gather_kernel`, `nemo_dsa_indexer_fp8_finalize_kernel`) that never materializes `[T, 4, S]` or `[T, S]` in global memory, handles `S` up to `1,048,576` in one launch with zero host syncs, and stores the indexer K cache in per-row FP8 E4M3 (`nemo_idx_k_layernorm_write_fp8_kernel` / `batched_fp8`) with updated decode/verify readers (`nemo_dsa_indexer_scores_fp8_kernel` / `batched_fp8`, supporting both fast SMEM `step_t <= 8` and general `step_t > 8` Suffix Automaton drafts).
  - **Synthetic GPU top-k overlap (`test_dsa_indexer_fp8_tc_overlap`):** `8K` mean `97.96%` (min `97.46%`), `64K` mean `96.48%` (min `95.65%`), `256K` mean `95.66%` (min `95.02%`), `1M` mean `94.90%` (min `93.90%`); real-model 8-layer overlap at 4K: `99.63%–99.95%`.
- **Selective Dual W4A16 (`dual_ffn_gdp` default, `NEMO_DENSE_DTYPE=fp8` fallback) + NVFP4 MTP-2 Drafter:**
  - GDP, Dense FFN, and MoE shared/latent projections use Dual NVFP4/FP8 weights (NVFP4 for `M <= 24` decode/verify, FP8 for prefill and forced `M=0` FP8 inside `eval_prompt_logprobs_chunk` for bit-exact NLL), while DSA attention remains FP8; MTP-2 drafter uses NVFP4 (lossless under main-model verification).
  - Interleaved C4 scheduler (`prefill_budget = 3072` + 4-step decode burst) brings max visible gap strictly below `2.0 s` (`1.987 s` median across all 3 runs).
- **SparkModelBench (`--max-context 1048576 --max-slots 10 --kv-dtype fp8 --mtp 2 --effort low`):**
  - **Prefill (cold / replay):** `8K 4,199` / `0.002 s` · `32K 4,134` (+8.5%) / `0.003 s` · `65K 4,008` (+26.2%) / `0.005 s` · `131K 3,818` (+63.4%) / `0.010 s` · **`262K 3,462 tok/s`** (**+138.1% / 2.38×** vs `1,454`) / `0.017 s` (`14.9M tok/s`).
  - **Decode (`B=1`):** **`74.1` code (+17.8%) · `64.9` prose (+16.6%) · `82.8` structured (+16.9%) tok/s** (`15/15` gates; `NEMO_BENCH_SUITE` `B=1` plain `16.17 ms`, `B=1 MTP-2` `22.95 ms`).
  - **Concurrency:** `C1 71.2` (+19.9%) · `C2 108.7` (+8.7%) · **`C4 172.7`** (+9.0%) · **`C8 225.2 tok/s`** (+9.3%).
  - **Staggered C4:** `29.73 s` median wall, **`1.987 s`** max visible gap (full `3.0/3.0` gap score), `Full streams: True`.
  - **Fidelity (`20.0/20` lossless):** **`24/24` 2-hop needles** (`243.0 s`) · **`0.99861` overall NLL** (`1.45485` short / `0.64942` 32K, `0` non-finite).
  - **Projected Composite:** **`81.14`** (up from `78.5`, `+2.64` pts; `Q=21.70, F=20.00, C4=14.75, PF=10.69, D=7.83, Conc=6.17`).

---

## `2026-12-21` — `v0.1.29` (NemoChonk 1.5–3.3× prefill, +72% concurrency, C4 interleaving & `enable_thinking: false`)

- **Blackwell `sm_121a`/`sm_120a` MXFP8×MXFP4 MoE & ReLU²-Sparse FC2:** Native `mxf8f6f4` block-scaled MoE prefill (`NEMO_MOE_MXF8F4`), in-place neuron-major `w2_col` transpose for sparse FC2 decode/verify (`NEMO_SPARSE_FC2`), L2-resident GDP WY prefill (`MAX_SUB_T=192`, `uint4` vectorized stores), DSA indexer L2 tiling + dense-Q4 attention + bank-conflict-free `s_KV[32][264]`, and fused-scale FP8 GEMMs (`CUBLASLT_MATMUL_DESC_FAST_ACCUM=1`).
- **Packed Multi-Slot Batched Prefill & Adaptive Batched MTP:** Packed concurrent prefills (`forward_chunks_batched` with two-pass `ws.dequant_scratch` safety + `CHECK_BATCHED_PREFILL_PARITY=true`), adaptive MTP depth for `B=4..8`, `enable_thinking: false` (empty `[THINK][/THINK]` block) + `ignore_eos: true`, and 3072-token interleaved prefill chunking during active decode so Staggered C4 completes all streams with `~2.02 s` max visible gap.
- **Full 7-lane SparkModelBench (`--max-context 1048576 --max-slots 10 --kv-dtype fp8 --mtp 2`, 0 errors):**
  - **Decode:** `62.92` code · `55.66` prose (`67.53` in prior run) · `70.82` structured tok/s (`15/15` gates)
  - **Concurrency:** `C1 59.38` · `C2 99.97` · **`C4 158.42`** · **`C8 206.02`** (up to `211.82` tok/s)
  - **Prefill (cold / replay):** `8K 4,152` / `0.00 s` · `32K 3,809` / `0.00 s` · `65K 3,177` / `0.00 s` · `131K 2,337` / `0.01 s` · `262K 1,454` / `0.02 s` (`14.75M tok/s`)
  - **Staggered C4:** `30.13 s` median wall, `2.02 s` max visible gap, `Full streams: True`
  - **Quality & Fidelity:** `10/12` RigMark Quality · `24/24` 2-hop needles (`283.8 s`) · **`0.99847` overall NLL** (`1.45453` short / `0.64941` 32K, `0` non-finite, `20.0/20` lossless).

---

## `2026-12-20` — `v0.1.28` (NemoChonk & Muse prefill + decode CUDA/Rust speedups)

### What Changed — `NemoChonk-Nano-95B-A7B-Preview` (13 improvements)
- **Prefill (`NEMO_BENCH_SUITE=1`, exact greedy parity `mtp=0 == mtp=2`, 4K argmax `2599`):**
  - `T=64`: `250.22 → 216.22 ms` (**+15.7%**)
  - `T=128`: `462.56 → 406.83 ms` (**+13.7%**)
  - `T=512`: `520.75 → 491.92 ms` (**+5.9%**)
  - `T=4096`: `1,776.71 → 1,484.39 ms` (`2,305 → 2,759 tok/s`, **+19.7%**)
  - `T=8192`: `3,481.78 → 2,820.13 ms` (`2,353 → 2,905 tok/s`, **+23.5%**)
- **Decode (CUDA-graphed `NEMO_BENCH_SUITE=1`):**
  - `B=1 MTP-2`: `34.14 → 32.47 ms/step` (**+5.1%**)
  - `B=4 MTP-2`: `68.98 → 67.62 ms/step` (**+2.0%**)
  - `B=8 MTP-2`: `111.17 → 110.09 ms/step` (**+1.0%**)
  - `B=8 plain`: `48.50 → 47.50 ms/step` (`164.9 → 168.4 agg tok/s`, **+2.1%**)
  - `B=10 plain`: `57.06 → 56.22 ms/step` (`175.3 → 177.9 agg tok/s`, **+1.5%**)
- **Key kernels:** Fused DSA/MTP `w_qkv` + strided KV-write; streaming `ld.global.cs.v4.u32` FP8 GEMV/small-M GEMM; vectorized `uint4` wide-write & clamped-ReLU²; WMMA 16×16×16 Tensor-Core DSA MQA FP8 attention (dense & sparse top-2048); WMMA Tensor-Core GDP WY prefill + warp-parallel Q/K L2-norm; zero-memset MXFP8 quantize + single-D2H MoE prefill; fused `split_qkvz + conv1d_silu`; fused `wide_write + wide_read_rmsnorm` across all 72 sublayer transitions; fused FP32-to-RMSNorm inside MoE `w2`; templated register-only `gdp_decay_beta_proj_fused`; fused MTP input/residual/grouped-MoE; native rowwise FP8 TC prefill for `w_qkvz`, high-occupancy `w2_unique_k4096` (`T=24..128`), and `uint2` DSA indexer scoring.

### What Changed — `Muse-Glimmer-1.5-30B-NVFP4` + DFlash2 (11 improvements)
- **Prefill (`MUSE_BENCH=4096`, golden parity `paris` `cos=0.9999665` all top-5 exact, `long_nato` 3872 tok `cos=0.992100` top-1 exact, `MUSE_MIXED_TEST=512,4,4` 100% argmax match):**
  - `T=4096`: `1.998 s (2,050 tok/s) → 1.443 s (2,838 tok/s)` (**+38.4%**)
- **Decode & Verify (`MUSE_BENCH=4096`):**
  - `T=1`: `70.31 → 69.52 ms/step` (`14.2 → 14.4 tok/s`, **+1.1%**)
  - `T=2 / T=4 / T=8` verify: `70.95 → 70.49` / `71.42 → 70.72` / `72.32 → 71.40 ms` (**+0.7–1.3%**)
- **Key kernels:** Native FP8 Tensor-Core prefill for `qkvg` & `o` (`dequant_nvfp4_to_fp8_rowwise` + `cublaslt_gemm_fp8_nt`) and DFlash2 prompt ingest; fused `silu_mul + NVFP4 quantize`, `norm_add_norm + NVFP4 quantize`, and `norm_add_norm + FP8 quantize`; specialized `M <= 8` NVFP4 MMA GEMM (halves SMEM 17.4→9.2 KiB); fused `lm_head` softcap epilogue; fused `qk_prep + kv_store` (`T <= 64`, 52 fewer launches/step); vectorized `uint4`/`float4` RMSNorm, `silu_mul`, and `softcap`; single-precision `__sincosf` RoPE.

---

## `2026-12-20` — `v0.1.26` (commit `6f7b427`, NemoChonk unique-expert grouped decode MoE)

### What Changed
- **GPU expert bucketing + unique-expert SIMT decode kernels (`T >= 6`):** parallel warp-scan prefix sum in `nemo_moe_bucket_experts_kernel`; w1 re-tuned to `block=128`, `launch_bounds(128,7)`; new unique w2 kernel with chunk-2 SMEM, 4 CTAs/SM and swizzled 16 KB `h` singleton fast path. Each active expert's master MXFP4 weights stream once for all routed tokens (7.5–10% byte reduction at B=8–10).
- **Tensor-core grouped MXFP4 prototype evaluated and pruned:** `mma.sync` BF16-expanded and `kind::mxf8f6f4` (`sm_121a`) packed microkernels reached `0.581 ms` best-case vs `0.56 ms` tuned SIMT w2; M=1–2 per expert wastes 87–94% of the M=16 tile and row-major weights need a full checkpoint repack to coalesce.
- **MTP-2 retained:** isolated B=1 512-token decode (`NEMO_NO_SUFFIX=1`) measured MTP-2 **63.6 tok/s** vs MTP-3 **50.1 tok/s**.
- **SparkModelBench concurrency (3 rounds, `--portable`):** C1 47.55, C2 71.92, C4 92.30, **C8 122.70 tok/s** (+5.9% vs v0.1.25); custom 10-stream wall run **C10 140.2 tok/s** (+6.7%). B8 client wall `16.41→15.45 s`, B10 `19.48→18.25 s`.

---

## `2026-12-20` — `v0.1.25` (commit `e5eb9ac`, NemoChonk 10 tiered slots + decode/prefill speedups)

### What Changed
- **10 tiered slots by default (`4×1M + 6×256K`, up to 12):** raises NemoChonk continuous batching from 8 to 10 concurrent sessions (~107 GiB on 128 GB Spark).
- **Decode:** higher-occupancy MXFP4 MoE GEMVs (`w1` 20→24 warps/SM, `w2` 16→32 warps/SM, ~232–234 GB/s), parallel block-wide sigmoid top-k router, vectorized wide residual read/write, and register-tiled Q2/BF16 LM-head screen (`M=1..16`) plus BF16 small-M GEMM to `M=16`.
- **Short-prompt prefill:** direct grouped MXFP4 prefill MoE for 24–128 token prompts (no per-layer host sync; master weights read once per active expert), reducing 48-token TTFT from ~403 ms to ~218 ms.
- **SparkModelBench (GB10 `sm_121`, `--portable`):** concurrency **C1 47.96 / C2 72.09 / C4 91.52 / C8 115.81 tok/s**; decode **53.1 code / 61.2 prose / 62.4 structured tok/s**; custom 10-stream wall run **C10 aggregate 131.4 tok/s**.
- **Artifacts:** `examples/games/` Midnight Manor multi-session demo; README/RUNNING updated for 10-slot defaults.

---

## `2026-12-15` — `v0.1.15` (commit `0a3fb6d`, Dual NVFP4/FP8 Dense & HC + Fused HC-Inject+RMSNorm + 16K Prefill + CUDA-Graphed Batched DFlash2)

![Tortoise SparkModelBench 7-Lane Progression (NVIDIA GB10)](sparkmodelbench_progress_gb10.png)

*(Vector source: [sparkmodelbench_progress_gb10.svg](sparkmodelbench_progress_gb10.svg), generator: [plot_sparkmodelbench.py](plot_sparkmodelbench.py))*

### What Changed
- **Dual-Resident `--dense-dtype dual` & `--hc-dtype dual` (now default for `Qwen4-35B-A3B`):** Stores both `Fp8Weight` (prefill `M > 8` & prompt-logprob NLL) and `Nvfp4Weight` (decode `M <= 8`), cutting decode DRAM traffic while preserving exact `8.0/8.0` FP8 NLL fidelity (`0.92606` overall NLL).
- **4-Warp Static-`M` NVFP4 HC `mix_down` + Selective `ld.global.cs.v4.u32`:** Upgraded `hc_mix_down_silu_inject_nvfp4_kernel` (`22.6 → 10.0 µs`, -22.5% vs FP8 HC) and added L2-bypass streaming loads to dense/HC decode kernels.
- **Fused 1-Pass `uint4` `hc_inject + group_rmsnorm` + 16K Prefill Chunks:** Eliminated 79 full-tensor `ws.hyper` passes/step and raised `MAX_PREFILL_BATCH_TOKENS` to `16384`, lifting 32K cold prefill to **`5,165 tok/s`** and 262K warm replay to **`4.95M tok/s`**.
- **Persistent CUDA-Graphed Batched DFlash2 (`draft_batch` + `verify_batch_dflash`, `B = 2..8`):** Eliminated `~4,300` ungraphed launches + `~340` `cudaMemcpyAsync` calls per step with canonical slot sorting and 2-hit capture gating, jumping `C4` to **`187.6 tok/s`** (+17.9% vs `v0.1.14`) and `C8` to **`222.9 tok/s`** (peak `234.4`).
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`, PR #105 merged):** **`69.4`** (**+2.0** vs `v0.1.14`'s `67.4`, **#16** of 38 engines) — **`10/12` RigMark Quality** (`21.7`, `go-worker-pool` PASS w/ `gofmt: true` in `42.6 s`), **`19.5/20.0` Fidelity** (`0.92606` NLL: `1.32760` short / `0.61719` 32K, `0` non-finite; `23/24` 2-hop needles in `363.3 s`), **`125.3` code (peak `146.4`) / `82.1` prose / `152.4` struct (peak `211.6`) tok/s** (`15/15` gates), **`5,119 / 5,165 / 5,057 / 4,823 / 4,375 tok/s` cold prefill** (`8K–262K`), **`31.54 s` staggered C4** (`-1.71 s` vs `v0.1.14`), **`114.7 C1 / 122.6 C2 / 187.6 C4 / 222.9 C8` agg tok/s**.

---

## `2026-12-15` — `v0.1.13` (commit `3ce6391`, Zero-Atomic MoE Down + 4-Warp HC + Fused GDN Backup/Rollback)

### What Changed
- **Zero-Atomic Grouped MoE Down-Projection (`moe_nvfp4_down_grouped_noatomic_kernel`) + coalesced L2 slot reduction:** removes `atomicAdd` contention and `cudaMemsetAsync` in the small-T grouped MoE path (`14.989 → 14.006 ms/step` microbench, bit-exact).
- **4-Warp/Row `hc_mix_down_silu_inject_fp8_kernel`:** raises occupancy (`5.4 → 21.7 warps/SM`), `0.984 → 0.657 ms` across 80 calls at `M=6`.
- **Fused in-kernel GDN SSM backup/rollback:** eliminates 60 `cudaMemcpy` calls (`240 MB` D2D traffic per verify+rollback step).
- **Zero-copy GPU HMM/ATS PLE gather rejected:** same binary `0f053b1` A/B showed `TORTOISE_PLE_GPU=0` CPU path faster (`119.6` vs `102.3` code, `77.2` vs `67.3` prose, `161.1` vs `142.5` C4, `220.5` vs `176.8` C8); removed from `v0.1.13`.
- **SparkModelBench 7-lane run (`v0.1.13`, `3ce6391`):** **121.6 code / 76.9 prose / 185.0 structured tok/s** (`4/5`, `5/5`, `5/5` gates); **C1 103.3 / C2 119.0 / C4 163.8 / C8 223.3 tok/s** aggregate; staggered C4 median **32.14 s**; cold prefill **4,986 / 5,037 / 4,924 / 4,703 / 4,239 tok/s** (8K–262K) with `0.02–0.07 s` replay; fidelity **0.92526** overall NLL (`1.32616` short / `0.61687` 32K, `0` non-finite); needles **24/24**; quality **8/12** (same failures as baseline: Go tasks hit 8,192 cap, `statement-redact` timeout, `security-boundary` refusal).
- **Artifacts:** `runs/tortoise-v0113-final-candidate` (decode, prefill, c4, quality) and `runs/tortoise-v0113-final-candidate-extra` (needles, fidelity, concurrency); both `errors: {}`.
- **Baseline (`runs/tortoise-v0112`):** `106.70` code / `74.49` prose / `177.27` structured tok/s; `128.11` C4 / `175.00` C8; fidelity `0.92438` overall NLL; `24/24` needles.

---

## `2026-12-14` — `v0.1.8` (commit `0a48fd2`, Zero-Scatter MoE Gather-Reduce + Pre-Quantized NVFP4 Gather + `HC_TILE=512`)

![Tortoise SparkModelBench 7-Lane Progression (NVIDIA GB10)](sparkmodelbench_progress_gb10.png)

*(Vector source: [sparkmodelbench_progress_gb10.svg](sparkmodelbench_progress_gb10.svg), generator: [plot_sparkmodelbench.py](plot_sparkmodelbench.py))*

### What Changed
- **Zero-Scatter Prefill MoE (`moe_gather_reduce_bf16_kernel`) + Once-Per-Layer Pre-Quantized NVFP4 Gather:** Replaced 6,000 per-expert `moe_scatter_add_f32_scaled` launches (which thrashed GB10's 24 MB L2 across 64 MB `moe_acc_f32`), 40× 64 MB memsets, and 40× `f32_to_bf16` launches with a single coalesced `moe_gather_reduce_bf16` per layer (`265 → 50 ms`) plus once-per-layer NVFP4 input quantization (`84 → 53 ms`), cutting 8K prefill MoE **2.3× (`740 → 321 ms`)**.
- **Wider L2-Tiled Hyper-Connection Prefill (`HC_TILE=512`):** Halves HC kernel launches while staying inside GB10's 24 MB L2 cache, keeping exact FP32 recurrent GDN prefill.
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`, PR #92):** **`68.4`** validated (`+0.2` vs `v0.1.6` even with `9/12` Quality; every speed pillar hit a new best) — **PERFECT `20.0 / 20.0` Fidelity** (`0.92482` overall NLL: `1.32614` short / `0.61609` 32K, `0` non-finite, **`24/24` 2-hop needles** in `396.6 s`), **`110.6` code (+22.3% vs `v0.1.6`) / `74.7` prose (+18.6%) / `170.2` structured (+34.8%) tok/s**, **`4,577–4,706` tok/s cold prefill** (`8K–64K`, `4,404` @ `128K`, `4,049` @ `262K`, replay up to **`4.59M tok/s`**), **`C4` `147.4` / `C8` `181.8 tok/s`**, **`32.83 s` staggered C4** (`-3.26 s` vs `v0.1.6`, `0.75–0.98 s` max gap).

---

## `2026-12-13` — `v0.1.7` (commit `bea42a6`, Adaptive DFlash2 `T=2..8` + Bank-Conflict-Free FP32 Q2 LM-Head + Coalesced FP8 HC)

![Tortoise SparkModelBench 7-Lane Progression (NVIDIA GB10)](sparkmodelbench_progress_gb10.png)

*(Vector source: [sparkmodelbench_progress_gb10.svg](sparkmodelbench_progress_gb10.svg), generator: [plot_sparkmodelbench.py](plot_sparkmodelbench.py))*

### What Changed
- **Bank-Conflict-Free Exact FP32 `q2_lmhead_screen_k2048_kernel`:** Preloads `x` transposed in SMEM (`s_x[M][32][32]`) with register-only 2-bit unpacking and exact FP32 accumulation (eliminating `M×` redundant weight unpacking and SMEM bank conflicts while preserving exact `10/12` RigMark Quality).
- **Coalesced FP8 Hyper-Connection Kernels (`hc_mix_up_streams_fp8` & `hc_mix_down_silu_inject_fp8`):** Static `M=1..8` dispatch, 2 warps/block for `mix_down` (`22.9 → 20.1 µs`), coalesced 128B loads + halved register footprint for `mix_up` (`27.5 → 18.4 µs`).
- **Confidence-Trimmed Adaptive DFlash2 (`B=1`, `T=2..8`):** Drafts `blk_sz=8` via CUDA Graph and dynamically trims verify width by cumulative top-16 draft softmax probability (`TORTOISE_DFLASH_TRIM_THRESH=0.25`) — short verify on prose, deep verify (`T=6..8`) on code and structured JSON.
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`):** **`69.2`** (`+1.0` vs `v0.1.6`, `+6.9` vs `v0.1.4`) — **PERFECT `20.0 / 20.0` Fidelity** (`0.92431` overall NLL: `1.32533` short / `0.61584` 32K, `0` non-finite, **`24/24` 2-hop needles**), **`10/12` RigMark Quality** (`4/4` coding incl. both Go `gofmt` checks), **`106.6` code (+17.9%) / `72.9` prose (+15.7%) / `178.5` structured (+41.3%) tok/s**, **`3,995–4,063` tok/s cold prefill** (`8K–64K`, `3,818` @ `128K`, `3,523` @ `262K`, replay up to **`4.25M tok/s`**), **`C4` `145.7` / `C8` `177.5 tok/s`**, **`35.12 s` staggered C4** (`0.82–0.98 s` gap).

---

## `2026-12-13` — `v0.1.6` (commit `f9d09c8`, Fixed DFlash2 + Hot-Vocab GPU Selector + cuBLASLt FP8 TC + L2-Tiled HC + 32-Aligned MoE)

![Tortoise SparkModelBench 7-Lane Progression (NVIDIA GB10)](sparkmodelbench_progress_gb10.png)

*(Vector source: [sparkmodelbench_progress_gb10.svg](sparkmodelbench_progress_gb10.svg), generator: [plot_sparkmodelbench.py](plot_sparkmodelbench.py))*

### What Changed
- **DFlash2 Next-Layer `attn_hc` Taps + Hot-Vocab GPU Selector + CUDA-Graphed Drafting:** Fixed DFlash2 target taps from raw `ws.hyper` mean at `[19,23,27,31,35]` to next-layer `attn_hc` pre-mixed readout (`ws.block_in`) at `[20,24,28,32,36]` (+42–53% acceptance), added a 64K hot-vocab FP8 draft LM head, FP8 `fc`, GPU-resident `CandidateSelector` kernel, per-`(slot, blk_sz)` CUDA-graphed drafting, DFlash2 prefix-cache snapshots, batched prefill tap capture, and `B=1..2` batched DFlash2 verify.
- **Native `cuBLASLt` FP8 Tensor-Core GEMM (`M >= 8` & `4*M < 3*K`):** Eliminates FP8→BF16 DRAM dequant on `C=8` and short prefill, boosting `C=8` aggregate decode from `162.7 → 175.7 tok/s` (+8.0%) and short prefill +38%.
- **L2-Tiled Hyper-Connection Prefill (`HC_TILE=256`) + Zero-Memset 32-Aligned NVFP4 MoE Prefill:** Keeps `hyper_norm` + `hc_mix_pre` inside GB10's 24 MB L2 cache and eliminates 20,480 per-chunk `cudaMemsetAsync` calls + `cuBLASLt` plan-cache misses, pushing 32K cold prefill over **4,028 tok/s** and cutting Staggered C4 wall time from `39.53 s → 36.09 s` (`-3.44 s`, `0.82 s` max gap).
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`, PR #89):** **`68.2`** (`+3.9` vs `v0.1.5`, `+5.9` vs `v0.1.4`) — **PERFECT `20.0 / 20.0` Fidelity** (`0.92455` overall NLL: `1.32435` short / `0.61701` 32K, `0` non-finite, **`24/24` 2-hop needles** in `456.2 s`), **`10/12` RigMark Quality** (`4/4` coding incl. both Go `gofmt` checks, `15/15` decode gates), **`90.4` code / `63.0` prose / `126.3` structured tok/s**, **`3,801–4,028` tok/s cold prefill** (`8K–64K`, `3,619` @ `128K`, `3,446` @ `262K`, replay up to `3.62M tok/s`), **`C8` aggregate `175.73 tok/s`**, **`36.09 s` staggered C4**.

### SparkModelBench 7-Lane Summary (`--dense-dtype fp8 --lm-head-dtype q2bf16 --hc-dtype fp8 --draft-k 3`)

| Pillar (Max) | `v0.1.4` (`62.3`) | `v0.1.5` (`64.3`) | `v0.1.6` (`68.2`) | Notes |
|---|---:|---:|---:|---|
| **Quality (25)** | `21.7` (`10/12`) | `18.3` (`8/12`) | **`21.7` (`10/12`)** | `4/4` coding incl. both Go `gofmt` checks + `15/15` gates |
| **Fidelity (20)** | `13.5` | **`20.0`** | **`20.0`** | `0.92455` NLL (`1.3244` short / `0.6170` 32K), `24/24` needles |
| **Staggered C4 (20)** | `12.1` (`35.26 s`) | `11.5` (`39.53 s`) | **`11.5` (`36.09 s`)** | `0.82 s` max gap, `Full streams: True` all rounds |
| **Prefill (15)** | `9.0` | `8.8` | **`9.0`** | `3,801–4,028 tok/s` cold (`8K–64K`), `3.62M tok/s` replay |
| **Decode (12)** | `3.5` | `3.4` | **`3.7`** | `90.4` code / `63.0` prose / **`126.3` structured** (`15/15`) |
| **Concurrency (8)** | `2.5` | `2.3` | **`2.4`** | C1 **`87.0`** / C2 **`97.8`** / C4 **`127.1`** / **C8 `175.7`** tok/s |

---

## `2026-12-13` — `v0.1.5` (commit `3bf62a4`, Hybrid FP8 Dense/HC + Q2/BF16 Rescore LM-Head + `--mtp 1`)

### What Changed
- **Mixed-Precision Linear & HC Paths:** Added `--dense-dtype fp8`, `--hc-dtype fp8`, and `--lm-head-dtype q2bf16` (2-bit group-64 screen + exact BF16 top-1024 + control-token rescore), fused FP8 small-M GEMM (`M=2..8`), and fused FP8 Hyper-Connection kernels.
- **CPU Suffix Automaton (`--suffix`):** O(1) amortized SAM-Decoding for copy-heavy coding-agent turns (up to `108.0 tok/s` with `--mtp 1 --suffix`).
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`):** **`64.30` (#24 / 37, `+2.0` vs `v0.1.4`)** — **PERFECT `20.0 / 20.0` Fidelity** (`0.92380` overall NLL: `1.32311` short / `0.61664` 32K, `0` non-finite, **`24/24` 2-hop needles**), `85.04` code / `73.76` prose / `90.58` structured tok/s (`15/15` gates), `3,562–3,782` tok/s cold prefill (`8K–128K`, `3,233` @ `262K`, replay up to `4.08M tok/s`), `C8` aggregate **`162.73 tok/s`**, `39.53 s` staggered C4, `8/12` RigMark Quality (`go-worker-pool` and `go-transfer-ledger` hit the 8K token cap).

### SparkModelBench 7-Lane Summary (`--dense-dtype fp8 --lm-head-dtype q2bf16 --hc-dtype fp8 --mtp 1`)

| Pillar | `v0.1.4` (`62.30`) | `v0.1.5` (`64.30`) | Notes |
|---|---:|---:|---|
| **Fidelity** | `13.5 / 20.0` | **`20.0 / 20.0`** | `0.92380` NLL (`1.3231` short / `0.6166` 32K), `24/24` needles |
| **Quality** | `21.7 / 26.0` (`10/12`) | `18.3 / 26.0` (`8/12`) | `go-worker-pool` & `go-transfer-ledger` hit 8K cap |
| **Staggered C4** | `12.1 / 15.0` (`35.26 s`) | `11.5 / 15.0` (`39.53 s`) | `Full streams: True` all rounds |
| **Prefill** | `9.0 / 9.0` | `8.8 / 9.0` | `3,562–3,782 tok/s` cold, `4.08M tok/s` replay |
| **Decode** | `3.5 / 10.0` | `3.4 / 10.0` | `85.0` code / `73.8` prose / `90.6` structured (`15/15`) |
| **Concurrency** | `2.5 / 10.0` | `2.3 / 10.0` | C1 `76.4` / C2 `92.2` / C4 `124.5` / **C8 `162.7`** tok/s |

---

## `2026-12-12` — `v0.1.4` (commit `1e2659e`, 8K Prefill + Fused FP4 TC MoE + Zero-Prefill-Penalty MTP-1)

### What Changed
- **Prefill (`v0.1.3` + `v0.1.4`):** Cached cuBLASLt FP4 plans, fixed activation scale (`0.125`), fused `w_gate_up` FP4 TC MoE GEMM, fused gather/silu+NVFP4 quantize kernels, 4:1 mean-pooled QSA indexer scoring, `8192`-token default prefill chunks, and removed the `2048`-token prefill cap under `--mtp` / `--draft-dir`.
- **Speculative Decode (`v0.1.4`):** CUDA-graphed `verify_block_k` for `T=2..=8`, configurable DFlash2 `--draft-k 3` (`T=4`), and `--mtp 1|2|3` with sub-chunked MTP K/V ingest.
- **SparkModelBench (`tp1-128gb`, `Qwen4-35B-A3B`, PR #82):** **`62.30` (#25 / 37)** — `86.8` code / `76.7` prose / `92.4` structured tok/s, `3,796–3,998` tok/s cold prefill (`8K–128K`, `3,433` @ `262K`), `24/24` 2-hop needles, `10/12` RigMark Quality, `35.26 s` staggered C4.

### 1. Cold Baseline (`1K in / 256 out`, `depth=0`, `--no-cache`, `--mtp 1`)

Raw output: [ti_curve_cold_1k_256.md](ti_curve_cold_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Prefill Total (tok/s) | Avg TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 69.27 ± 0.01 | 69.27 ± 0.01 | 70.00 | 1,146.49 | 831 |
| 2 | 47.95 ± 2.24 | **93.33 ± 6.76** | 97.00 | **1,468.84** | 1,181 |
| 3 | 39.43 ± 2.71 | 106.54 ± 0.66 | 120.00 | **1,711.71** | **1,265** |
| 4 | **33.68 ± 2.09** | **123.12 ± 4.29** | **136.33** | **1,946.99** | **1,365** |
| 6 | **26.41 ± 1.85** | **142.98 ± 2.57** | **161.67** | **2,176.86** | **1,700** |
| 8 | **22.00 ± 1.70** | **156.02 ± 4.13** | **181.00** | **2,314.08** | **2,029** |

### 2. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`, `--mtp 1`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 69.24 ± 0.14 | 69.24 ± 0.14 | 70.00 | **584** | **8,363** (`3,553 tok/s`) |
| 2 | 43.36 ± 2.67 | 81.50 ± 1.13 | 88.00 | **871** | **14,506** |
| 3 | 39.54 ± 2.17 | **109.18 ± 0.75** | 120.33 | **1,065** | **19,990** |
| 4 | **33.02 ± 2.16** | **118.72 ± 1.66** | **133.67** | **1,360** | **25,235** |
| 6 | **25.52 ± 1.90** | **136.00 ± 1.83** | **156.67** | **1,865** | **36,040** |
| 8 | **21.09 ± 1.57** | **147.31 ± 0.43** | **172.33** | **2,171** | **47,275** |

---

## `2026-12-12` — `feat/qsa-sparse-indexer` (commit `29c4cf3`, Native QSA Sparse Indexer + Tile-Grouped Sparse TC Prefill + 1M Context)

### What Changed
- **Native QSA Sparse Attention Indexer (`indexer_budget = 2048`, `indexer_compress_ratio = 4`):** Loaded `indexer.index_qk_proj`, `q_layernorm`, and `k_layernorm` across all 10 QSA layers; 4:1 FP8 compressed K cache + 1-block 4-pass 8-bit radix `Top-512` selector (CUDA-Graph safe, zero CPU sync) + sparse split-K decode.
- **Tile-Grouped Sparse QSA TC Prefill (`T > 8`):** 16-token query tiles score strictly-past compressed blocks and attend to `Top-512` past blocks (`2048` tokens) + local causal tail, lifting cold 128K prefill **+63%** (`1,386 → 2,261 tok/s`) and warm 128K `pp1024` TTFT **+72%** (`1,573 → 914 ms`).
- **Dynamic 1M Context (`--max-context 1048576`):** Scaled `idx_max_blocks` dynamically with `--max-context` (verified with 40.5K and 262K NIAH exact hits on a 1M-context server).

### 1. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) | Gain vs. Dense `30776b3` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **73.91 ± 0.03** | **73.91 ± 0.03** | **74.00** | **783** | 12,139 | **+21.0%** |
| 2 | **47.78 ± 3.32** | **88.85 ± 1.20** | **96.50** | **1,113** | 20,217 | **+18.5% avg / +17.7% peak** |
| 3 | **40.09 ± 2.93** | **107.55 ± 0.36** | **122.00** | **1,444** | 27,550 | **+24.5% avg / +24.9% peak** |
| 4 | **32.36 ± 2.50** | **113.79 ± 0.69** | **131.00** | **1,777** | 35,105 | **+22.2% avg / +22.8% peak** |
| 6 | **24.72 ± 2.20** | **126.93 ± 0.34** | **152.00** | **2,356** | 50,243 | **+22.4% avg / +22.9% peak** |
| 8 | **20.45 ± 2.03** | **137.19 ± 0.47** | **168.00** | **2,993** | 65,486 | **+27.4% avg / +27.0% peak** |

### 2. Ultra-Long Context Scaling (`64K` / `128K` / `256K` Warm + `1M`-Context Server)

| Context & Mode | Cold `ctx_pp` | Warm `pp1024` (TTFT) | Decode `tg256` (avg / peak) | Coherence / NIAH |
| :--- | ---: | ---: | ---: | :--- |
| **64K warm (`B=1, --mtp 0`)** | 1,831 tok/s (`32.4 s`) | 922 tok/s (`1,112 ms`) | **72.0 / 72.5 tok/s** (+40.6% vs dense) | Coherence PASSED |
| **64K warm (`B=1, --mtp 1`)** | 1,185 tok/s (`50.1 s`) | 803 tok/s (`1,294 ms`) | **75.2 / 75.5 tok/s** (+46.9% vs dense) | Coherence PASSED |
| **128K warm (`B=1, --mtp 0`, 1M server)** | **2,261 tok/s (`52.4 s`)** | **1,124 tok/s (`914 ms`)** | **69.3 / 70.0 tok/s** | Coherence PASSED |
| **128K warm (`B=4`, 4 agents, 512K total KV)** | 1,204 tok/s | 674 tok/s (`4,194 ms`) | **83.9 avg / 112.0 peak** (**27.4/agent**) | Coherence PASSED |
| **256K warm (`B=1, --mtp 0`, 1M server)** | **1,961 tok/s (`121.2 s`)** | **869 tok/s (`1,180 ms`)** | **66.0 / 66.0 tok/s** | Coherence PASSED |
| **NIAH @ 40.5K & 262K (`1M` server)** | 2,665 / 2,055 tok/s | — | — | **EXACT HIT (100%)** |

---

## `2026-12-12` — `perf/decode-hc-smallm-moe` (commit `30776b3`, fused HC + small-M GEMM + grouped MoE + m>=6 FP4 Tensor Cores)

### Environment & Configuration
- **Hardware:** NVIDIA DGX Spark — single NVIDIA GB10 (`sm_121`, 273 GB/s LPDDR5X)
- **Model:** `Qwen4-35B-A3B-NVFP4`
- **Engine command:**
  ```bash
  tortoise \
    --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
    --host 0.0.0.0 --port 8089 --max-context 262144 --max-slots 8
  ```
- **Benchmark harness:** `llama-benchy 0.4.1.dev1+ge9be34457` (`/v1/chat/completions`, `temperature=0`, `reasoning_effort="off"`, `--exact-tg`, `--runs 3 --warmup-runs 1`, latency mode `api`)
- **Coherence check:** `PASSED`

### Throughput–Interactivity Curve (`30776b3`)

![Tortoise Throughput-Interactivity Curve (NVIDIA GB10)](throughput_interactivity_gb10.png)

*(Vector source: [throughput_interactivity_gb10.svg](throughput_interactivity_gb10.svg), generator: [plot_ti_curve.py](plot_ti_curve.py))*

### 1. Cold Baseline (`1K in / 256 out`, `depth=0`, `--no-cache`)

Raw output: [ti_curve_cold_1k_256.md](ti_curve_cold_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Prefill Total (tok/s) | Avg TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 75.65 ± 0.14 | 75.65 ± 0.14 | 76.00 | 1255.29 | 744 |
| 2 | 48.25 ± 3.23 | 89.87 ± 0.64 | 97.33 | 1320.45 | 1,086 |
| 3 | 40.16 ± 2.65 | 110.64 ± 3.08 | 122.67 | 1656.45 | 1,321 |
| 4 | 33.43 ± 2.46 | 120.59 ± 5.18 | 135.67 | 1700.08 | 1,560 |
| 6 | 25.32 ± 1.99 | 134.86 ± 4.93 | 155.33 | 1759.14 | 2,075 |
| 8 | 20.97 ± 1.93 | 144.23 ± 3.66 | 171.33 | 1786.22 | 2,649 |

### 2. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) | TTFT Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 61.11 ± 0.08 | 61.11 ± 0.08 | 62.00 | 887 | 13,840 | **15.6×** |
| 2 | 40.39 ± 2.80 | 75.00 ± 0.25 | 82.00 | 1,339 | 23,047 | **17.2×** |
| 3 | 31.93 ± 2.62 | 86.41 ± 5.27 | 97.67 | 1,886 | 31,643 | **16.8×** |
| 4 | 26.18 ± 2.07 | 93.09 ± 2.86 | 106.67 | 2,228 | 40,139 | **18.0×** |
| 6 | 20.06 ± 1.85 | 103.67 ± 3.22 | 123.67 | 2,989 | 57,046 | **19.1×** |
| 8 | 16.11 ± 1.63 | 107.65 ± 0.33 | 132.33 | 3,804 | 74,525 | **19.6×** |

### 3. Extended Long-Context (`64K cached prefix + 1K delta / 256 out`, `depth=65536`, `B=1`)

| Mode | Cached Decode (`tg256`) | Cold 64K Decode (`ctx_tg`) | Cached TTFT (`1K delta`) | Cold 64K TTFT (`ctx_pp`) | TTFT Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `--mtp 0` (baseline) | **51.18 ± 0.16 tok/s** | 51.53 ± 0.05 tok/s | **1,121 ms** | **32.49 s** (1,825 tok/s) | **29.0×** |
| `--mtp 1` (`avg_accept` 1.63–1.98/2) | 49.04 ± 1.30 tok/s | **52.83 ± 3.06 tok/s** | 1,440 ms | 50.91 s (1,166 tok/s) | **35.4×** |

### 4. Speculative Decoding Comparison on GB10 (`B=1`, `temp=0`, 256 out)

| Workload | `--mtp 0` (baseline) | `--mtp 1` (CUDA-graphed `T=2`) | `--mtp 2` (CUDA-graphed `T=3`) | `--draft-dir` DFlash2 (`T=8`) |
| :--- | ---: | ---: | ---: | ---: |
| Rust code (`code_rust`) | 77.8 tok/s | **93.6 tok/s** (**1.20×**, `1.96/2`) | 89.2 tok/s (`2.42/3`) | 44.2 tok/s (`2.82/8`) |
| Structured JSON (`json_structured`) | 77.7 tok/s | 93.9 tok/s (1.21×, `1.98/2`) | **96.2 tok/s** (**1.24×**, `2.59/3`) | 60.3 tok/s (`3.61/8`) |
| Technical prose (`prose_explain`) | 76.9 tok/s | **82.9 tok/s** (**1.08×**, `1.78/2`) | 75.3 tok/s (`2.04/3`) | 32.7 tok/s (`2.09/8`) |
| `llama-benchy` book prose (`1K`, `B=1`) | 75.7 tok/s | **77.0 tok/s** (peak `78.0`) | — | — |

> **Recommendation:** Default remains `--mtp 0` (zero extra VRAM, maximum 4K-packed prefill & multi-agent throughput). Enable `--mtp 1` for solo `B=1` coding/JSON/tool-calling agents (`+20%` decode, up to **~94 tok/s** on GB10).

### Key Gains vs. `v0.1.1` (`399166d`)
- **Fused Hyper-Connections (`t <= 8`):** Fused `mix_down + scale + silu + block_inject` and 100%-occupied `mix_up + stream_mix` (fixing 24/32 idle lanes on `K=256`), lifting solo `B=1` decode **+9.0%** at 1K (`69.4 → 75.7 tok/s`) and **+10.3%** at 32K (`55.4 → 61.1 tok/s`).
- **Small-M NVFP4 GEMM + `m >= 6` Blackwell FP4 Tensor Cores + GPU-only small-batch grouped MoE (`2 <= t <= 8`):** Lifted `B=8` cold 1K decode **+8.5% avg / +6.4% peak** (`133.0 / 161.0 → 144.2 / 171.3 tok/s`), `B=6` 32K cached decode **+25.8% avg** (`82.4 → 103.7 tok/s`), and `B=8` 32K cached decode **+14.1% avg / +11.5% peak** (`94.3 / 118.7 → 107.7 / 132.3 tok/s`).

---

## `2026-12-12` — Head-to-Head (`30776b3`) vs. `lmsysorg/sglang:qwen4` (`a574b8c4d271`)

Same NVIDIA GB10 GPU, same `Qwen4-35B-A3B-NVFP4` weights (both without DFlash2 speculative decoding), same `llama-benchy` sweeps (`B = 1, 2, 3, 4, 6, 8`, `temp=0`, `enable_thinking=false`, `exact-tg=256`, `runs=3`, `warmup=1`).

![Tortoise vs SGLang Throughput-Interactivity Curve](tortoise_vs_sglang_gb10.png)

*(Vector source: [tortoise_vs_sglang_gb10.svg](tortoise_vs_sglang_gb10.svg); raw SGLang tables: [sglang_ti_curve_cold_1k_256.md](sglang_ti_curve_cold_1k_256.md), [sglang_ti_curve_cached_32k_1k_256.md](sglang_ti_curve_cached_32k_1k_256.md))*

### Cold `1K / 256` (`depth=0`, `--no-cache`)
| `B` | Tortoise Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **75.65** (**2.15×**) | 35.20 | **75.7 / 76.0** | 35.2 / 36.0 | 744 ms | **309 ms** |
| 2 | **48.25** (**1.41×**) | 34.31 | **89.9 / 97.3** | 68.6 / 70.0 | 1,086 ms | **610 ms** |
| 3 | **40.16** (**1.37×**) | 29.32 | **110.6 / 122.7** | 87.9 / 90.0 | 1,321 ms | **819 ms** |
| 4 | **33.43** (**1.11×**) | 30.03 | **120.6 / 135.7** | 120.1 / 121.3 | 1,560 ms | **1,033 ms** |
| 6 | **25.32** | 24.36 | 134.9 / **155.3** | **146.1** / 148.0 | 2,075 ms | **1,526 ms** |
| 8 | 20.97 | **23.73** | 144.2 / 171.3 | **189.7 / 192.0** | 2,649 ms | **2,035 ms** |

### Coding-Agent Cached `32K prefix + 1K delta / 256` (`depth=32768`, `--enable-prefix-caching`)

> **Verified SGLang `UnifiedRadixCache` behavior:** We reran the full `llama-benchy` 32K sweep on `lmsysorg/sglang:qwen4` (`a574b8c4d271`) with DGX Spark cookbook flags and confirmed in server logs that `UnifiedRadixCache` (`FULL` + `MAMBA`, `page_size=64`, 10.58 GB Mamba pool) was active. On a short probe (`tg=3` tokens generated), SGLang hit **`33,600` cached tokens** and dropped `B=1` TTFT from **7,615.5 ms → 304.5 ms** (25.0× speedup). However, on the full `llama-benchy` sweep where Phase 1 generates **`tg=256` tokens** before branching at the system prompt, SGLang logged **`#cached-token: 0`** on every inference request (`7.75 s` cold → `8.07 s` cached at `B=1`; `37.66 s` → `38.81 s` at `B=8`), whereas Tortoise's dedicated `sys_prefix_cache` snapshots explicitly at `system_prefix_len` and hits 100% of the time.

| `B` | Tortoise Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang Sweep TTFT *(`#cached-token: 0`)* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **61.11** (**1.82×**) | 33.63 | **61.1 / 62.0** | 33.6 / 34.0 | **887 ms** | 8,074 ms *(305 ms on `tg=3` check)* |
| 2 | **40.39** (**1.50×**) | 26.92 | **75.0 / 82.0** | 41.3 / 55.0 | **1,339 ms** | 13,703 ms |
| 3 | **31.93** (**1.64×**) | 19.48 | **86.4 / 97.7** | 35.3 / 60.0 | **1,886 ms** | 18,383 ms |
| 4 | **26.18** (**1.56×**) | 16.79 | **93.1 / 106.7** | 34.6 / 68.7 | **2,228 ms** | 22,218 ms |
| 6 | **20.06** (**1.70×**) | 11.79 | **103.7 / 123.7** | 32.3 / 73.0 | **2,989 ms** | 30,457 ms |
| 8 | **16.11** (**1.66×**) | 9.73 | **107.7 / 132.3** | 31.9 / 82.3 | **3,804 ms** | 38,805 ms |

---

## `2026-12-11` — Historical Baseline: `v0.1.1` (commit `399166d`, chunked & packed batched prefill)

### Environment & Configuration
- **Hardware:** NVIDIA DGX Spark — single NVIDIA GB10 (`sm_121`, 273 GB/s LPDDR5X)
- **Model:** `Qwen4-35B-A3B-NVFP4`
- **Engine command:**
  ```bash
  tortoise \
    --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
    --host 0.0.0.0 --port 8089 --max-context 262144 --max-slots 8
  ```
  *(Default batched prefill settings: `--prefill-batch-tokens 4096 --prefill-chunk-busy 2048 --prefill-share 1.0`)*
- **Benchmark harness:** `llama-benchy 0.4.1.dev1+ge9be34457` (`/v1/chat/completions`, `temperature=0`, `reasoning_effort="off"`, `--exact-tg`, `--runs 3 --warmup-runs 1`, latency mode `api`)
- **Coherence check:** `PASSED`

### Throughput–Interactivity Curve (`v0.1.1`)

![Tortoise Throughput-Interactivity Curve (NVIDIA GB10)](throughput_interactivity_gb10.png)

*(Vector source: [throughput_interactivity_gb10.svg](throughput_interactivity_gb10.svg), generator: [plot_ti_curve.py](plot_ti_curve.py))*

### 1. Cold Baseline (`1K in / 256 out`, `depth=0`, `--no-cache`)

Raw output: [ti_curve_cold_1k_256.md](ti_curve_cold_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Prefill Total (tok/s) | Avg TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 69.41 ± 0.05 | 69.41 ± 0.05 | 70.00 | 1358.77 | 767 |
| 2 | 46.52 ± 3.16 | 86.51 ± 0.13 | 94.00 | 1387.50 | 1,123 |
| 3 | 38.62 ± 2.90 | 103.16 ± 0.65 | 117.33 | 1622.15 | 1,495 |
| 4 | 33.05 ± 2.88 | 114.06 ± 0.21 | 134.00 | 1655.47 | 1,889 |
| 6 | 24.65 ± 2.16 | 130.41 ± 4.79 | 151.33 | 1839.51 | 2,323 |
| 8 | 19.68 ± 1.85 | 132.97 ± 1.26 | 161.00 | 1812.68 | 3,056 |

### 2. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) | TTFT Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.41 ± 0.05 | 55.41 ± 0.05 | 56.00 | 959 | 16,085 | **16.8×** |
| 2 | 36.81 ± 2.85 | 67.85 ± 0.82 | 74.67 | 1,520 | 26,809 | **17.6×** |
| 3 | 29.37 ± 3.34 | 75.49 ± 4.46 | 89.67 | 2,301 | 36,711 | **16.0×** |
| 4 | 24.71 ± 2.31 | 84.36 ± 0.50 | 101.33 | 2,623 | 46,220 | **17.6×** |
| 6 | 16.49 ± 2.70 | 82.44 ± 10.36 | 102.00 | 4,144 | 67,968 | **16.4×** |
| 8 | 14.35 ± 1.48 | 94.34 ± 1.02 | 118.67 | 4,589 | 86,619 | **18.9×** |

### Key Gains vs. `393e6f6` (`chat-api-bench-v1`)
- **Cold 1K prefill & decode:** Prefill jumped **+35–43%** (`1,007 → 1,359 tok/s` at `B=1`, `1,313 → 1,813 tok/s` at `B=8`), cutting TTFT by **282–528 ms** and lifting `B=8` aggregate decode from `118.2 / 148.0` to **133.0 avg / 161.0 peak tok/s** (+12.5% avg).
- **Cold 32K prefill:** Jumped **+61%** at `B=1` (`1,289 → 2,080 tok/s`, cutting cold 32K TTFT from `26.0 s → 16.1 s`) and cut `B=8` cold 32K TTFT from `119.5 s → 86.6 s`.
- **32K cached turn:** Solo cached TTFT dropped **30%** (`1,373 ms → 959 ms`), and `B=8` aggregate decode rose **+10.6%** (`85.3 → 94.3 avg`, `108.0 → 118.7 peak tok/s`).

---

## `2026-12-11` — Head-to-Head (`v0.1.1`) vs. `lmsysorg/sglang:qwen4` (`a574b8c4d271`)

Same NVIDIA GB10 GPU, same `Qwen4-35B-A3B-NVFP4` weights (both without DFlash2 speculative decoding), same `llama-benchy` sweeps (`B = 1, 2, 3, 4, 6, 8`, `temp=0`, `enable_thinking=false`, `exact-tg=256`, `runs=3`, `warmup=1`).

![Tortoise vs SGLang Throughput-Interactivity Curve](tortoise_vs_sglang_gb10.png)

*(Vector source: [tortoise_vs_sglang_gb10.svg](tortoise_vs_sglang_gb10.svg); raw SGLang tables: [sglang_ti_curve_cold_1k_256.md](sglang_ti_curve_cold_1k_256.md), [sglang_ti_curve_cached_32k_1k_256.md](sglang_ti_curve_cached_32k_1k_256.md))*

### Cold `1K / 256` (`depth=0`, `--no-cache`)
| `B` | Tortoise `v0.1.1` Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **69.41** (**1.97×**) | 35.20 | **69.4 / 70.0** | 35.2 / 36.0 | 767 ms | **309 ms** |
| 2 | **46.52** (**1.36×**) | 34.31 | **86.5 / 94.0** | 68.6 / 70.0 | 1,123 ms | **610 ms** |
| 3 | **38.62** (**1.32×**) | 29.32 | **103.2 / 117.3** | 87.9 / 90.0 | 1,495 ms | **819 ms** |
| 4 | **33.05** (**1.10×**) | 30.03 | 114.1 / **134.0** | **120.1** / 121.3 | 1,889 ms | **1,033 ms** |
| 6 | **24.65** | 24.36 | 130.4 / **151.3** | **146.1** / 148.0 | 2,323 ms | **1,526 ms** |
| 8 | 19.68 | **23.73** | 133.0 / 161.0 | **189.7 / 192.0** | 3,056 ms | **2,035 ms** |

### Coding-Agent Cached `32K prefix + 1K delta / 256` (`depth=32768`, `--enable-prefix-caching`)

> **Verified SGLang `UnifiedRadixCache` behavior:** We reran the full `llama-benchy` 32K sweep on `lmsysorg/sglang:qwen4` (`a574b8c4d271`) with DGX Spark cookbook flags and confirmed in server logs that `UnifiedRadixCache` (`FULL` + `MAMBA`, `page_size=64`, 10.58 GB Mamba pool) was active. On a short probe (`tg=3` tokens generated), SGLang hit **`33,600` cached tokens** and dropped `B=1` TTFT from **7,615.5 ms → 304.5 ms** (25.0× speedup). However, on the full `llama-benchy` sweep where Phase 1 generates **`tg=256` tokens** before branching at the system prompt, SGLang logged **`#cached-token: 0`** on every inference request (`7.75 s` cold → `8.07 s` cached at `B=1`; `37.66 s` → `38.81 s` at `B=8`), whereas Tortoise's dedicated `sys_prefix_cache` snapshots explicitly at `system_prefix_len` and hits 100% of the time.

| `B` | Tortoise `v0.1.1` Per-Agent | SGLang Per-Agent | Tortoise Total (Avg / Peak) | SGLang Total (Avg / Peak) | Tortoise TTFT | SGLang Sweep TTFT *(`#cached-token: 0`)* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **55.41** (**1.65×**) | 33.63 | **55.4 / 56.0** | 33.6 / 34.0 | **959 ms** | 8,074 ms *(305 ms on `tg=3` check)* |
| 2 | **36.81** (**1.37×**) | 26.92 | **67.9 / 74.7** | 41.3 / 55.0 | **1,520 ms** | 13,703 ms |
| 3 | **29.37** (**1.51×**) | 19.48 | **75.5 / 89.7** | 35.3 / 60.0 | **2,301 ms** | 18,383 ms |
| 4 | **24.71** (**1.47×**) | 16.79 | **84.4 / 101.3** | 34.6 / 68.7 | **2,623 ms** | 22,218 ms |
| 6 | **16.49** (**1.40×**) | 11.79 | **82.4 / 102.0** | 32.3 / 73.0 | **4,144 ms** | 30,457 ms |
| 8 | **14.35** (**1.47×**) | 9.73 | **94.3 / 118.7** | 31.9 / 82.3 | **4,589 ms** | 38,805 ms |

### Takeaways & Next Optimization Targets
- **Interactive single & low-batch decode (`B=1..4`):** Tortoise `v0.1.1` wins decisively on per-agent decode speed — **1.97× faster solo decode at 1K** (69.4 vs 35.2 tok/s), **1.63× faster solo decode at 32K** (55.4 vs 34.0 tok/s), and **~30s cold startup** vs SGLang's **~8m10s** cold start (157s weight load + CUDA graph / FlashInfer / TileLang JIT).
- **Prefix caching:** Both engines support hybrid GDN + KV prefix caching on `Qwen4-35B-A3B-NVFP4` (Tortoise via turn/system snapshots: `16.1s → 0.96s` at `B=1`; SGLang via `UnifiedRadixCache` `FULL+MAMBA`: `7.62s → 0.30s` at `B=1`).
- **Remaining optimization targets vs. SGLang:**
  1. **Prefill throughput (cold & cached delta):** SGLang reaches ~4,100–4,500 tok/s (~305 ms for 1K delta at 32K) vs Tortoise `v0.1.1`'s ~1,840–2,080 tok/s (~959 ms for 1K delta at 32K) via grouped MoE GEMMs + FlashInfer chunkwise-parallel GDN kernels.
  2. **High-batch short decode (`B=6..8`):** SGLang reaches 189.7 tok/s avg at `B=8` (short) vs Tortoise's 133.0 avg / 161.0 peak tok/s.

---

## `2026-12-11` — Historical Baseline: `chat-api-bench-v1` (base `393e6f6`)

### Environment & Configuration
- **Hardware:** NVIDIA DGX Spark — single NVIDIA GB10 (`sm_121`, 273 GB/s LPDDR5X)
- **Model:** `Qwen4-35B-A3B-NVFP4`
- **Engine command:**
  ```bash
  ./target/release/tortoise \
    --model-dir /home/einfachllm/models/Qwen4-35B-A3B-NVFP4 \
    --host 0.0.0.0 --port 8089 --max-context 262144 --max-slots 8
  ```
- **Benchmark harness:** `llama-benchy 0.4.1.dev1+ge9be34457` (`/v1/chat/completions`, `temperature=0`, `reasoning_effort="off"`, `--exact-tg`, `--runs 3 --warmup-runs 1`, latency mode `api`)
- **Coherence check:** `PASSED`

### Throughput–Interactivity Curve

![Tortoise Throughput-Interactivity Curve (NVIDIA GB10)](throughput_interactivity_gb10.png)

*(Vector source: [throughput_interactivity_gb10.svg](throughput_interactivity_gb10.svg), generator: [plot_ti_curve.py](plot_ti_curve.py))*

### 1. Cold Baseline (`1K in / 256 out`, `depth=0`, `--no-cache`)

Raw output: [ti_curve_cold_1k_256.md](ti_curve_cold_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Prefill Total (tok/s) | Avg TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.37 ± 0.21 | 67.37 ± 0.21 | 68.00 | 1006.90 | 1,049 |
| 2 | 44.77 ± 3.67 | 82.02 ± 0.67 | 90.67 | 1089.32 | 1,437 |
| 3 | 35.48 ± 3.57 | 93.83 ± 0.54 | 108.00 | 1173.05 | 1,769 |
| 4 | 30.48 ± 3.39 | 104.74 ± 0.78 | 124.00 | 1240.18 | 2,122 |
| 6 | 22.55 ± 2.74 | 113.27 ± 0.54 | 138.00 | 1288.86 | 2,848 |
| 8 | 17.94 ± 2.29 | 118.24 ± 0.17 | 148.00 | 1312.93 | 3,584 |

Reproduce:
```bash
HF_HOME=/tmp/hf_cache llama-benchy \
  --base-url http://127.0.0.1:8089/v1 \
  --model Qwen/Qwen4-35B-A3B-NVFP4 \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --pp 1024 --tg 256 --depth 0 \
  --concurrency 1 2 3 4 6 8 \
  --runs 3 --warmup-runs 1 --no-cache --exact-tg \
  --extra-body '{"temperature": 0, "reasoning_effort": "off"}' \
  --save-result benchmarks/ti_curve_cold_1k_256.md --format md
```

### 2. Coding-Agent Cached Prefix (`32K prefix + 1K delta / 256 out`, `depth=32768`, `--enable-prefix-caching`)

Raw output: [ti_curve_cached_32k_1k_256.md](ti_curve_cached_32k_1k_256.md)

| Concurrency (`B`) | Per-Agent Decode (tok/s) | Aggregate Avg Decode (tok/s) | Peak Decode (tok/s) | Cached TTFT (ms) | Cold 32K TTFT (ms) | TTFT Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.75 ± 2.82 | 52.75 ± 2.82 | 53.33 | 1,373 | 25,978 | **18.9×** |
| 2 | 36.75 ± 3.25 | 66.85 ± 0.64 | 74.67 | 1,739 | 38,589 | **22.2×** |
| 3 | 28.90 ± 3.06 | 75.94 ± 0.32 | 88.33 | 2,239 | 51,408 | **23.0×** |
| 4 | 23.17 ± 2.58 | 79.63 ± 0.68 | 94.67 | 2,769 | 63,263 | **22.8×** |
| 6 | 17.50 ± 2.21 | 87.38 ± 0.18 | 107.67 | 3,830 | 89,116 | **23.3×** |
| 8 | 12.98 ± 1.83 | 85.26 ± 4.13 | 108.00 | 5,206 | 119,504 | **22.9×** |

Reproduce:
```bash
HF_HOME=/tmp/hf_cache llama-benchy \
  --base-url http://127.0.0.1:8089/v1 \
  --model Qwen/Qwen4-35B-A3B-NVFP4 \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  --pp 1024 --tg 256 --depth 32768 \
  --concurrency 1 2 3 4 6 8 \
  --runs 3 --warmup-runs 1 --enable-prefix-caching --exact-tg \
  --extra-body '{"temperature": 0, "reasoning_effort": "off"}' \
  --save-result benchmarks/ti_curve_cached_32k_1k_256.md --format md
```

### Key Observations
- **Sweet spot:** `B = 1..4` delivers **30.5–67.4 tok/s/agent** at short context and **23.2–52.8 tok/s/agent** at 32K cached context.
- **32K KV-bandwidth saturation:** Aggregate decode peaks around `B=6` (**87.4 avg / 107.7 peak tok/s**) and plateaus at `B=8` (**85.3 avg / 108.0 peak tok/s**).
- **Logical vs. in-flight concurrency:** With coding agents spending ~65–75% of wall-clock time on tool execution (builds, tests, file I/O), `12–20` active logical agents map to `~4–6` simultaneous in-flight LLM slots, while idle agents remain warm in the 24 GiB turn prefix cache (`MAX_TURN_PREFIXES = 24`).

