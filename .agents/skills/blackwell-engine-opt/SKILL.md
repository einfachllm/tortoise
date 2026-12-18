---
name: blackwell-engine-opt
description: >-
  Repeatable, profile-driven workflow for bringing up and optimizing LLM inference kernels,
  quantization schemes, speculative decoding, and continuous batching on NVIDIA Blackwell
  (DGX Spark GB10 sm_121 and sm_120) in Tortoise (qwen4-engine). Use when optimizing prefill,
  decode, concurrency, VRAM/KV cache, or bringing up a new model architecture.
---

# Blackwell LLM Engine Optimization Skill (`sm_121` / `sm_120`)

Use this runbook whenever optimizing prefill, decode, multi-stream concurrency, memory footprint, or bringing up a new model architecture in `qwen4-engine` (Tortoise). For concrete kernel patterns, quantization recipes, and pruned dead-ends, read [`docs/OPTIMIZATION_PLAYBOOK.md`](../../../docs/OPTIMIZATION_PLAYBOOK.md) and [`docs/EXPERIMENTS.md`](../../../docs/EXPERIMENTS.md).

---

## 1. Establish Roofline & Baseline First

Never optimize blind. Before editing any kernel or weight loader:

1. **Compute the hardware roofline** for **1× DGX Spark (GB10 `sm_121`)**:
   - Unified LPDDR5X DRAM bandwidth: **`273 GB/s` theoretical** (~`185–220 GB/s` sustained real-world).
   - Compute: **`~100 TFLOPS`** BF16 Tensor Core, **`172+ TFLOPS`** native MXFP8 (`VEC32_UE8M0`), **`340+ TFLOPS`** native NVFP4.
   - L2 Cache: **`24 MiB`** (design L2-resident tiles/weights to stay well below `16–20 MiB`).
   - SMs: **`48` SMs** (choose CTA counts that are multiples of `48` or `>= 192` for full occupancy).
2. **Calculate active bytes/token** (decode) and **FLOPs/chunk** (prefill) to find the theoretical floor:
   - `decode_floor_ms = active_weight_bytes / 273e9 * 1000`
   - Compare against measured `ms/step` — the gap is your real optimization headroom.
3. **Record an uninstrumented baseline** before changing anything:
   - Prefill: `NEMO_BENCH_PREFILL=32768` (or RigMark `prefill`)
   - Decode: `--selftest-prefill` + RigMark `decode` (`prose`, `code`, `structured`)
   - Concurrency: `C1 / C2 / C4 / C8`
   - Quality: SparkModelBench `fidelity` (NLL, `0` non-finite), `needles`, `quality`

---

## 2. Profile to Find the Top Bottlenecks

1. **Layer-group timing:**
   - NemoChonk: `NEMO_PROFILE=1` (breaks down `gdp_lin`, `gdp_rec`, `dsa`, `dense`, `moe_sh`, `moe_rt`, `lm`, `draft`, `verify`, `restore`).
   - Qwen4 / Flash-Next: `TORTOISE_PROFILE_PREFILL=1` or `nsys profile`.
2. **Register & SMEM audit (`ptxas`):**
   - Check register count, stack frame (`0 B` stack, `0` spills), and static+dynamic SMEM per CTA.
3. **Pick the Top 1–3 bottlenecks by wall-clock share** (ignore anything `< 5%` until the `> 20%` hotspots are crushed).
4. **Always benchmark the uninstrumented binary** (`NEMO_PROFILE=0` / no sync timers) for final wall-clock numbers.

---

## 3. Mandatory Blackwell (`sm_121` / `sm_120`) Guardrails

- **64 KiB SMEM/L1 carveout cliff:** Keep static + dynamic SMEM/CTA `<= 20,821 B` (3 CTAs/SM) or `<= 31,744 B` (2 CTAs/SM, incl. 1 KiB driver reserve) so L1 does not collapse from 64 KiB to 28 KiB.
- **Zero register spills:** Any local-memory spill kills LPDDR5X throughput. Prefer splitting warps (e.g., 4-warp `rS[32]` over 2-warp `rS[64]`) when register pressure exceeds ~96 regs/thread.
- **No `L2::cache_hint` with `cp.async.cg` under CUDA 13:** `ptxas` 13.x can emit odd uniform registers (`desc[UR1]`) → `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)` on `sm_90+`. Use plain `cp.async.cg.shared.global`.
- **Never 4-bit quantize BF16-trained linear-attention or dense weights:** On BF16-trained GDP/Dense/Shared layers, 4-bit NVFP4 triggers greedy repetition loops; keep them in `FP8` (lossless). Only use 4-bit (`NVFP4` / `MXFP4`) on natively 4-bit-trained weights or verified offline-quantized tables (like NF4 PLE Engram).
- **Check lane utilization:** Never leave warp lanes idle (e.g. `K=768` = 24 blocks of 32 → use 8-lane sub-warps × 3 blocks/lane = 0 idle lanes, not 32-lane warps with 8 idle lanes).
- **Watch `linear_fp8_nt` scratch limits:** Ensure wide prefill chunks (`T=4096+`) don't silently fall off the cuBLASLt FP8/MXFP8 Tensor Core path into scalar FP8 GEMV when `n*k*2 > scratch`.

---

## 4. Iterative A/B Verification Gate (One Change at a Time)

After **every** optimization step:

1. **Build & Check Parity:** Verify 100% greedy output parity on `--selftest-prefill` (and zero `NaN`/`Inf`).
2. **Measure Speed Delta:** Compare exact `ms/step`, `tok/s`, and `mtp_avg`/`df_avg`.
   - **Rule:** Gate decode changes on **both** `ms/step` AND speculative acceptance (`avg_accept`). A faster kernel with activation noise that drops acceptance can regress net `tok/s`.
3. **Prune Ruthlessly:** If an optimization does not measurably improve end-to-end wall-clock speed OR degrades NLL/quality, **revert it immediately** and document *why* it was pruned in `docs/EXPERIMENTS.md` so it isn't retried later.
4. **Full Quality Gate Before Release:** Run SparkModelBench `fidelity` (check `mean_nll` and `0` non-finite), `decode` (output gates + TTFT), `concurrency`, and `needles`/`quality` when attention/KV/tokenizer paths change.

---

## 5. Ship & Sync Checklist

Before finishing any optimization session or tagging a release:

1. **Stop all background servers** and verify `nvidia-smi` shows `0` GPU processes.
2. **Update `docs/EXPERIMENTS.md`** with exact before/after numbers for both kept and pruned ideas.
3. **Update `docs/OPTIMIZATION_PLAYBOOK.md`** if a new reusable technique or pitfall was discovered.
4. **Sync `README.md`, `start.sh`, and `src/cli.rs`** (mandatory per `AGENTS.md`: keep defaults, CLI flags, model recipes, and platform support explicit — Linux `aarch64` `sm_121`, Linux `x86_64` `sm_120`, WSL2, no native Windows binary).
5. **Install local binary** (`cp target/release/qwen4-engine ~/.local/bin/tortoise`), bump `Cargo.toml` if releasing, commit, push to `origin/main`, and tag `vX.Y.Z`.
