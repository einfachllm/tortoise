# Plan: Chunked & Batched Prefill

Status: **implemented** in v0.1.0 (phase 1 `c5167ea`, phase 2 `ba9e2e4`; defaults later raised to `--prefill-batch-tokens 8192`) · Kept for design history · Baseline: `chat-api-bench-v1` (`393e6f6`), see [`benchmarks/PERFORMANCE_LOG.md`](../benchmarks/PERFORMANCE_LOG.md)

## 1. Problem

The scheduler (`src/scheduler.rs`, step 2 "Admit all pending jobs") prefills each admitted job's **entire prompt synchronously** inside the admission loop, one job after another, before any decode step runs:

```
loop {
    admit job A -> prefill all of A (e.g. 32K tokens = ~26 s)   // every decoding agent is frozen
    admit job B -> prefill all of B                             // frozen again
    ...
    one batched decode step for all active jobs
}
```

The llama-benchy data shows exactly this:

| Symptom | Evidence |
| :--- | :--- |
| Prefill is serialized | Cold 32K TTFT at `B=8` = 119.5 s ≈ 26.0 s × 4.5 (mean wait of 8 jobs in a queue); 1K: 3.58 s ≈ 0.8 s × 4.5 |
| Decode stalls during prefill | `ctx_tg @ d32768` aggregate drops to 10–16 tok/s at `B≥2` |
| Avg ≪ peak decode | `B=8` 1K: 118 avg vs 148 peak; pure-decode upper bound is 175.8 |
| Prefill itself is slow | 1.0–1.3K tok/s for ~3B active params; FP4 tensor cores allow much more |

Root causes for slow prefill visible in `src/model.rs`:

- `run_moe` (T > 64 path) copies `topk_idx`/`topk_w` **to host every layer** (40 device→host syncs per chunk), sorts on CPU, then launches **up to 256 experts × 3 cuBLASLt GEMMs + gather/quantize/scatter per layer**. With `PREFILL_CHUNK = 1024`, that's on average 1024×8/256 = 32 rows per expert — tiny GEMMs, dominated by launch overhead.
- `gdn_recurrent_bf16_kernel` processes tokens **sequentially** (grid 4×32 = 128 blocks, loop over T) in 30 of 40 layers.

## 2. Goals

1. Decoding agents never stall for more than one prefill chunk (~tens of ms).
2. Several new requests are prefilled **together** in one forward pass.
3. Higher prefill tok/s via larger expert GEMMs and fewer host syncs.
4. Bit-for-bit (or within tolerance) identical outputs vs. the current sequential path.

Success metrics (llama-benchy, same commands as `PERFORMANCE_LOG.md`):

- `B=8` 1K cold: aggregate **avg** decode moves toward the 148 peak (target ≥ 140).
- 32K cached: `ctx_tg` aggregate no longer collapses to ~10 tok/s.
- Cold 32K TTFT at `B=8`: no longer ≈ 4.5× the `B=1` value.
- Prefill tok/s (1K, `B=1`) up meaningfully from ~1,000 (phase 4).

## 3. Phases

### Phase 0 — Baseline & safety net (½ day)

- **Golden test:** for ~5 fixed prompts (short, 4K, 32K), dump greedy tokens (256) and last-token logits from the current sequential `forward_chunk` path. Every later phase must reproduce the tokens exactly and the logits within a small tolerance (FP4 accumulation order can change).
- **Profile once** with `nsys profile` on a 1K and a 32K prefill to confirm where prefill time goes (MoE launches/syncs vs. GDN recurrence vs. attention). This decides the order of phase 4.
- Script the two llama-benchy sweeps (`benchmarks/run_ti_curve.sh`) so each phase gets a row in `PERFORMANCE_LOG.md`.

### Phase 1 — Chunked prefill interleaved with decode (scheduler only, ~1–2 days)

No kernel changes. Biggest latency win per line of code.

- Split `ActiveJob` into a state machine:
  ```rust
  enum JobPhase {
      Prefilling { off: usize, t0: Instant, want_sys_snap: bool, use_dflash: bool },
      Decoding  { next_tok: i32, decode_t0: Instant, .. },
  }
  ```
- Admission (step 2) only picks a slot, restores the prefix cache snapshot and pushes the job as `Prefilling { off: prefix_matched }`. **No forward pass in admission.**
- Each scheduler iteration:
  1. One batched decode step for all `Decoding` jobs (unchanged code path, CUDA graphs intact).
  2. Spend a **prefill token budget** (new flag `--prefill-budget`, default 512–1024) on `Prefilling` jobs: one `forward_chunk` per job, shortest-remaining-first, so short requests don't wait behind a 32K prompt.
  3. Jobs whose prefill finished: sample first token, do system/turn snapshot insertion (move the existing logic), switch to `Decoding`.
- Keep the per-chunk cancellation check (`token_tx.is_closed()`).
- Edge cases: `want_sys_snap` chunk boundary at `system_prefix_len`; DFlash ingest per chunk; snapshotting must happen before the slot's cache is touched by anything else (it isn't — one slot per job).

Expected: decode stalls bounded by one chunk; TTFT for short requests independent of long ones. Total prefill throughput unchanged.

### Phase 2 — Multi-sequence (varlen) batched prefill (~1 week)

Add `Qwen4Model::forward_prefill_batch(ws, &mut [&mut SessionCache], &[&[i32]])` that packs chunks from several sequences into one `[T_total]` token batch with `cu_seqlens` (prefix sums of chunk lengths) and per-sequence start positions.

Per-op changes in `execute_forward_ops`:

| Op | Change |
| :--- | :--- |
| Embedding, hyper-connections, RMSNorms, all NVFP4/BF16 linears, shared expert | None — token-wise, just use `T_total` |
| Routed MoE | None functionally; more tokens per expert → larger GEMMs (the actual prefill speedup) |
| PLE n-gram embeddings (host) | Compute per sequence with its own `ple_prev_tokens`, concatenate |
| PLE dilated conv1d | New varlen kernel: per-seq conv state pointer + `cu_seqlens` |
| GDN causal conv1d | New varlen kernel: per-seq `conv_state` pointer + `cu_seqlens` |
| GDN recurrence | Varlen kernel: `grid(4, 32, num_seqs)`, each block loops over its own range and its own `ssm_state` — also gives 8× more blocks than today |
| QSA RoPE + FP8 KV write | Per-token position array + per-token (or per-seq) cache pointers |
| QSA attention | Varlen version of `qsa_flash_prefill_fp8_gqa8_tc_kernel`: grid over (seq, q-tile), causal within the seq, reading that seq's KV cache |
| LM head | Gather the last row of each seq → `linear_nvfp4_nt(num_seqs, lm_head)` → reuse `sample_batch_*` |

Reuse the existing `batch_ptrs_dev` pointer-table pattern from `decode_batch_slots`. `Workspace::max_t` becomes the total token budget (buffers are already sized by `max_t`).

Scheduler: the phase-1 prefill budget now fills one packed batch across all `Prefilling` jobs instead of one job at a time.

### Phase 3 — Mixed batches (decode + prefill in one forward) (~3–5 days, optional)

Decode tokens are just sequences of length 1 in the varlen batch, so one forward serves both. This removes the separate decode step while prefills are running.

- Use the existing CUDA-graphed `decode_batch_slots` when there is **no** pending prefill (keeps the fast path at 175.8 tok/s).
- Use the mixed varlen forward when there is. Decide by benchmark whether this beats phase 1+2's "decode step + prefill step" alternation; with MoE weights read once per step it usually does.
- Note the `t <= 64` MoE branch: mixed batches will often cross it — check both paths in the golden test.

### Phase 4 — Prefill kernel efficiency (independent, in profiler order)

1. **GPU-side MoE routing:** replace `copy_to_host` + CPU counting sort with a device histogram + prefix-sum + permute kernel. Removes 40 host syncs per forward and makes the prefill path CUDA-graph capturable.
2. **Grouped expert GEMM:** one grouped NVFP4 GEMM launch per projection (CUTLASS grouped GEMM or a cuBLASLt grouped API if available for FP4) instead of a loop over up to 256 experts. Fuse gather + quantize where possible.
3. **Chunkwise-parallel GDN:** replace the token-sequential recurrence with the chunked gated-delta-rule formulation (intra-chunk via tensor-core matmuls, inter-chunk state passing), as used by flash-linear-attention.

## 4. Testing

- Golden test (phase 0) runs in CI-style `cargo test --release -- --ignored golden` on the Spark.
- Batched-vs-sequential equivalence: prefill N sequences with `forward_prefill_batch` and individually with `forward_chunk`; compare final caches (KV, conv, SSM state) and logits.
- Fuzz the scheduler: random arrival times, lengths 1–64K, cancellations mid-prefill, `previous_response_id` restores.
- Re-run both llama-benchy sweeps per phase and append to `PERFORMANCE_LOG.md`.

## 5. Recommended order

1. Phase 0 → **Phase 1** (largest user-visible win, scheduler-only)
2. Phase 4.1 (GPU routing, small and self-contained)
3. Phase 2 (batched prefill)
4. Phase 4.2 / 4.3 / Phase 3 based on profiler results
