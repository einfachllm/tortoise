## Summary

<!-- What does this PR change and why? For perf PRs, include the bottleneck/profiler breakdown. -->

## Verification

<!-- Exact build, test, and parity commands run (e.g. cargo test, TORTOISE_CUDA_CHECK=1, compute-sanitizer, golden parity / NLL / needles). -->

- [ ] `cargo build --release` and `cargo test` pass
- [ ] Parity / fidelity verified against `main` (no silent accuracy regression)
- [ ] CUDA safety checked (if touching `cuda/`: `TORTOISE_CUDA_CHECK=1`, `compute-sanitizer`, 0 register spills)

## Benchmarks (if performance-related)

<!-- Hardware (e.g. DGX Spark GB10 sm_121), model, exact flags, and before -> after median numbers. -->

- [ ] Updated [`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md) with before → after results
- [ ] Checked guardrail metrics (B=1 decode, multi-slot concurrency, peak GPU RAM)

## Documentation

- [ ] Updated [`README.md`](README.md) and [`docs/RUNNING.md`](docs/RUNNING.md) if user-facing behavior, defaults, flags, models, or headline numbers changed (see [`AGENTS.md`](AGENTS.md))
- [ ] Kept changes focused (one logical fix, feature, or optimization per PR)
