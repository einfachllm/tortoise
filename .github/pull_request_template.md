## Summary

<!-- What does this PR change and why? For perf PRs, include the bottleneck/profiler breakdown. -->

## Sources

<!-- Link any repo, engine, paper or post this change takes a technique or code from, and say what you changed. Write "none" if not applicable. -->

- [ ] Every technique or piece of code taken from elsewhere is referenced above, and reused code keeps its license notices

## Verification

<!-- Exact build, test, and parity commands run (e.g. cargo test, TORTOISE_CUDA_CHECK=1, compute-sanitizer, golden parity / NLL / needles). -->

- [ ] `cargo build --release` and `cargo test` pass
- [ ] Parity / fidelity verified against `main` (no silent accuracy regression)
- [ ] CUDA safety checked (if touching `cuda/`: `TORTOISE_CUDA_CHECK=1`, `compute-sanitizer`, 0 register spills)

## Benchmarks (if performance-related)

<!-- Follow docs/BENCHMARKING.md and paste its report table here (base vs. change, same machine and --trial). -->

- [ ] Updated [`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md) with before → after results
- [ ] Checked guardrail metrics (B=1 decode, multi-slot concurrency, peak GPU RAM)

## Documentation

- [ ] Updated [`README.md`](README.md) and [`docs/RUNNING.md`](docs/RUNNING.md) if user-facing behavior, defaults, flags, models, or headline numbers changed (see [`AGENTS.md`](AGENTS.md))
- [ ] Kept changes focused (one logical fix, feature, or optimization per PR)
