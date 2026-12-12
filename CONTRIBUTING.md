# Contributing

## Build

Needs Rust (stable), the CUDA 13.0 toolkit (`nvcc`, cudart, cuBLAS) and, to run the engine, a
Blackwell GPU. Building and unit tests do **not** need a GPU.

```bash
export CUDA_HOME=/usr/local/cuda          # default
export TORTOISE_CUDA_ARCH=sm_121          # default on aarch64; sm_120 on x86_64
cargo build --release
```

`.cargo/config.toml` builds with `-C target-cpu=native`. Set `RUSTFLAGS=""` for a binary you
want to copy to another machine (the release workflow does).

## Tests

Four layers, from cheapest to most expensive. Pick the ones your change can break.

| Layer | Command | GPU | Catches |
| :--- | :--- | :---: | :--- |
| Unit tests | `cargo test --release` | no | Host-side logic: response store, tool-call parsing, UTF-8 streaming, chat request options, CLI defaults vs. README. The GPU/CUDA code has no unit tests; it is covered by the next two layers. |
| Prefill selftest | `qwen4-engine --model-dir $MODEL --selftest-prefill` | yes | Batched (packed) prefill diverging from sequential prefill (same greedy first token, logit cosine above `MIN_COSINE` in `src/selftest.rs`). |
| GPU smoke test | `scripts/gpu-smoke.sh --model-dir $MODEL [--draft-dir $DRAFT] [--long] [--sanitizer]` | yes | Crashes, CUDA errors and broken API paths for every flag combination (`--mtp 0..3`, DFlash2, 8 slots, small busy chunks) with 3K and 32K prompts, concurrency, streaming, `previous_response_id`, `/v1/completions`, `/tokenize`. `--sanitizer` adds `compute-sanitizer memcheck`. |
| Benchmarks | llama-benchy sweeps in `benchmarks/PERFORMANCE_LOG.md` | yes | Performance regressions. |

Rules of thumb:

- **Kernel, buffer-size or chunk-size changes:** run the smoke test with `--sanitizer`. An
  out-of-bounds write often does not crash; memcheck finds it.
- **Scheduler changes:** logic that does not need the GPU is easiest to verify as a pure
  function with a unit test next to it.
- **New CLI flags:** add them to the README configuration table and to
  `cli_defaults_match_documentation` in `src/main.rs`.
- **Performance work:** add a `PERFORMANCE_LOG.md` entry with before/after numbers.

Unit tests live next to the code in `#[cfg(test)] mod tests` blocks (the crate is a single
binary, so there is no `tests/` directory).

## Pull requests

- CI must pass: build + unit tests on x86_64 and aarch64, `shellcheck`, version consistency.
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for user-visible changes.
- Say in the description which GPU layers (selftest, smoke, sanitizer, benchmarks) you ran.

Releases: see [`docs/RELEASING.md`](docs/RELEASING.md).
