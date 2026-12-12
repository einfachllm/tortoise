# Changelog

All notable changes to Tortoise (`qwen4-engine`). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Benchmark numbers for each release live in
[`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md).

The release workflow publishes the section for the tagged version as the GitHub release
notes, and refuses to release a version that has no section here (see
[`docs/RELEASING.md`](docs/RELEASING.md)).

## [Unreleased]

### Fixed
- **DFlash2 GPU out-of-bounds write (regression in 0.1.4).** 0.1.4 removed the 1024-token
  prefill cap for speculative decoding but left the DFlash2 ingest workspace sized for 1024
  rows, while up to 2048 rows (the drafter's sliding window) are now ingested at once. Any cold
  prompt longer than ~1K tokens with `--draft-dir` wrote past the buffer. The workspace is now
  sized for the full window, and `ingest_context` refuses inputs larger than its workspace
  instead of corrupting memory.
- `DELETE /v1/responses/{id}` left a stale entry in the eviction queue, so re-using the id
  could evict the new response early.
- `Cargo.lock` still carried version 0.1.3 in the 0.1.4 release.

### Added
- 41 unit tests (`cargo test`, no GPU needed): scheduler config clamping, prefix-cache
  matching and salts, DFlash2 ingest windows, MTP sub-chunking, response store eviction,
  tool-call XML parsing, streaming UTF-8 decoding, CLI defaults vs. documentation, FP8 LUT.
- `scripts/gpu-smoke.sh`: starts the engine for each flag combination (`--mtp 0..3`,
  `--draft-dir`, 8 slots, small busy chunks) and drives every API path with short, 3K and
  optional 32K prompts, concurrency, streaming and `previous_response_id`; optional
  `compute-sanitizer` run.
- CI workflow (build + tests on x86_64 and aarch64 for every push and pull request),
  release gate (`scripts/release-check.sh`), optional self-hosted GB10 smoke job, and
  release notes taken from this file.
- `--selftest-min-cosine` (default 0.99, previously a hard-coded 0.80 that contradicted the
  documented > 0.99 expectation).
- `/health` reports the engine `version`.
- Documentation: `docs/ARCHITECTURE.md`, `docs/RELEASING.md`, `CONTRIBUTING.md`, full CLI
  and API reference in the README.

## [0.1.4] - 2026-12-12

> Not benchmarked. Known issue: DFlash2 (`--draft-dir`) can corrupt GPU memory on prompts
> longer than ~1K tokens; fixed in the next release.

### Added
- `--draft-k` (1–7, default 3): number of DFlash2 draft tokens per verify step (was fixed at 7).
- `--mtp 3`: three-token native MTP drafting.
- CUDA-graphed speculative verify for every block size up to 8 (was ≤ 3).

### Changed
- MTP and DFlash2 requests prefill with the full chunk budget instead of 1024-token chunks.
  MTP feeds its head in 1024-token sub-chunks; DFlash2 only ingests the last 2048 prompt
  tokens (its sliding window).
- `verify_block_8` / `verify_block_8_stochastic` generalised to `verify_block_k[_stochastic]`.

## [0.1.3] - 2026-12-12

> Not benchmarked.

### Added
- `POST /v1/completions` with string or token-ID prompts, `cache_salt`, streaming and
  `echo` + `logprobs` (prompt logprobs).
- `POST /tokenize` (`/v1/tokenize`).

### Changed
- Prefill performance: cached cuBLASLt FP4 matmul plans, fused gate/up MoE kernel, fused HC
  norm + NVFP4 quantization, 4:1 QSA prefill scoring, 8K packed prefill chunks
  (`--prefill-batch-tokens` default 8192).

## [0.1.2] - 2026-12-12

### Added
- Native QSA sparse attention indexer (`budget=2048`, 4:1 compression) for decode and
  tile-grouped sparse prefill; `--max-context` up to 1M.
- Native Qwen4 MTP (`--mtp 1|2`) with CUDA-graphed verify; batched MTP-1 with stochastic
  rejection sampling for B ≤ 2.

### Changed
- Fused Hyper-Connections kernels, small-M NVFP4 GEMM, FP4 Tensor Cores for m ≥ 6,
  GPU-only small-batch MoE grouping. See PERFORMANCE_LOG (`30776b3`, `29c4cf3`).

## [0.1.1] - 2026-12-11

### Fixed
- Flush truncated tool calls and thinking when `max_output_tokens` is reached.

## [0.1.0] - 2026-12-11

First tagged release: OpenAI Responses and Chat Completions APIs, prefix caching
(system/tools and per-turn), chunked + packed batched prefill, CUDA-graphed continuous
batching, signed release archives for aarch64 (`sm_121`) and x86_64 (`sm_120`).

[Unreleased]: https://github.com/einfachllm/tortoise/compare/v0.1.4...HEAD
[0.1.4]: https://github.com/einfachllm/tortoise/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/einfachllm/tortoise/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/einfachllm/tortoise/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/einfachllm/tortoise/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/einfachllm/tortoise/releases/tag/v0.1.0
