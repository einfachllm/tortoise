# Contributing to Tortoise

Thanks for your interest in contributing to **Tortoise**! Whether you are fixing a bug, adding a model feature, or squeezing more throughput out of Blackwell Tensor Cores, this guide outlines how to build, test, benchmark, and submit changes.

---

## 1. Prerequisites & Supported Platforms

- **Platforms:** Linux `aarch64` (DGX Spark / GB10 `sm_121`), Linux `x86_64` (Blackwell `sm_120`), or WSL2 on Windows *(keep the repository and model weights on the Linux filesystem, not `/mnt/<drive>`)*.
- **Toolchain:** Rust `stable` and **NVIDIA CUDA Toolkit 13.0+** (`nvcc`, `cudart`, `cublas`/`cublasLt`).
- **GPU:** NVIDIA Blackwell (`sm_120` or `sm_121`).

```bash
git clone https://github.com/einfachllm/tortoise.git
cd tortoise
# Defaults to sm_121 on aarch64 and sm_120 on x86_64; override with TORTOISE_CUDA_ARCH if needed
cargo build --release
```

---

## 2. Code Layout

- `src/` — Rust server, OpenAI-compatible APIs, scheduler, CLI, and model architectures (`src/arch/`).
- `cuda/` — Blackwell CUDA kernels (`kernels.cu`, `muse.cu`, `nemochonk.cu`).
- `benchmarks/` — Versioned benchmark history ([`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)) and throughput-interactivity curves.
- `docs/` — Operational reference ([`docs/RUNNING.md`](docs/RUNNING.md)), benchmarking method ([`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)), and optimization techniques ([`docs/OPTIMIZATION_PLAYBOOK.md`](docs/OPTIMIZATION_PLAYBOOK.md)).

---

## 3. Quality, Correctness & Safety Gates

Every change must preserve numerical accuracy and stability:

1. **Compile cleanly:** `cargo build --release` and `cargo test` must pass without errors.
2. **CUDA safety (for kernel changes):**
   - Smoke-test with `TORTOISE_CUDA_CHECK=1` (sync-on-check debug mode).
   - Run `compute-sanitizer --tool memcheck` (and `--tool racecheck` when modifying shared memory or synchronization).
   - Check `ptxas -v` / `-Xptxas -warn-spills` to confirm **0 register stack spills** in hot kernels.
3. **Parity & fidelity:**
   - Verify exact or near-lossless parity against the baseline (e.g., golden logit cosine similarity / top-k match, greedy decode parity with and without speculation, NLL / needle checks, and mixed prefill+verify tests where applicable).
   - Do **not** silently relax tolerances, skip layers, or trade away accuracy unless the tradeoff is explicitly opt-in and documented.

---

## 4. Performance Changes & Updating `benchmarks/PERFORMANCE_LOG.md`

Before writing a kernel optimization, read [`docs/OPTIMIZATION_PLAYBOOK.md`](docs/OPTIMIZATION_PLAYBOOK.md) (especially §1 on roofline measurement and benchmark hygiene) and check its [negative results (§15)](docs/OPTIMIZATION_PLAYBOOK.md#15-negative-results-index) to avoid repeating approaches that already lost end-to-end.

**Do your own engineering:** don't just copy techniques from other repositories or inference engines.
- Start from a bottleneck you measured in Tortoise, and design the change for our kernels, models and hardware.
- Don't paste or lightly rewrite code from other engines, including through an AI agent.
- Learning from papers, vendor documentation and public ideas is fine. Credit the source in the PR, and explain what you changed and why it fits Tortoise.
- "Engine X does this" is not a reason to merge. You must be able to explain how the change works and show the gain with our benchmark method.

**Use the shared method:** follow [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) for the exact setup, commands and report template, so results from different contributors are comparable.

**Benchmarking rules:**
- Measure `main` and your change on the same machine with the pinned SparkModelBench commit, the same flags and the same `--trial`.
- Benchmark an **uninstrumented** `--release` binary (never quote `nsys` or `ncu` timings as throughput).
- Use a **fresh server/process** for each A/B configuration so caches, CUDA graphs, and allocator state do not leak across runs.
- Keep the machine quiet (especially on unified-memory DGX Spark, where disk I/O can evict `mmap`'d weights), warm up, run multiple trials, and report the median and spread.
- Measure both the **target regime** (e.g. cold prefill tok/s) and **guardrail metrics** (B=1 decode, multi-slot concurrency C4/C8, peak GPU RAM).

**Mandatory log update:**
- Any PR that meaningfully changes throughput, latency, memory footprint, or concurrency **must update [`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md)**:
  - Add or update the entry in the **Version History Summary** table (for releases or major milestones).
  - Add a dated section with: commit/label, hardware (`GB10 sm_121` / `sm_120`), exact model & flags, before → after numbers, and parity/fidelity gate results.
- If you also want to document a notable negative/reverted optimization with lessons learned, add a short row to [playbook §15](docs/OPTIMIZATION_PLAYBOOK.md#15-negative-results-index).

---

## 5. Keeping Documentation in Sync

Per [`AGENTS.md`](AGENTS.md):
- Whenever a change modifies CLI flags, default settings, environment variables, supported models, platform support, or headline benchmark numbers, update [`README.md`](README.md) and [`docs/RUNNING.md`](docs/RUNNING.md) in the **same PR**.
- Keep `README.md` compact and scannable (1 short line per release in `News`, compact `Performance` table covering all chat/coding models).

---

## 6. Submitting a Pull Request

1. Branch from `main` with a descriptive name (`fix/...`, `feat/...`, `perf/...`).
2. Keep PRs focused — one logical fix, feature, or optimization per PR so regressions are easy to isolate and bisect.
3. Include in your PR description:
   - **What & why:** problem statement or bottleneck identified (with profiler breakdown for `perf/` PRs).
   - **Verification:** exact commands run and parity/quality results.
   - **Benchmarks:** before → after numbers (and confirmation that [`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md) is updated if applicable).

---

## 7. Agentic & Automated Optimization PRs

AI agents and automated optimization loops are welcome as long as they follow the same engineering bar as human contributors:

- **Locked evaluator:** Never modify benchmark scripts, selftest tolerances, or quality gates to make a change appear faster or pass parity.
- **No copied engines:** Don't point an agent at another engine's source to port its kernels. The originality rules in §4 apply to agents too.
- **One hypothesis per commit/PR:** Keep each optimization isolated so gains and regressions can be attributed and bisected cleanly.
- **Measure → Gate → Keep/Revert:** Every iteration must pass build, CUDA safety, and parity gates *and* beat the baseline beyond noise on a fresh uninstrumented `--release` process before being kept.
- **Mandatory logs:** Record winning changes in [`benchmarks/PERFORMANCE_LOG.md`](benchmarks/PERFORMANCE_LOG.md) and notable rejected experiments in [playbook §15](docs/OPTIMIZATION_PLAYBOOK.md#15-negative-results-index) so future loops do not repeat dead ends.
- **Human-readable diffs:** Explain the roofline rationale (bytes, ALU, occupancy, or sync saved) in the PR description and disclose any quality/precision tradeoff explicitly.

---

## License

By contributing to Tortoise, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
