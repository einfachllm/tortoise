# Releasing

Releases are cut by pushing a `vX.Y.Z` tag. The [release workflow](../.github/workflows/release.yml)
then builds, verifies, signs and publishes. It refuses to publish a version that is not ready.

## Pipeline

```
tag push ─▶ verify ─────────▶ build (aarch64 sm_121, x86_64 sm_120) ─▶ gpu-smoke ─▶ publish
            release gate        cargo build --release --locked          optional,     SHA256SUMS,
            unit tests                                                  self-hosted    Cosign, provenance,
                                                                        GB10           notes from CHANGELOG
```

| Job | Fails when |
| :--- | :--- |
| `verify` | `scripts/release-check.sh` fails (below) or a unit test fails. |
| `build` | Either architecture fails to compile, or `Cargo.lock` is out of date (`--locked`). |
| `gpu-smoke` | Runs only if the repository variable `TORTOISE_GPU_RUNNER` is `true`. Fails on any `--selftest-prefill` or `scripts/gpu-smoke.sh` failure. When skipped, the release still publishes, so run the smoke test by hand (checklist below). |
| `publish` | Never runs if an earlier job failed. |

The [CI workflow](../.github/workflows/ci.yml) runs the same build and unit tests on every push and
pull request, plus `release-check.sh --consistency-only` and `shellcheck`.

## The release gate

`scripts/release-check.sh X.Y.Z` passes only if:

1. `Cargo.toml` **and** `Cargo.lock` carry `X.Y.Z` (0.1.4 shipped with a stale lock file);
2. `CHANGELOG.md` has a non-empty `## [X.Y.Z]` section, which becomes the release notes;
3. `benchmarks/PERFORMANCE_LOG.md` mentions `vX.Y.Z`, either as a measured entry or as an explicit
   `vX.Y.Z — not benchmarked: <reason>` line. Skipping benchmarks is allowed, but it has to be
   written down.

## Checklist

1. Move the `[Unreleased]` entries in `CHANGELOG.md` under `## [X.Y.Z] - YYYY-MM-DD` and add the
   compare link at the bottom.
2. Bump `version` in `Cargo.toml`, run `cargo build --release` and commit `Cargo.lock` too.
3. On the GB10:
   ```bash
   cargo test --release
   scripts/gpu-smoke.sh --model-dir "$MODEL" --draft-dir "$DRAFT" --selftest
   ```
   If the release touches kernels, buffers or the scheduler, also run it with `--long --sanitizer`.
4. Run the llama-benchy sweeps (commands in `PERFORMANCE_LOG.md`) and add the entry, or add the
   "not benchmarked" line and explain why.
5. `scripts/release-check.sh X.Y.Z`
6. Commit, then tag and push:
   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z
   ```

To rebuild an existing tag, run the workflow manually (`workflow_dispatch`) with that tag.

## Self-hosted GB10 runner (optional)

Register a runner on the DGX Spark with the labels `self-hosted`, `linux`, `ARM64`, `gb10`, then set
these repository variables (Settings → Secrets and variables → Actions → Variables):

| Variable | Value |
| :--- | :--- |
| `TORTOISE_GPU_RUNNER` | `true` (enables `gpu-smoke` in the release workflow) |
| `TORTOISE_MODEL_DIR` | path to `Qwen4-35B-A3B-NVFP4` on the runner |
| `TORTOISE_DRAFT_DIR` | optional: path to the DFlash2 drafter (adds the `--draft-dir` configurations) |

The [GPU smoke test workflow](../.github/workflows/gpu-smoke.yml) runs the same checks on any branch
on demand. Anyone who can push to a branch can run code on a self-hosted runner, so only enable it
on a private repository or with branch protection and required approval for workflow runs.
