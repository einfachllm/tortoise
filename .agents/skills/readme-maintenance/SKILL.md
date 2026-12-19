---
name: readme-maintenance
description: >-
  Keep Tortoise's README.md compact, scannable, and up to date on every release,
  new model addition, benchmark update, or user-facing change. Use whenever
  editing README.md or preparing a release.
---

# Tortoise README Maintenance

Follow these rules whenever updating `README.md` so it stays clean, compact, and easy to scan.

## 1. `## News` — Keep It Sparse
- Write **one short, plain-English line per release** (e.g., "Added `<Model>`", "Faster `<Model>` prefill (`+X%`) and decode (`+Y%`)").
- **Never** dump kernel implementation details, register counts, or full benchmark matrices into `News` — those belong in release notes, `benchmarks/PERFORMANCE_LOG.md`, or `docs/OPTIMIZATION_PLAYBOOK.md`.
- Keep only the **4–6 most recent releases** in `README.md`. Leave the footer link to GitHub Releases and `benchmarks/PERFORMANCE_LOG.md` for older history.

## 2. No Redundant `## Key Features` Section
- Do **not** add a separate `## Key Features` bullet wall. The intro paragraph, `## Performance` table, and `## Supported Models & Hardware` table already cover what Tortoise does without repeating it.

## 3. `## Performance` Table — Compact & Complete
- Include **all supported chat/coding models** as side-by-side columns in the main table.
- Keep rows concise and metric-focused (`Decode (B=1)`, `Multi-agent`, `Prefill (cold)`, `Context / Slots`, `GPU RAM`, `Quality`).
- Do **not** add subjective fluff rows like `Best for`, and avoid stuffing peak numbers, gate counts, or long parentheticals into cells.
- Keep non-chat utility models (such as `NVIDIA-Nemotron-3.5-Decision-8B`) in a concise 1–2 line callout right below the table.

## 4. Sync & Platform Accuracy
- Keep `src/cli.rs`, `src/main.rs`, and `README.md` in sync whenever defaults, env vars, or model recipes change.
- Always state supported platforms explicitly: Linux `aarch64` (DGX Spark `sm_121`), Linux `x86_64` (Blackwell `sm_120`), and WSL2 for Windows (no native Windows binary unless added).

## 5. Verification Checklist Before Pushing
1. Check `git diff README.md` to confirm no section grew bloated or repetitive.
2. Verify all relative links (`docs/`, `benchmarks/`, `assets/`) resolve cleanly.
3. Confirm every newly supported model appears in both `## Performance` and `## Supported Models & Hardware`.
