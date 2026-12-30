# Repository Agent Rules

## Always Keep `README.md` Up to Date

- **Mandatory on every user-facing change or release:** Before finishing any task that changes features, supported models, CLI flags, default settings, platform/OS support, installation steps, or benchmark numbers (and always before tagging a release), review and update `README.md` so it stays accurate, concise, and beginner-friendly.
- **Follow the `readme-maintenance` skill:** Read and follow `.agents/skills/readme-maintenance/SKILL.md` whenever editing `README.md` (keep `News` sparse to 1 short line per release / last 4–6 releases, no redundant `Key Features` section, and a compact `Performance` table covering all chat/coding models).
- **Keep the CLI and `README.md` in sync:** Whenever defaults, environment variables, or model recipes change in `src/cli.rs` or `src/main.rs`, update `README.md` (and `docs/RUNNING.md`) in the same change.
- **Be explicit about platforms:** Clearly state supported OS/architectures (Linux `aarch64` DGX Spark `sm_121`, Linux `x86_64` Blackwell `sm_120`, and WSL2 for Windows — no native Windows binary unless one is actually added).

## SparkModelBench PR Rules (Protocol 6)

Whenever preparing or updating a submission PR for `Enntity/sparkmodelbench`:

- **Always run the exact downloaded public GitHub Release binary:** Download `tortoise-linux-aarch64.tar.gz` and `SHA256SUMS.txt` from the tagged GitHub release, verify the archive SHA-256, extract `tortoise`, and record **both** the archive SHA-256 and the extracted executable SHA-256 in `appliance.json`, `entry.json`, and the PR body. Never benchmark a local `cargo build` binary for a public release submission.
- **Always use Protocol 6 on clean `origin/main` with pinned submodules:** Sync `sparkmodelbench` to `origin/main`, confirm `upstream/rigmark` and `upstream/rigmark-quality` are clean at their pinned commits, and run `python3 run.py --protocol 6 --execution <file> --capabilities <profile> --build-revision <40-char-commit> --lanes decode prefill c4 quality needles fidelity concurrency --out runs/<fresh-dir>` in a single server session (0 restarts).
- **Verify every `execution.json` and `capabilities` claim against the released code *before* running:**
  - Never claim `/v1/chat/completions` accepts `logprobs`/`top_logprobs` or switches traced decode to full BF16 logits unless those fields actually exist in the released chat request struct (`src/nemochonk_api.rs` / `src/chat_completions.rs`). Explicitly separate `/v1/chat/completions` (ordinary decode path, `null` token traces if unsupported) from `/v1/completions` (`echo=true`, `logprobs>0` prompt NLL on the prefill path with full BF16 LM-head).
  - Check all upstream model capability controls (e.g., Qwen4 `preserve_thinking` request toggle, native 1M context vs `--max-context` or Axum's 2 MiB JSON body limit, `video` support) against the actual released code, and mark any partial/missing control as `"limited"` or `"unsupported"` upfront.
- **Never edit raw receipts after a run:** Keep `result.json`, `generation.json`, `capabilities.json`, `CARD.md`, and `SHA256SUMS` completely untouched. Metadata or disclosure corrections belong only in `entry.json` (followed by rebuilding `site/data/leaderboard.json`).
- **Resolve `leaderboard.json` merge conflicts cleanly:** Always recreate the PR branch from `origin/main` (`git checkout -B <branch> origin/main`), restore only `leaderboard/runs/<slug>`, rebuild `site/data/leaderboard.json`, and confirm only the new run directory + `site/data/leaderboard.json` are changed.
- **Run all required checks before opening or updating a PR:** `sha256sum -c SHA256SUMS`, `python3 -m leaderboard.capabilities leaderboard/runs/<slug>`, `python3 leaderboard/build.py --check --require-families --evidence-since origin/main`, `python3 -m unittest test_protocol.py test_preview.py`, and `node --test test_site.mjs`.
