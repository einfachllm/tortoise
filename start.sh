#!/usr/bin/env bash
# Start Tortoise with the recommended v0.1.6 settings (20/20 fidelity).
# Installed as `tortoise-start` by install.sh. Every setting can be overridden
# with an environment variable, e.g. `PORT=9000 tortoise-start`.
set -euo pipefail

BIN="${BIN:-$(command -v qwen4-engine || command -v tortoise || echo ./target/release/qwen4-engine)}"

# Model folders: ./ (repo checkout) first, then ~/models (README download location).
pick_dir() { for d in "$@"; do [[ -d "$d" ]] && { echo "$d"; return; }; done; echo "${@: -1}"; }
MODEL_DIR="${MODEL_DIR:-$(pick_dir ./Qwen4-35B-A3B-NVFP4 "$HOME/models/Qwen4-35B-A3B-NVFP4")}"
DRAFT_DIR="${DRAFT_DIR:-$(pick_dir ./Qwen4-35B-A3B-Dflash2 "$HOME/models/Qwen4-35B-A3B-Dflash2")}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8089}"
MAX_CONTEXT="${MAX_CONTEXT:-270336}"
MAX_SLOTS="${MAX_SLOTS:-8}"

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  cat >&2 <<EOF
Model not found in: $MODEL_DIR

Download it first (about 47 GB):
  hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4

Or point to an existing folder:
  MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 tortoise-start
EOF
  exit 1
fi

# Speed-up draft model (DFlash2) if downloaded, otherwise the built-in MTP-1.
SPEC_ARGS=(--mtp 1)
if [[ -f "$DRAFT_DIR/config.json" ]]; then
  SPEC_ARGS=(--draft-dir "$DRAFT_DIR" --draft-k "${DRAFT_K:-3}")
fi

echo "Starting Tortoise on http://localhost:$PORT/v1  (model: $MODEL_DIR)"
exec "$BIN" \
  --model-dir "$MODEL_DIR" \
  "${SPEC_ARGS[@]}" \
  --dense-dtype fp8 \
  --lm-head-dtype q2bf16 \
  --hc-dtype fp8 \
  --host "$HOST" \
  --port "$PORT" \
  --max-context "$MAX_CONTEXT" \
  --max-slots "$MAX_SLOTS" \
  "$@"
