#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-$(command -v qwen4-engine || echo ./target/release/qwen4-engine)}"
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8089}"
MAX_CONTEXT="${MAX_CONTEXT:-270336}"
MAX_SLOTS="${MAX_SLOTS:-8}"

SPEC_ARGS=(--mtp 1)
if [[ -n "$DRAFT_DIR" && -d "$DRAFT_DIR" ]]; then
  SPEC_ARGS=(--draft-dir "$DRAFT_DIR" --draft-k "${DRAFT_K:-3}")
fi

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
