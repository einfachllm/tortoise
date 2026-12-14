#!/usr/bin/env bash
# Start Tortoise with optimal defaults for Qwen4-35B-A3B or Qwen3.8-Flash-Next.
# Installed as `tortoise-start` by install.sh.
#
# Examples:
#   tortoise-start                          # Qwen4-35B-A3B-NVFP4 (default)
#   MODEL=flash-next tortoise-start         # Qwen3.8-Flash-Next-NVFP4 (full resident + MTP-3)
#   MODEL_DIR=/path/to/model tortoise-start # Auto-detects model architecture from config.json
set -euo pipefail

BIN="${BIN:-$(command -v qwen4-engine || command -v tortoise || echo ./target/release/qwen4-engine)}"
pick_dir() { for d in "$@"; do [[ -d "$d" ]] && { echo "$d"; return; }; done; echo "${@: -1}"; }

MODEL="${MODEL:-qwen4}"
if [[ -z "${MODEL_DIR:-}" ]]; then
  case "${MODEL,,}" in
    flash-next|flashnext|qwen3.8|qwen3.8-flash-next*)
      MODEL_DIR="$(pick_dir ./Qwen3.8-Flash-Next-NVFP4 "$HOME/models/Qwen3.8-Flash-Next-NVFP4")"
      ;;
    *)
      MODEL_DIR="$(pick_dir ./Qwen4-35B-A3B-NVFP4 "$HOME/models/Qwen4-35B-A3B-NVFP4")"
      ;;
  esac
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  cat >&2 <<EOF
Model not found in: $MODEL_DIR

Download one of the supported models:
  Qwen4-35B-A3B (fast, ~47 GB):
    hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2

  Qwen3.8-Flash-Next (larger, ~136 GB):
    hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4

Or point to an existing folder:
  MODEL_DIR=/your/folder tortoise-start
EOF
  exit 1
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8089}"

# Auto-detect Qwen3.8-Flash-Next (model_type: qwen4_exp) vs Qwen4-35B-A3B
IS_FLASH_NEXT=0
if grep -q '"qwen4_exp"' "$MODEL_DIR/config.json"; then
  IS_FLASH_NEXT=1
fi

if [[ "$IS_FLASH_NEXT" -eq 1 ]]; then
  MAX_CONTEXT="${MAX_CONTEXT:-65536}"
  MAX_SLOTS="${MAX_SLOTS:-4}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-fp8}"
  SPEC_ARGS=(--mtp "${MTP:-3}")
  EXTRA_ARGS=()
  if [[ -n "${EXPERT_CACHE_GB:-}" ]]; then
    EXTRA_ARGS+=(--expert-cache-gb "$EXPERT_CACHE_GB")
  fi
else
  MAX_CONTEXT="${MAX_CONTEXT:-270336}"
  MAX_SLOTS="${MAX_SLOTS:-8}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-q2bf16}"
  DRAFT_DIR="${DRAFT_DIR:-$(pick_dir ./Qwen4-35B-A3B-Dflash2 "$HOME/models/Qwen4-35B-A3B-Dflash2")}"
  SPEC_ARGS=(--mtp "${MTP:-1}")
  if [[ -f "$DRAFT_DIR/config.json" ]]; then
    SPEC_ARGS=(--draft-dir "$DRAFT_DIR" --draft-k "${DRAFT_K:-3}")
  fi
  EXTRA_ARGS=()
fi

echo "Starting Tortoise on http://localhost:$PORT/v1  (model: $MODEL_DIR)"
exec "$BIN" \
  --model-dir "$MODEL_DIR" \
  "${SPEC_ARGS[@]}" \
  --dense-dtype "${DENSE_DTYPE:-fp8}" \
  --lm-head-dtype "$LM_HEAD_DTYPE" \
  --hc-dtype "${HC_DTYPE:-fp8}" \
  --host "$HOST" \
  --port "$PORT" \
  --max-context "$MAX_CONTEXT" \
  --max-slots "$MAX_SLOTS" \
  "${EXTRA_ARGS[@]}" \
  "$@"
