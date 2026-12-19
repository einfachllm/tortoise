#!/usr/bin/env bash
# Backwards-compatible launcher for Tortoise (installed as `tortoise-start`).
# The primary CLI is now `tortoise` itself:
#   tortoise                     # Guided 6-step setup & launcher (model, context, slots, prefix cache, folder, network/port)
#   tortoise qwen4               # Start Qwen4-35B-A3B with its saved settings (`tortoise run qwen4` also works)
#   tortoise flash-next          # Start Qwen3.8-Flash-Next
#   tortoise nemochonk           # Start NemoChonk-Nano-95B (Mistral 5 Preview)
#   tortoise muse                # Start Muse-Glimmer-1.5-30B (Meta, DFlash2 block-16)
#   tortoise decision            # Start NVIDIA-Nemotron-3.5-Decision-8B
#   tortoise config muse         # Show / change a model's saved settings (--temperature 1.0, --reset, ...)
#   tortoise models              # List models & download status
#   tortoise doctor              # Check GPU, memory, disk, and port
# Per-model settings live in ~/.config/tortoise/config.json (or --config FILE / TORTOISE_CONFIG).
# With no arguments this script runs `tortoise`, which uses them; with raw flags it bypasses them.
set -euo pipefail

BIN="${BIN:-$(command -v tortoise || command -v qwen4-engine || echo ./target/release/qwen4-engine)}"

# When called with no extra raw flags, delegate straight to `tortoise` (which handles
# the interactive walkthrough as well as MODEL, MODEL_DIR, MODELS_DIR, HOST, PORT,
# MAX_CONTEXT, MAX_SLOTS, MTP, MAX_TOKENS, TEMPERATURE, TOP_P, EXPERT_CACHE_GB,
# TORTOISE_PREFIX_CACHE, TORTOISE_CONFIG, MUSE_*, NEMO_MAX_TOKENS_CAP, TORTOISE_NO_PROMPT, etc.).
if [[ $# -eq 0 ]]; then
  exec "$BIN"
fi

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
pick_dir() { for d in "$@"; do [[ -d "$d" ]] && { echo "$d"; return; }; done; echo "${@: -1}"; }

# --- Model catalog -----------------------------------------------------------
QWEN4_NAME="Qwen4-35B-A3B-NVFP4";        QWEN4_REPO="nvidia/Qwen4-35B-A3B-NVFP4"
DRAFT_NAME="Qwen4-35B-A3B-Dflash2";      DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
FLASH_NAME="Qwen3.8-Flash-Next-NVFP4";   FLASH_REPO="nvidia/Qwen3.8-Flash-Next-NVFP4"
FLASH_DRAFT_NAME="Qwen3.8-Flash-Next-DFlash2"; FLASH_DRAFT_REPO="incoai/Qwen3.8-Flash-Next-DFlash2"
DECISION_NAME="NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"; DECISION_REPO="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
NEMOCHONK_NAME="NemoChonk-Nano-95B-A7B-Preview"; NEMOCHONK_REPO="mistralai/NemoChonk-Nano-95B-A7B-Preview"
MUSE_NAME="Muse-Glimmer-1.5-30B-NVFP4";   MUSE_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MUSE_DRAFT_NAME="Muse-Glimmer-1.5-30B-NVFP4-assistant"; MUSE_DRAFT_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
model_dir_for() { pick_dir "./$1" "$MODELS_DIR/$1"; }
have_model() { # complete = config.json or params.json present and no unfinished download marker
  local d; d="$(model_dir_for "$1")"
  [[ ( -f "$d/config.json" || -f "$d/params.json" ) && ! -e "$d/.tortoise-downloading" ]]
}

# --- Interactive helpers (read from the terminal, also works under `curl | bash`) ---
INTERACTIVE=0
if [[ -z "${TORTOISE_NO_PROMPT:-}" ]] && { exec 3</dev/tty; } 2>/dev/null; then
  INTERACTIVE=1
fi
ask() { # ask "Question" default -> echoes answer
  local reply
  printf '%s ' "$1" >/dev/tty
  read -r -u 3 reply || reply=""
  echo "${reply:-$2}"
}
yes_no() { # yes_no "Question" Y|N
  local hint="[Y/n]"; [[ "$2" == N ]] && hint="[y/N]"
  local a; a="$(ask "$1 $hint" "$2")"
  [[ "${a,,}" == y* ]]
}

hf_cli() {
  if command -v hf >/dev/null 2>&1; then echo hf
  elif command -v huggingface-cli >/dev/null 2>&1; then echo huggingface-cli
  fi
}
ensure_hf_cli() {
  [[ -n "$(hf_cli)" ]] && return 0
  echo "The Hugging Face CLI (hf) is needed to download models."
  if [[ "$INTERACTIVE" -eq 1 ]] && yes_no "Install it now with 'pip install --user -U huggingface_hub'?" Y; then
    python3 -m pip install --user -U huggingface_hub || pip install --user -U huggingface_hub
    export PATH="$HOME/.local/bin:$PATH"
  fi
  [[ -n "$(hf_cli)" ]] || { echo "Error: hf CLI not available. Run: pip install -U huggingface_hub" >&2; exit 1; }
}
download_model() { # download_model <hf-repo> <folder-name> <size-label>
  ensure_hf_cli
  mkdir -p "$MODELS_DIR"
  echo ""
  echo "Downloading $1 ($3) to $MODELS_DIR/$2"
  echo "Free space in $MODELS_DIR: $(df -h --output=avail "$MODELS_DIR" 2>/dev/null | tail -1 | tr -d ' ')"
  echo "(Safe to interrupt with Ctrl+C — rerun tortoise-start to resume.)"
  mkdir -p "$MODELS_DIR/$2" && touch "$MODELS_DIR/$2/.tortoise-downloading"
  "$(hf_cli)" download "$1" --local-dir "$MODELS_DIR/$2"
  rm -f "$MODELS_DIR/$2/.tortoise-downloading"
}
status_of() { have_model "$1" && echo "downloaded" || echo "not downloaded"; }

# --- Guided setup: choose a model, download it if missing ---------------------
if [[ -z "${MODEL:-}" && -z "${MODEL_DIR:-}" && "$INTERACTIVE" -eq 1 ]]; then
  default=1
  if ! have_model "$QWEN4_NAME" && have_model "$FLASH_NAME"; then default=2; fi
  echo ""
  echo "Which model do you want to start?"
  printf '  1) Qwen4-35B-A3B       fast, recommended  ~47 GB   [%s]\n' "$(status_of "$QWEN4_NAME")"
  printf '  2) Qwen3.8-Flash-Next  larger model       ~136 GB  [%s]\n' "$(status_of "$FLASH_NAME")"
  printf '  3) NemoChonk-Nano-95B  Mistral 5 1M×4     ~64 GB   [%s]\n' "$(status_of "$NEMOCHONK_NAME")"
  printf '  4) Muse-Glimmer-1.5-30B Meta, reasoning    ~19 GB   [%s]\n' "$(status_of "$MUSE_NAME")"
  echo "  q) Quit"
  while true; do
    choice="$(ask "Choice [$default]:" "$default")"
    case "${choice,,}" in
      1|qwen4) MODEL=qwen4; break ;;
      2|flash-next) MODEL=flash-next; break ;;
      3|nemochonk|mistral5) MODEL=nemochonk; break ;;
      4|muse|muse-glimmer) MODEL=muse; break ;;
      q|quit|exit) echo "Bye. Run tortoise-start again any time."; exit 0 ;;
      *) echo "Please type 1, 2, 3, 4, or q." ;;
    esac
  done

  if [[ "$MODEL" == qwen4 ]]; then
    if ! have_model "$QWEN4_NAME"; then
      yes_no "Qwen4-35B-A3B is not downloaded yet. Download the weights now (~47 GB)?" Y \
        || { echo "Not downloading. Rerun tortoise-start when you're ready."; exit 0; }
      download_model "$QWEN4_REPO" "$QWEN4_NAME" "~47 GB"
      just_downloaded=1
    fi
    if [[ -n "${just_downloaded:-}" ]] && ! have_model "$DRAFT_NAME" && yes_no "Also download DFlash2 (recommended — makes answers 2x faster)?" Y; then
      download_model "$DRAFT_REPO" "$DRAFT_NAME" "small"
    fi
  elif [[ "$MODEL" == muse ]]; then
    if ! have_model "$MUSE_NAME"; then
      yes_no "Muse-Glimmer-1.5-30B is not downloaded yet. Download the weights now (~17 GB)?" Y \
        || { echo "Not downloading. Rerun tortoise-start when you're ready."; exit 0; }
      download_model "$MUSE_REPO" "$MUSE_NAME" "~17 GB"
      just_downloaded=1
    fi
    if [[ -n "${just_downloaded:-}" ]] && ! have_model "$MUSE_DRAFT_NAME" && yes_no "Also download the Muse DFlash2 drafter (recommended — ~4x faster answers)?" Y; then
      download_model "$MUSE_DRAFT_REPO" "$MUSE_DRAFT_NAME" "~1.8 GB"
    fi
  elif [[ "$MODEL" == nemochonk ]]; then
    if ! have_model "$NEMOCHONK_NAME"; then
      yes_no "NemoChonk-Nano-95B is not downloaded yet. Download the weights now (~64 GB)?" Y \
        || { echo "Not downloading. Rerun tortoise-start when you're ready."; exit 0; }
      download_model "$NEMOCHONK_REPO" "$NEMOCHONK_NAME" "~64 GB"
    fi
  else
    if ! have_model "$FLASH_NAME"; then
      yes_no "Qwen3.8-Flash-Next is not downloaded yet. Download the weights now (~136 GB)?" Y \
        || { echo "Not downloading. Rerun tortoise-start when you're ready."; exit 0; }
      download_model "$FLASH_REPO" "$FLASH_NAME" "~136 GB"
      just_downloaded=1
    fi
    if [[ -n "${just_downloaded:-}" ]] && ! have_model "$FLASH_DRAFT_NAME" && yes_no "Also download Flash-Next DFlash2 (recommended — faster decode & multi-agent)?" Y; then
      download_model "$FLASH_DRAFT_REPO" "$FLASH_DRAFT_NAME" "~1.2 GB"
    fi
  fi
  echo ""
fi

MODEL="${MODEL:-qwen4}"
if [[ -z "${MODEL_DIR:-}" ]]; then
  case "${MODEL,,}" in
    flash-next|flashnext|qwen3.8|qwen3.8-flash-next*) MODEL_DIR="$(model_dir_for "$FLASH_NAME")" ;;
    decision|nemotron-decision|nemotron-3.5-decision*) MODEL_DIR="$(model_dir_for "$DECISION_NAME")" ;;
    nemochonk|nemochonk-nano-95b*|mistral5|mistral-5) MODEL_DIR="$(model_dir_for "$NEMOCHONK_NAME")" ;;
    muse|muse-glimmer*) MODEL_DIR="$(model_dir_for "$MUSE_NAME")" ;;
    *) MODEL_DIR="$(model_dir_for "$QWEN4_NAME")" ;;
  esac
fi

if [[ ( ! -f "$MODEL_DIR/config.json" && ! -f "$MODEL_DIR/params.json" ) || -e "$MODEL_DIR/.tortoise-downloading" ]]; then
  cat >&2 <<EOF
Model not found (or download unfinished) in: $MODEL_DIR

Easiest: run \`tortoise-start\` in a terminal — it asks which model you want
and downloads it for you.

Download one of the supported models:
  Qwen4-35B-A3B (fast, ~47 GB):
    hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2

  Qwen3.8-Flash-Next (larger, ~136 GB):
    hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --local-dir ~/models/Qwen3.8-Flash-Next-NVFP4

  Muse-Glimmer-1.5-30B (Meta, ~19 GB with drafter):
    hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4
    hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ~/models/Muse-Glimmer-1.5-30B-NVFP4-assistant

Or point to an existing folder:
  MODEL_DIR=/your/folder tortoise-start
EOF
  exit 1
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8089}"

# Auto-detect Qwen3.8-Flash-Next (model_type: qwen4_exp), NemoChonk (params.json with gdp) or Muse (muse_glimmer)
IS_FLASH_NEXT=0
IS_NEMOCHONK=0
IS_MUSE=0
if [[ -f "$MODEL_DIR/params.json" ]] && grep -q '"gdp"' "$MODEL_DIR/params.json"; then
  IS_NEMOCHONK=1
elif [[ -f "$MODEL_DIR/config.json" ]] && grep -q '"model_type": *"muse_glimmer"' "$MODEL_DIR/config.json"; then
  IS_MUSE=1
elif [[ -f "$MODEL_DIR/config.json" ]] && grep -q '"qwen4_exp"' "$MODEL_DIR/config.json"; then
  IS_FLASH_NEXT=1
fi

if [[ "$IS_MUSE" -eq 1 ]]; then
  # Dense NVFP4 + DFlash2 block-16 drafter (sibling "<model>-assistant" folder), up to 16 continuous-batching slots.
  # Muse-only env: MUSE_REASONING_EFFORT (default xhigh), MUSE_TOP_K (default 64), MUSE_DRAFT_BLOCK (2..16), MUSE_NO_DRAFT=1.
  MAX_CONTEXT="${MAX_CONTEXT:-131072}"
  MAX_SLOTS="${MAX_SLOTS:-8}"
  DENSE_DTYPE="${DENSE_DTYPE:-nvfp4}"
  HC_DTYPE="${HC_DTYPE:-nvfp4}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-nvfp4}"
  PLE_DTYPE="${PLE_DTYPE:-auto}"
  KV_DTYPE="${KV_DTYPE:-fp8}"
  DRAFT_DIR="${DRAFT_DIR:-$(model_dir_for "$MUSE_DRAFT_NAME")}"
  SPEC_ARGS=()
  if [[ -f "$DRAFT_DIR/config.json" ]]; then
    SPEC_ARGS=(--draft-dir "$DRAFT_DIR")
  fi
  EXTRA_ARGS=()
elif [[ "$IS_NEMOCHONK" -eq 1 ]]; then
  MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
  MAX_SLOTS="${MAX_SLOTS:-4}"
  DENSE_DTYPE="${DENSE_DTYPE:-fp8}"
  HC_DTYPE="${HC_DTYPE:-fp8}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-q2bf16}"
  PLE_DTYPE="${PLE_DTYPE:-auto}"
  KV_DTYPE="${KV_DTYPE:-fp8}"
  SPEC_ARGS=(--mtp "${MTP:-2}")
  EXTRA_ARGS=()
elif [[ "$IS_FLASH_NEXT" -eq 1 ]]; then
  MAX_CONTEXT="${MAX_CONTEXT:-270336}"
  MAX_SLOTS="${MAX_SLOTS:-8}"
  DENSE_DTYPE="${DENSE_DTYPE:-dual}"
  HC_DTYPE="${HC_DTYPE:-dual}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-q2bf16}"
  PLE_DTYPE="${PLE_DTYPE:-fp8}"
  KV_DTYPE="${KV_DTYPE:-fp8}"
  DRAFT_DIR="${DRAFT_DIR:-$(model_dir_for "$FLASH_DRAFT_NAME")}"
  SPEC_ARGS=(--mtp "${MTP:-3}")
  if [[ -z "${MTP:-}" && -f "$DRAFT_DIR/config.json" ]]; then
    SPEC_ARGS=(--draft-dir "$DRAFT_DIR" --draft-k "${DRAFT_K:-3}")
  fi
  if [[ "${SUFFIX:-1}" != "0" ]]; then
    SPEC_ARGS+=(--suffix)
  fi
  EXTRA_ARGS=()
  if [[ -n "${EXPERT_CACHE_GB:-}" ]]; then
    EXTRA_ARGS+=(--expert-cache-gb "$EXPERT_CACHE_GB")
  fi
else
  MAX_CONTEXT="${MAX_CONTEXT:-270336}"
  MAX_SLOTS="${MAX_SLOTS:-8}"
  DENSE_DTYPE="${DENSE_DTYPE:-dual}"
  HC_DTYPE="${HC_DTYPE:-dual}"
  LM_HEAD_DTYPE="${LM_HEAD_DTYPE:-q2bf16}"
  PLE_DTYPE="${PLE_DTYPE:-nf4}"
  KV_DTYPE="${KV_DTYPE:-fp8}"
  DRAFT_DIR="${DRAFT_DIR:-$(model_dir_for "$DRAFT_NAME")}"
  SPEC_ARGS=(--mtp "${MTP:-1}")
  if [[ -z "${MTP:-}" && -f "$DRAFT_DIR/config.json" ]]; then
    SPEC_ARGS=(--draft-dir "$DRAFT_DIR" --draft-k "${DRAFT_K:-3}")
  fi
  if [[ "${SUFFIX:-1}" != "0" ]]; then
    SPEC_ARGS+=(--suffix)
  fi
  EXTRA_ARGS=()
fi

APP_MODEL="$(basename "$MODEL_DIR" | tr '[:upper:]' '[:lower:]')"
cat <<EOF

  ────────────────────────────────────────────────────────────────────
    Starting Tortoise with $(basename "$MODEL_DIR")
    Loading takes about 20–70 seconds. Tortoise is READY when you see
    a line with "listening on".

    Then connect your app (any OpenAI-compatible provider):
      Base URL:  http://localhost:$PORT/v1
      API key:   tortoise   (anything works)
      Model:     $APP_MODEL

    Keep this terminal open while you work. Stop with Ctrl+C.
  ────────────────────────────────────────────────────────────────────

EOF
exec "$BIN" \
  --model-dir "$MODEL_DIR" \
  "${SPEC_ARGS[@]}" \
  --dense-dtype "$DENSE_DTYPE" \
  --lm-head-dtype "$LM_HEAD_DTYPE" \
  --hc-dtype "$HC_DTYPE" \
  --ple-dtype "$PLE_DTYPE" \
  --kv-dtype "$KV_DTYPE" \
  --host "$HOST" \
  --port "$PORT" \
  --max-context "$MAX_CONTEXT" \
  --max-slots "$MAX_SLOTS" \
  --temperature "${TEMPERATURE:-0.7}" \
  --top-p "${TOP_P:-0.95}" \
  --default-max-tokens "${MAX_TOKENS:-4096}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
