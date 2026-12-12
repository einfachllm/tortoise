#!/usr/bin/env bash
# GPU smoke test: starts the engine once per flag combination and drives it over HTTP.
#
# Catches crashes, CUDA errors and broken API paths that unit tests cannot see
# (they run without a GPU). Needs a Blackwell GPU, the model, curl and python3.
#
#   scripts/gpu-smoke.sh --model-dir /models/Qwen4-35B-A3B-NVFP4 [options]
#
# Options:
#   --model-dir DIR    model checkpoint (or $TORTOISE_MODEL_DIR)            [required]
#   --draft-dir DIR    DFlash2 drafter; adds the --draft-dir configurations (or $TORTOISE_DRAFT_DIR)
#   --bin PATH         engine binary (default: target/release/qwen4-engine)
#   --port N           port to use (default: 18089)
#   --long             also send a 32K-token cold prompt per configuration
#   --sanitizer        run the default configuration under compute-sanitizer as well (slow)
#   --only NAME        run only the named configuration (see CONFIGS below)
#   --selftest         also run --selftest-prefill first
set -euo pipefail

MODEL_DIR="${TORTOISE_MODEL_DIR:-}"
DRAFT_DIR="${TORTOISE_DRAFT_DIR:-}"
BIN="target/release/qwen4-engine"
PORT=18089
LONG=0
SANITIZER=0
SELFTEST=0
ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --draft-dir) DRAFT_DIR="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --long) LONG=1; shift ;;
    --sanitizer) SANITIZER=1; shift ;;
    --selftest) SELFTEST=1; shift ;;
    --only) ONLY="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$MODEL_DIR" ]] || { echo "error: --model-dir (or TORTOISE_MODEL_DIR) is required" >&2; exit 2; }
[[ -x "$BIN" ]] || { echo "error: engine binary not found at $BIN (cargo build --release first)" >&2; exit 2; }
for tool in curl python3; do
  command -v "$tool" >/dev/null || { echo "error: needs $tool" >&2; exit 2; }
done

BASE="http://127.0.0.1:${PORT}"
LOG_DIR="$(mktemp -d -t tortoise-smoke.XXXXXX)"
SERVER_PID=""
FAILED=()
PASSED=()

# name|extra engine flags
CONFIGS=(
  "default|"
  "slots8|--max-slots 8"
  "busy512|--max-slots 4 --prefill-chunk-busy 512 --prefill-share 0.5"
  "mtp1|--mtp 1"
  "mtp2|--mtp 2"
  "mtp3|--mtp 3"
)
if [[ -n "$DRAFT_DIR" ]]; then
  CONFIGS+=("dflash-k3|--draft-dir $DRAFT_DIR" "dflash-k7|--draft-dir $DRAFT_DIR --draft-k 7")
fi

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup EXIT

log() { printf '[smoke] %s\n' "$*"; }

# A deterministic prompt of roughly N tokens (one short line is ~12 tokens).
make_text() {
  python3 - "$1" <<'PY'
import sys
n = int(sys.argv[1])
lines = []
i = 0
while len(lines) * 12 < n:
    i += 1
    lines.append(f"Line {i}: the scheduler packs prefill chunks so decode never stalls for long.")
print("\n".join(lines))
PY
}

# post PATH [TIMEOUT] < JSON -> prints body, fails on non-2xx or transport error.
# Bodies go through stdin: a 32K-token prompt is larger than the OS argument limit.
post() {
  curl -sS --fail-with-body --max-time "${2:-600}" -H 'Content-Type: application/json' --data-binary @- "${BASE}$1"
}

# jq-free JSON check: python expression over `r` (the parsed body) must be truthy
check() {
  local body="$1" expr="$2" what="$3"
  if ! python3 -c "import json,sys; r=json.load(sys.stdin); sys.exit(0 if ($expr) else 1)" <<<"$body" 2>/dev/null; then
    echo "check failed: $what" >&2
    echo "  body: ${body:0:400}" >&2
    return 1
  fi
}

chat_json() {
  # stdin = user text, $1 = max tokens, $2 = cache_prompt (true/false)
  python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"system","content":"You are a terse assistant."},{"role":"user","content":sys.stdin.read()}],"max_tokens":int(sys.argv[1]),"temperature":0,"reasoning_effort":"off","cache_prompt":sys.argv[2]=="true"}))' "$1" "$2"
}

# chat TEXT MAX_TOKENS CACHE [TIMEOUT]: one chat completion, prints the response body
chat() {
  chat_json "$2" "$3" <<<"$1" | post /v1/chat/completions "${4:-600}"
}

# chat_file FILE MAX_TOKENS CACHE [TIMEOUT]: same, with the user text read from a file
chat_file() {
  chat_json "$2" "$3" <"$1" | post /v1/chat/completions "${4:-600}"
}

start_server() {
  local name="$1"; shift
  local log="$LOG_DIR/$name.log"
  log "starting [$name]: $* (log: $log)"
  "$@" --model-dir "$MODEL_DIR" --host 127.0.0.1 --port "$PORT" --max-context 65536 >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 600); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server exited during startup" >&2; tail -n 30 "$log" >&2; return 1
    fi
    if curl -sf "${BASE}/health" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  echo "server did not become healthy in 600 s" >&2
  return 1
}

run_requests() {
  local name="$1" body
  body=$(curl -sSf "${BASE}/health")
  check "$body" "r['status']=='ok'" "health" || return 1

  # 1. short chat
  body=$(chat 'Say hello in one word.' 8 false) || return 1
  check "$body" "r['choices'][0]['message'].get('content') is not None and r['usage']['completion_tokens']>0" "short chat" || return 1

  # 2. ~3K-token cold prompt: longer than one 1024-token chunk and than the DFlash2 window
  local mid="$LOG_DIR/mid.txt"
  { make_text 3000; printf '\n\nSummarize the text above in one sentence.'; } >"$mid"
  body=$(chat_file "$mid" 32 false) || return 1
  check "$body" "r['usage']['prompt_tokens']>2500 and r['usage']['completion_tokens']>0" "3K cold prompt" || return 1

  # 3. same prompt again with prefix caching, then a different question on the same prefix
  body=$(chat_file "$mid" 32 true) || return 1
  { make_text 3000; printf '\n\nName one word from the text above.'; } >"$mid"
  body=$(chat_file "$mid" 16 true) || return 1
  check "$body" "r['usage']['completion_tokens']>0" "3K cached prompt" || return 1

  # 4. four concurrent requests (batched decode + packed prefill)
  local pids=() i
  for i in 1 2 3 4; do
    chat "Count from 1 to $((i + 5)), comma separated." 48 false >"$LOG_DIR/$name.c$i.json" &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "concurrent request $((i + 1)) failed" >&2; return 1; }
  done
  for i in 1 2 3 4; do
    check "$(cat "$LOG_DIR/$name.c$i.json")" "r['usage']['completion_tokens']>0" "concurrent request $i" || return 1
  done

  # 5. streaming chat ends with [DONE]
  local stream
  stream=$(curl -sS --fail-with-body --max-time 300 -N -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Write the word ok."}],"max_tokens":8,"temperature":0,"stream":true,"reasoning_effort":"off"}' \
    "${BASE}/v1/chat/completions") || return 1
  grep -q 'data: \[DONE\]' <<<"$stream" || { echo "check failed: stream did not end with [DONE]" >&2; return 1; }

  # 6. Responses API with previous_response_id
  body=$(post /v1/responses <<<'{"input":"Remember the number 7.","max_output_tokens":16,"temperature":0,"reasoning":{"effort":"none"}}') || return 1
  check "$body" "r['status'] in ('completed','incomplete')" "responses turn 1" || return 1
  local rid; rid=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])' <<<"$body")
  body=$(post /v1/responses <<<"{\"input\":\"Which number?\",\"previous_response_id\":\"$rid\",\"max_output_tokens\":16,\"temperature\":0,\"reasoning\":{\"effort\":\"none\"}}") || return 1
  check "$body" "r['status'] in ('completed','incomplete') and r['usage']['input_tokens_details']['cached_tokens']>=0" "responses turn 2" || return 1

  # 7. /tokenize + /v1/completions with token-ID prompt and echo logprobs
  body=$(post /tokenize <<<'{"prompt":"The capital of France is"}') || return 1
  check "$body" "r['count']>0 and len(r['tokens'])==r['count']" "tokenize" || return 1
  local toks; toks=$(python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["tokens"]))' <<<"$body")
  body=$(post /v1/completions <<<"{\"prompt\":$toks,\"max_tokens\":4,\"temperature\":0}") || return 1
  check "$body" "len(r['choices'])==1" "completions (token ids)" || return 1
  body=$(post /v1/completions <<<"{\"prompt\":$toks,\"max_tokens\":1,\"temperature\":0,\"echo\":true,\"logprobs\":1}") || return 1
  check "$body" "len(r['choices'])==1" "completions (echo logprobs)" || return 1

  # 8. optional 32K cold prompt
  if [[ "$LONG" == 1 ]]; then
    local big="$LOG_DIR/big.txt"
    { make_text 32000; printf '\n\nWhat is the first line number above?'; } >"$big"
    body=$(chat_file "$big" 16 false 1200) || return 1
    check "$body" "r['usage']['prompt_tokens']>30000 and r['usage']['completion_tokens']>0" "32K cold prompt" || return 1
  fi

  # the server must still be alive and must not have logged CUDA / panic errors
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died" >&2; return 1; }
  if grep -Eq 'panicked|illegal memory|CUDA error|cudaError|ERROR' "$LOG_DIR/$name.log"; then
    echo "server log contains errors:" >&2
    grep -E 'panicked|illegal memory|CUDA error|cudaError|ERROR' "$LOG_DIR/$name.log" | head -n 20 >&2
    return 1
  fi
}

run_config() {
  local name="$1"; shift
  if start_server "$name" "$@" && run_requests "$name"; then
    PASSED+=("$name"); log "PASS [$name]"
  else
    FAILED+=("$name"); log "FAIL [$name] (log: $LOG_DIR/$name.log)"
    echo "  --- last lines of the server log ---" >&2
    tail -n 15 "$LOG_DIR/$name.log" | sed 's/^/  /' >&2
  fi
  cleanup
}

if [[ "$SELFTEST" == 1 ]]; then
  log "running --selftest-prefill"
  if "$BIN" --model-dir "$MODEL_DIR" --selftest-prefill >"$LOG_DIR/selftest.log" 2>&1; then
    PASSED+=("selftest-prefill"); log "PASS [selftest-prefill]"
  else
    FAILED+=("selftest-prefill"); log "FAIL [selftest-prefill] (log: $LOG_DIR/selftest.log)"
    tail -n 20 "$LOG_DIR/selftest.log" >&2
  fi
fi

for entry in "${CONFIGS[@]}"; do
  name="${entry%%|*}"; flags="${entry#*|}"
  [[ -z "$ONLY" || "$ONLY" == "$name" ]] || continue
  # shellcheck disable=SC2086
  run_config "$name" "$BIN" $flags
done

if [[ "$SANITIZER" == 1 ]]; then
  command -v compute-sanitizer >/dev/null || { echo "error: compute-sanitizer not on PATH" >&2; exit 2; }
  run_config "sanitizer-default" compute-sanitizer --tool memcheck --error-exitcode 99 "$BIN"
  if [[ -n "$DRAFT_DIR" ]]; then
    # shellcheck disable=SC2086
    run_config "sanitizer-dflash" compute-sanitizer --tool memcheck --error-exitcode 99 "$BIN" --draft-dir "$DRAFT_DIR"
  fi
fi

echo
log "passed: ${PASSED[*]:-none}"
log "failed: ${FAILED[*]:-none}"
log "logs:   $LOG_DIR"
[[ ${#FAILED[@]} -eq 0 ]]
