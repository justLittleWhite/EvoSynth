#!/usr/bin/env bash
# Evaluation-driven feedback loop: failure diagnosis -> HCET evolution ->
# next-round capabilities and curriculum quotas.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$PROJECT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$PROJECT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT/.env"
  set +a
fi

# External evaluator output: normalized/records.jsonl or a run directory.
RECORDS=(
  "$PROJECT/outputs/evaluation/records.jsonl"
)
BASE_CAPABILITIES="${BASE_CAPABILITIES:-$PROJECT/outputs/capabilities.json}"
GEN_DIR="${GEN_DIR:-$PROJECT/outputs/task_gen}"
EXTRA_GEN_DIRS=()
TRAIN_SET=()
ROLLOUT_DIR="${ROLLOUT_DIR:-$PROJECT/outputs/rollout}"
LOG_PATH="${LOG_PATH:-}"
ROUND="${ROUND:-1}"
PREV_ROUND_DIR="${PREV_ROUND_DIR:-}"
OUT_DIR="${OUT_DIR:-$PROJECT/outputs/feedback/round_${ROUND}}"
WORKERS="${WORKERS:-8}"
BLIND="${BLIND:-1}"
BASE_URL="${JUDGE_BASE_URL:-}"
API_KEY_FILE="${FEEDBACK_API_KEY_FILE:-}"
MODEL="${JUDGE_MODEL:-}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  exec python3 -m evosynth.feedback.run --help
fi
if [[ ! -s "$API_KEY_FILE" ]]; then
  echo "API key file is missing or empty: $API_KEY_FILE" >&2
  exit 2
fi

cmd=(
  python3 -m evosynth.feedback.run
  --capabilities "$BASE_CAPABILITIES"
  --gen-dir "$GEN_DIR" "${EXTRA_GEN_DIRS[@]}"
  --out-dir "$OUT_DIR"
  --round "$ROUND"
  --workers "$WORKERS"
  --base-url "$BASE_URL"
  --model "$MODEL"
  --api-key-file "$API_KEY_FILE"
)
if [[ -n "${RECORDS[0]}" ]]; then cmd+=(--records "${RECORDS[@]}"); fi
if [[ ${#TRAIN_SET[@]} -gt 0 ]]; then cmd+=(--train-set "${TRAIN_SET[@]}"); fi
if [[ -n "$ROLLOUT_DIR" ]]; then cmd+=(--rollout-dir "$ROLLOUT_DIR"); fi
if [[ -n "$LOG_PATH" ]]; then cmd+=(--log-path "$LOG_PATH"); fi
if [[ -n "$PREV_ROUND_DIR" ]]; then cmd+=(--prev-round-dir "$PREV_ROUND_DIR"); fi
if [[ "$BLIND" == "1" ]]; then cmd+=(--blind); else cmd+=(--no-blind); fi

mkdir -p "$OUT_DIR"
exec "${cmd[@]}" "$@"
