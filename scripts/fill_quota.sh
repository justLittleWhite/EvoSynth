#!/usr/bin/env bash
# Quota-filling loop: synthesize tasks -> teacher rollout & verification ->
# count verified trajectories per capability bucket -> repeat until quotas are met.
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

FEEDBACK_DIR="${FEEDBACK_DIR:-$PROJECT/outputs/feedback/round_1}"
TARGET_TOTAL="${TARGET_TOTAL:-1250}"
WORK_DIR="${WORK_DIR:-$PROJECT/outputs/fill_round_1}"
TOOL_INFO="${TOOL_INFO:-$PROJECT/configs/mcp_pool.json}"
WORKERS="${WORKERS:-30}"
ROLLOUT_WORKERS="${ROLLOUT_WORKERS:-30}"
COMPANIONS="${COMPANIONS:-8}"
WORLD_SAMPLES_PER_INITIAL_WORLD="${WORLD_SAMPLES_PER_INITIAL_WORLD:-3}"
SEED_START="${SEED_START:-20281020}"
MARGIN="${MARGIN:-1.15}"
MAX_ROUNDS="${MAX_ROUNDS:-8}"

export EVOSYNTH_BANNED_SEEDS="${EVOSYNTH_BANNED_SEEDS:-$PROJECT/outputs/banned_seeds.json}"
export EVOSYNTH_PUBLISH_REBUILD_ATTEMPTS="${EVOSYNTH_PUBLISH_REBUILD_ATTEMPTS:-2}"

BASE_URL="${EVOSYNTH_BASE_URL:-}"
API_KEY_FILE="${EVOSYNTH_AGENT_API_KEY_FILE:-}"
MODEL="${SYNTHESIS_MODEL:-deepseek-v4-pro}"
WORLD_BASE_URL="${EVOSYNTH_WORLD_MODEL_URL:-$BASE_URL}"
WORLD_API_KEY_FILE="${EVOSYNTH_WORLD_MODEL_API_KEY_FILE:-$API_KEY_FILE}"
WORLD_MODEL="${EVOSYNTH_WORLD_MODEL:-$MODEL}"
ROLLOUT_MODEL="${INFER_MODEL:-$MODEL}"

exec python3 -m evosynth.feedback.fill_quota \
  --feedback-dir "$FEEDBACK_DIR" --target-total "$TARGET_TOTAL" --work-dir "$WORK_DIR" \
  --tool-info "$TOOL_INFO" --workers "$WORKERS" --rollout-workers "$ROLLOUT_WORKERS" \
  --companions "$COMPANIONS" --world-samples-per-initial-world "$WORLD_SAMPLES_PER_INITIAL_WORLD" \
  --seed-start "$SEED_START" --margin "$MARGIN" --max-rounds "$MAX_ROUNDS" \
  --base-url "$BASE_URL" --model "$MODEL" --api-key-file "$API_KEY_FILE" \
  --world-base-url "$WORLD_BASE_URL" --world-model "$WORLD_MODEL" \
  --world-api-key-file "$WORLD_API_KEY_FILE" --rollout-model "$ROLLOUT_MODEL" \
  "$@"
