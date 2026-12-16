#!/usr/bin/env bash
# EvoSynth task synthesis. Configuration may be provided in .env or the
# environment; command-line arguments are appended and override defaults.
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

CAPABILITIES="${CAPABILITIES:-$PROJECT/outputs/capabilities.json}"
COUNT="${COUNT:-5000}"
SEED_START="${SEED_START:-20260806}"
WORKERS="${WORKERS:-90}"
WORLD_SAMPLES_PER_INITIAL_WORLD="${WORLD_SAMPLES_PER_INITIAL_WORLD:-3}"
OUTPUT_DIR="${EVOSYNTH_OUTPUT_ROOT:-$PROJECT/outputs/task_gen}"

TOOL_INFO="${TOOL_INFO:-$PROJECT/configs/mcp_pool.json}"
COMPANIONS="${COMPANIONS:-8}"
SERVERS=()
CURRICULUM_JSON="${CURRICULUM_JSON:-}"
LOG_PATH="${LOG_PATH:-}"
BASE_URL="${EVOSYNTH_BASE_URL:-}"
MODEL="${SYNTHESIS_MODEL:-}"
API_KEY_FILE="${EVOSYNTH_AGENT_API_KEY_FILE:-}"
WORLD_BASE_URL="${EVOSYNTH_WORLD_MODEL_URL:-}"
WORLD_MODEL="${EVOSYNTH_WORLD_MODEL:-}"
WORLD_API_KEY_FILE="${EVOSYNTH_WORLD_MODEL_API_KEY_FILE:-}"

export EVOSYNTH_RAMP_INTERVAL_SECONDS="${EVOSYNTH_RAMP_INTERVAL_SECONDS:-1.5}"
export EVOSYNTH_STEADY_INTERVAL_SECONDS="${EVOSYNTH_STEADY_INTERVAL_SECONDS:-0.5}"
export EVOSYNTH_WORLD_RATE_LIMIT_RETRIES="${EVOSYNTH_WORLD_RATE_LIMIT_RETRIES:-3}"
export EVOSYNTH_WORLD_MATERIALIZATION_RETRIES="${EVOSYNTH_WORLD_MATERIALIZATION_RETRIES:-3}"
export EVOSYNTH_STDOUT_PROGRESS="${EVOSYNTH_STDOUT_PROGRESS:-1}"
export EVOSYNTH_WORLD_SAMPLES_PER_INITIAL_WORLD="$WORLD_SAMPLES_PER_INITIAL_WORLD"
export EVOSYNTH_BANNED_SEEDS="${EVOSYNTH_BANNED_SEEDS:-$PROJECT/outputs/banned_seeds.json}"
export EVOSYNTH_PUBLISH_REBUILD_ATTEMPTS="${EVOSYNTH_PUBLISH_REBUILD_ATTEMPTS:-2}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  exec python3 -m evosynth.task_gen.generate_tasks --help
fi

if [[ ! -f "$TOOL_INFO" ]]; then
  echo "tool_info file not found: $TOOL_INFO" >&2
  exit 2
fi
if [[ ! -f "$CAPABILITIES" ]]; then
  echo "capabilities file not found: $CAPABILITIES" >&2
  exit 2
fi
if [[ ! -s "$API_KEY_FILE" || ! -s "$WORLD_API_KEY_FILE" ]]; then
  echo "API key file is missing or empty: $API_KEY_FILE / $WORLD_API_KEY_FILE" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

cmd=(
  python3 -m evosynth.task_gen.generate_tasks
  --tool-info "$TOOL_INFO"
  --capabilities "$CAPABILITIES"
  --companions "$COMPANIONS"
  --output-dir "$OUTPUT_DIR"
  --count "$COUNT"
  --seed-start "$SEED_START"
  --workers "$WORKERS"
  --base-url "$BASE_URL"
  --model "$MODEL"
  --api-key-file "$API_KEY_FILE"
  --world-base-url "$WORLD_BASE_URL"
  --world-model "$WORLD_MODEL"
  --world-api-key-file "$WORLD_API_KEY_FILE"
)
if [[ ${#SERVERS[@]} -gt 0 ]]; then
  cmd+=(--servers "${SERVERS[@]}")
fi
if [[ -n "$LOG_PATH" ]]; then
  cmd+=(--log-path "$LOG_PATH")
fi
if [[ -n "$CURRICULUM_JSON" ]]; then
  export CURRICULUM_JSON
fi

exec "${cmd[@]}" "$@"
