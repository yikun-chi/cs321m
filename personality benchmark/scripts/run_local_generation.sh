#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:?Usage: run_local_generation.sh MODEL_ID MODEL_NAME [SPLIT] [LIMIT]}"
MODEL_NAME="${2:?Usage: run_local_generation.sh MODEL_ID MODEL_NAME [SPLIT] [LIMIT]}"
SPLIT="${3:-pilot}"
LIMIT="${4:-}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/personality-benchmark}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
WORKERS="${WORKERS:-4}"
export PATH="$HOME/.pixi/bin:$PATH"

cd "$PROJECT_DIR"
export LD_LIBRARY_PATH="$PROJECT_DIR/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}"
mkdir -p logs

SERVER_LOG="logs/${MODEL_ID}_vllm.log"
bash scripts/serve_local_model.sh "$MODEL_NAME" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
  pkill -f "[v]llm.entrypoints.openai.api_server.*--model ${MODEL_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Started vLLM server for $MODEL_NAME as PID $SERVER_PID. Logs: $SERVER_LOG"

for _ in $(seq 1 240); do
  if curl -fsS "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM server is ready for $MODEL_NAME"
    break
  fi
  if ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    echo "vLLM server exited early. Last log lines:"
    tail -n 80 "$SERVER_LOG" || true
    exit 1
  fi
  sleep 5
done

if ! curl -fsS "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "Timed out waiting for vLLM server. Last log lines:"
  tail -n 80 "$SERVER_LOG" || true
  exit 1
fi

ARGS=(python -m persona_benchmark.cli generate --split "$SPLIT" --model-id "$MODEL_ID" --workers "$WORKERS" --live)
if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

pixi run "${ARGS[@]}"
