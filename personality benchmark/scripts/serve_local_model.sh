#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/personality-benchmark}"
export PATH="$HOME/.pixi/bin:$PATH"

cd "$PROJECT_DIR"
export LD_LIBRARY_PATH="$PROJECT_DIR/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}"

if ! pixi run python -m pip show vllm >/dev/null 2>&1; then
  pixi run python -m pip install "vllm>=0.8" "transformers>=4.51" "accelerate>=1.6"
fi

pixi run python -m vllm.entrypoints.openai.api_server \
  --host "$HOST" \
  --port "$PORT" \
  --model "$MODEL" \
  --served-model-name "$MODEL" \
  --dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --trust-remote-code
