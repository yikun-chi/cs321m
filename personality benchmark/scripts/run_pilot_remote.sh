#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/personality-benchmark}"
export PATH="$HOME/.pixi/bin:$PATH"
cd "$PROJECT_DIR"
export LD_LIBRARY_PATH="$PROJECT_DIR/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}"

pixi run init
pixi run estimate-pilot
pixi run make-pilot

if [[ "${CONFIRM_LIVE:-}" != "YES" ]]; then
  echo "Refusing to start live API calls until CONFIRM_LIVE=YES is set."
  echo "Run a dry smoke test with:"
  echo "  pixi run python -m persona_benchmark.cli generate --split pilot --limit 3"
  echo "  pixi run python -m persona_benchmark.cli judge --split pilot --limit 3"
  exit 2
fi

pixi run python -m persona_benchmark.cli generate --split pilot --live
pixi run python -m persona_benchmark.cli judge --split pilot --live
pixi run analyze-pilot
pixi run python -m persona_benchmark.cli write-run-metadata --split pilot
