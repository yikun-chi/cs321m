#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-$HOME/personality-benchmark}"
export PATH="$HOME/.pixi/bin:$PATH"

mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

if ! command -v pixi >/dev/null 2>&1; then
  curl -fsSL https://pixi.sh/install.sh | bash
fi

pixi install
pixi run python -m persona_benchmark.cli init

echo "VM bootstrap complete in $PROJECT_DIR"
