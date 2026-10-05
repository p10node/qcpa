#!/usr/bin/env bash
# Sync every environment, run its tests and its --quick run. Stops at the first failure.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "== qcore"
(cd "$ROOT/qcore" && uv sync --extra all --group dev -q && uv run pytest -q)
for d in "$ROOT"/experiments/[0-9]*/; do
  echo "== $(basename "$d")"
  (cd "$d" && uv sync -q && uv run pytest -q && uv run python run.py --quick --out "$(mktemp -d)" > /dev/null)
done
echo "all green"
