#!/usr/bin/env bash
# Analyse every job listed in results_hardware_jobs.tsv (read-only: fetches finished results, spends no QPU time).
#   QISKIT_IBM_TOKEN=<key> scripts/qpu_collect_all.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/results_hardware_jobs.tsv"
: "${QISKIT_IBM_TOKEN:?set QISKIT_IBM_TOKEN}"
RUN="uv run --with qiskit-ibm-runtime>=0.40 python scripts/hardware_run_ibm.py"
while IFS=$'\t' read -r dir backend jid extra; do
  [ -z "$dir" ] && continue
  echo "== $dir $backend $jid $extra"
  params=""
  case "$dir" in 34-*) pend=$(ls "$ROOT/experiments/$dir"/results/hardware/*_pending_"$jid".json 2>/dev/null | head -1); [ -n "$pend" ] && params="--params $pend";; esac
  (cd "$ROOT/experiments/$dir" && $RUN --backend "$backend" --job "$jid" $extra $params 2>&1 | grep -v -i 'token\|warning' | tail -12)
done < "$MANIFEST"
