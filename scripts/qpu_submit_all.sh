#!/usr/bin/env bash
# Submit every prepared hardware job without waiting, one Sampler job per experiment, and write a manifest for
# scripts/qpu_collect_all.sh. Needs QISKIT_IBM_TOKEN in the environment (never written anywhere). Budget (ibm_fez,
# 2026-10-04 rule of thumb: 1.4 QPU s per 4 000-shot circuit): see docs/05 §4 for the per-job estimates.
#   QISKIT_IBM_TOKEN=<key> scripts/qpu_submit_all.sh [backend]          # default backend ibm_fez
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BACKEND="${1:-ibm_fez}"
MANIFEST="$ROOT/results_hardware_jobs.tsv"
: "${QISKIT_IBM_TOKEN:?set QISKIT_IBM_TOKEN}"
RUN="uv run --with qiskit-ibm-runtime>=0.40 python scripts/hardware_run_ibm.py"
submit() {  # submit <experiment dir> <extra args...>   (skips entries already in the manifest, so re-runs never duplicate a job)
  local dir="$1"; shift
  if [ -f "$MANIFEST" ] && awk -F'\t' -v d="$dir" -v b="$BACKEND" -v x="$*" '$1==d && $2==b && $4==x {f=1} END {exit !f}' "$MANIFEST"; then
    echo "== $dir $* : already submitted (see $MANIFEST), skipping"; return
  fi
  echo "== $dir $*"
  local log; log="$(cd "$ROOT/experiments/$dir" && $RUN --backend "$BACKEND" --submit --no-wait "$@" 2>&1 | grep -v -i 'token\|warning')"
  echo "$log" | tail -4
  local jid; jid="$(echo "$log" | grep -o -E 'job [a-z0-9]{16,}' | head -1 | awk '{print $2}')"
  if [ -n "$jid" ]; then printf '%s\t%s\t%s\t%s\n' "$dir" "$BACKEND" "$jid" "$*" >> "$MANIFEST"; else echo "!! no job id parsed for $dir"; fi
}
submit 38-ising-dynamics-trotter-utility --dd                      # exp 38 with XY4 dynamical decoupling (≈ 11 s)
submit 34-noisy-warm-start-qaoa                                    # warm-started QAOA under real noise (≈ 35 s)
submit 36-random-circuit-sampling-xeb                              # linear XEB on a 20-qubit chain (≈ 17 s)
submit 37-qec-decoder-benchmark --taus-us 0 --ones-ds 3 5 7 9 11 13 --ones-taus-us 0 2 10   # one-round repetition-code memory (|1…1> + T1 idling resolves the slope), MWPM-decoded (≈ 34 s)
submit 16-clifford-qca-procgen                                     # Clifford QCA on the longest SWAP-free path (≈ 11 s)
if [ "$BACKEND" = "ibm_fez" ] && [ "${SECOND_DEVICE:-ibm_marrakesh}" != "none" ]; then
  BACKEND="${SECOND_DEVICE:-ibm_marrakesh}"
  submit 38-ising-dynamics-trotter-utility                         # exp 38 raw on a second device (≈ 11 s)
fi
echo "manifest: $MANIFEST"; cat "$MANIFEST"
