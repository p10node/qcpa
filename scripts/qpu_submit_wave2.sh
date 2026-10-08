#!/usr/bin/env bash
# Wave 2 (experiments 39–49, built 2026-10-08): submit the default job of every hardware-only experiment without waiting,
# one Sampler/Estimator job per line, and append to the manifest that scripts/qpu_collect_all.sh reads back.
# Needs QISKIT_IBM_TOKEN in the environment (never written anywhere). Each experiment's scripts/HARDWARE.md has the
# dry-run table and the QPU-second estimate; the harness prints the live estimate and the remaining usage before every
# submission and refuses SWAPs. Budget rule of thumb: 1.4 QPU s per 4 000-shot circuit on ibm_fez.
#
#   QISKIT_IBM_TOKEN=<key> scripts/qpu_submit_wave2.sh [backend] [group]
#     group = core   (default) 39 40 41 42 46 47 ≈ 230 QPU s   — fits one Open Plan window with the daily census
#           = rest            44 45 48 49       ≈ 230–280 QPU s — the second window (or the 180-min opt-in)
#           = all             both
#   Experiment 43 (daily census, ≈ 11 QPU s per day) is not here: run experiments/43-*/scripts/qpu_daily.sh --submit
#   once a day (cron / launchd entry in its HARDWARE.md).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BACKEND="${1:-ibm_fez}"
GROUP="${2:-core}"
MANIFEST="$ROOT/results_hardware_jobs.tsv"
: "${QISKIT_IBM_TOKEN:?set QISKIT_IBM_TOKEN}"
RUN="uv run --quiet python scripts/hardware_run_ibm.py"
submit() {  # submit <experiment dir> <extra args...>   (skips entries already in the manifest, so re-runs never duplicate a job)
  local dir="$1"; shift
  if [ -f "$MANIFEST" ] && awk -F'\t' -v d="$dir" -v b="$BACKEND" -v x="$*" '$1==d && $2==b && $4==x {f=1} END {exit !f}' "$MANIFEST"; then
    echo "== $dir $* : already submitted (see $MANIFEST), skipping"; return
  fi
  echo "== $dir $*"
  local log; log="$(cd "$ROOT/experiments/$dir" && $RUN --backend "$BACKEND" --submit --no-wait "$@" 2>&1 | grep -v -i 'token\|warning')"
  echo "$log" | tail -4
  LAST_JID="$(echo "$log" | grep -o -E 'job [a-z0-9]{16,}' | head -1 | awk '{print $2}')"
  if [ -n "$LAST_JID" ]; then printf '%s\t%s\t%s\t%s\n' "$dir" "$BACKEND" "$LAST_JID" "$*" >> "$MANIFEST"; else echo "!! no job id parsed for $dir"; fi
}
core() {
  submit 39-kicked-ising-heavy-hex-156                               # full-chip kicked Ising: 12 circuits, θ_h ∈ {0.4, 0.8, π/2} × k ∈ {5, 10, 20} + ZNE folds (≈ 17 s)
  submit 40-dynamic-circuit-long-range-entanglement                  # GHZ n = 8…100: ladder vs dynamic vs deferred frame (≈ 49 s)
  submit 41-multiround-qec-memory-dynamic                            # repetition-code memory, R = 1…8 rounds + active correction (≈ 49 s)
  submit 42-holographic-qubit-reuse-mps                              # L = 25…200 sites on 3 qubits by measure-and-reset (≈ 29 s)
  submit 46-verifiable-large-rcs                                     # mirror / patch-XEB / Clifford+T at 20–88 qubits (≈ 31 s)
  submit 47-heavy-hex-qaoa-fractional --fractional --out results/hardware/fractional          # QAOA with single-pulse RZZ (≈ 21 s) — first: its backend screens RZZ couplers
  local pend; pend="$(ls -t "$ROOT"/experiments/47-heavy-hex-qaoa-fractional/results/hardware/fractional/*_pending_*.json 2>/dev/null | head -1)"
  if [ -n "$pend" ]; then
    submit 47-heavy-hex-qaoa-fractional --out results/hardware/cz --qubits-from "${pend#"$ROOT"/experiments/47-heavy-hex-qaoa-fractional/}"   # same qubits/angles, CZ decomposition (≈ 21 s)
  else
    echo "!! 47: no fractional pending record found; CZ job not submitted"
  fi
}
rest() {
  submit 44-sqd-chemistry-lucj                                       # LUCJ samples for SQD: N₂ 32 q × 2 geometries + 20-q exact check, 75 000 shots (≈ 79 s)
  submit 45-krylov-quantum-diagonalization                           # Trotter-state samples for sample-based Krylov diagonalisation (≈ 42 s)
  submit 48-error-mitigation-showdown --arm raw                      # Estimator, resilience 0 (≈ 17 s)
  submit 48-error-mitigation-showdown --arm trex                     # Estimator, TREX (≈ 17 s)
  submit 48-error-mitigation-showdown --arm zne                      # Estimator, ZNE 1 3 5 (≈ 50 s)
  submit 49-clifford-measurement-dynamics                            # Clifford chain with mid-circuit measurements (≈ 28 s by duration, 71 s by the cost formula)
  # optional, outside the Open Plan estimate (noise learning ≈ 230 s per lattice): submit 48-error-mitigation-showdown --arm pea --lattices 50
}
case "$GROUP" in core) core ;; rest) rest ;; all) core; rest ;; *) echo "group must be core|rest|all"; exit 64 ;; esac
echo "manifest: $MANIFEST"; cat "$MANIFEST"
