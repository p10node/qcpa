#!/usr/bin/env bash
# Experiment 43 — the daily whole-chip noise census, as one command for a cron / launchd entry.
#
#   scripts/qpu_daily.sh             dry run (free): transpile + estimate against $QPU_BACKEND, or fake:fez without a key
#   scripts/qpu_daily.sh --submit    collect every finished earlier job (read-only --job), submit today's job
#                                    (--submit --no-wait, once per UTC day and backend, only if the QPU budget allows),
#                                    then aggregate all records (scripts/aggregate.py)
#   scripts/qpu_daily.sh --collect   collect finished jobs + aggregate, submit nothing
#
# Environment: QISKIT_IBM_TOKEN (IBM Cloud API key; optional QISKIT_IBM_INSTANCE=<CRN>) — never written anywhere;
#   QPU_BACKEND (default ibm_fez), QPU_SHOTS (default 1000; 500 halves the cost), QPU_RESERVE_S (default 60: keep this
#   many QPU seconds of the 28-day window untouched).  Exit codes: 0 ok, 2 key missing for --submit/--collect.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=dry
case "${1:-}" in --submit) MODE=submit ;; --collect) MODE=collect ;; "") ;; *) echo "usage: $0 [--submit|--collect]"; exit 64 ;; esac
BACKEND="${QPU_BACKEND:-ibm_fez}"
SHOTS="${QPU_SHOTS:-1000}"
RESERVE="${QPU_RESERVE_S:-60}"
TAG="$(date -u +%Y-%m-%d)"
NEED=$(python3 -c "print(32 * 1.4 * $SHOTS / 4000)")
PY=(uv run --quiet python)
log() { echo "[qpu_daily $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

if [[ -z "${QISKIT_IBM_TOKEN:-}" ]]; then
  if [[ $MODE != dry ]]; then log "QISKIT_IBM_TOKEN is not set: nothing submitted or collected"; exit 2; fi
  log "no key: dry run on fake:fez"
  "${PY[@]}" scripts/hardware_run_ibm.py --backend fake:fez --shots "$SHOTS" --tag "$TAG"
  exit 0
fi
if [[ $MODE == dry ]]; then
  log "dry run on $BACKEND (no job is submitted)"
  "${PY[@]}" scripts/hardware_run_ibm.py --backend "$BACKEND" --shots "$SHOTS" --tag "$TAG"
  exit 0
fi

# 1. collect every submitted job that has finished (read-only; plan, config and tag come from its pending record)
while read -r JOB BE; do
  [[ -z "$JOB" ]] && continue
  log "collecting $JOB on $BE"
  "${PY[@]}" scripts/hardware_run_ibm.py --backend "$BE" --job "$JOB" || log "collecting $JOB failed (left pending)"
done < <("${PY[@]}" scripts/daily_jobs.py ready)

# 2. today's job: once per UTC day and backend, only if the window still has budget
if [[ $MODE == submit ]]; then
  if "${PY[@]}" scripts/daily_jobs.py has-today --backend "$BACKEND" --tag "$TAG"; then
    log "a $BACKEND census for $TAG already exists: not submitting again"
  elif ! "${PY[@]}" scripts/daily_jobs.py budget --need "$NEED" --reserve "$RESERVE"; then
    log "QPU budget below ${NEED} s + ${RESERVE} s reserve: not submitting"
  else
    log "submitting the $TAG census on $BACKEND ($SHOTS shots/circuit, ≈ ${NEED} QPU s)"
    "${PY[@]}" scripts/hardware_run_ibm.py --backend "$BACKEND" --shots "$SHOTS" --tag "$TAG" --submit --no-wait
  fi
fi

# 3. aggregate everything collected so far (real days + fake pseudo-days)
"${PY[@]}" scripts/aggregate.py
