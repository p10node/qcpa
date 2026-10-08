"""Experiment 43: one cheap daily job that measures the whole IBM Heron chip at once (qcore.hwjob harness).

What runs (default, 32 circuits × 1 000 shots ≈ 11 QPU s; all qubits of the device in parallel, layouts read from the
backend's coupling map / target at build time; see scripts/HARDWARE.md and README §3):
  8  simultaneous single-qubit Clifford RB          m ∈ {1, 4, 16, 64} × 2 sequences, ideal outcome all-0
  9  CZ-layer mirror circuits                       3 heavy-hex edge colours × d ∈ {2, 8, 32}, Stim target bitstrings
  2  all-colour mirror cycles                       d ∈ {4, 16}
  6  readout census                                 |0…0⟩, |1…1⟩, 4 random bitstrings
  6  idle                                           T1 (X, τ, M) and Ramsey T2* (SX, τ, SX, M), τ ∈ {5, 20, 80} µs
  1  witness                                        experiment 38's 21-qubit kicked Ising, θ_h = 0.8, 20 steps
Referees: the calibration snapshot of the day (per qubit / per edge, stored in the record), the independence null for
correlated errors, Stim's exact targets, experiment 38's exact ⟨Z_b⟩. Analysis: noise_census.analysis.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (free)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 200  # local twin rehearsal (free)
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait      # real device (needs a key)
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB_ID>          # collect later (read-only)
Daily routine: scripts/qpu_daily.sh. Aggregation over all days: scripts/aggregate.py.
"""
from __future__ import annotations

from qcore.hwjob import run_cli
from noise_census.hw import NAME, analyse, build, extra

if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=1000, description=__doc__.split("\n")[0])
