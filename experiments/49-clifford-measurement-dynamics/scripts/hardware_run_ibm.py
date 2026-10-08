"""Experiment 49 on an IBM Heron device: random 1q-Clifford + CZ brickwork on a SWAP-free chain with mid-circuit Z
measurements (no reset), every recorded shot replayed in Stim (qcore.hwjob batch harness; see scripts/HARDWARE.md).

What runs (default, one SamplerV2 job): n ∈ {20, 40} × p ∈ {0, 0.1, 0.3} × T ∈ {4, 8, 16} = 18 dynamic circuits ×
4 000 shots on a chain chosen from the backend's coupling map and calibration (outliers dropped, recorded). Each
qubit is measured after each layer with probability p (fixed set per circuit, register m{t}); all qubits are read
into register `fin` at the end. --full: p ∈ {0, .05, .1, .2, .3, .5} × 2 realisations (72 circuits).

Analysis (clifford_mipt.hw.analyse = run.py's): for every distinct joint string the circuit is replayed in Stim with
each random mid-circuit outcome forced to the recorded value; recorded outcomes the ideal circuit forbids are counted
per layer; final bits that the record makes deterministic are scored (accuracy, Wilson + shot SE); random bits give a
χ² uniformity check; a detector-error-model fit returns the gate / measurement-idle / readout error scales and the
implied error per measurement layer vs per CZ layer. The calibration model's prediction for every number is printed
next to it.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (no key)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit              # local Stim rehearsal
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez                 # live dry run
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID   # read-only
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clifford_mipt.hw import run_cli_main  # noqa: E402

if __name__ == "__main__":
    run_cli_main()
