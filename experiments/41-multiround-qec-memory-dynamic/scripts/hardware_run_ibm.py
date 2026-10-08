"""Experiment 41 on an IBM Heron device: multi-round repetition-code memory with mid-circuit syndrome measurement,
ancilla reset and real-time feed-forward correction (qcore.hwjob batch harness; see scripts/HARDWARE.md).

What runs (default plan, one SamplerV2 job, 29 circuits × 4 000 shots ≈ 49 QPU s)
    A line of 2·13 − 1 = 25 physical qubits chosen from the backend's coupling map and calibration (outlier qubits
    and couplers removed, multiround_qec.device.choose_line); repetition codes d = 3 … 13 nested and centred on it,
    data on even positions. Each circuit is the qiskit conversion (multiround_qec.convert) of the noiseless Stim
    `repetition_code:memory` circuit of decode.MemoryModel: per round CX data→ancilla (left, then right neighbour),
    ancillas measured into that round's classical register and reset, data idling through the measurement (explicit
    delay); final data measurement into register "final".
      passive  |0…0⟩: d ∈ {3, 5, 7, 9, 11, 13} × rounds ∈ {1, 2, 4, 8}            (24)
      passive  |1…1⟩: d ∈ {3, 7, 13} × rounds 4                                    (3)
      active   d = 3, rounds 4, |0…0⟩ and |1…1⟩: after every round an if_test tree on that round's syndrome flips the
               data qubit the min-weight lookup table names; the logical value is read straight off the final data   (2)
    --full: d ≤ 25 on a 49-qubit line, rounds ≤ 16, active d ∈ {3, 5} × rounds {4, 8} (≈ 140 QPU s).

Analysis (multiround_qec.hw.analyse; shared with run.py)
    The joint register record (item.joint) is Stim's measurement record bit for bit. MWPM (PyMatching) on the DEM of
    the same Stim circuit with (a) a uniform p fitted to the detector counts and (b) per-qubit calibration noise;
    majority vote of the final data (baseline); the greedy per-round lookup (the active controller's decoder) in
    software. Logical error per round ε_d from 1 − 2 LER = A (1 − 2ε)^R, Λ with profile-likelihood intervals, per-
    round detector rates (flatness), per-qubit maps, bad qubits; active vs its passive twin (feed-forward cost, fitted
    latency window). Every number has its Stim referee (Item.exact) computed at build time from the calibration.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (no key)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit              # local noisy rehearsal (Aer MPS)
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID   # read-only
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qcore.hwjob import run_cli  # noqa: E402
from multiround_qec.hw import NAME, add_options, analyse, build  # noqa: E402


def _extra(p):
    add_options(p)
    p.add_argument("--p-min", type=float, default=1e-4, help="uniform-p fit range")
    p.add_argument("--p-max", type=float, default=0.2)


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=_extra, description=__doc__.split("\n")[0])
