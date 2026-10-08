"""Experiment 42 on an IBM Heron device: holographic (qubit-reuse) sampling of L-site matrix-product states on 2–3
physical qubits by mid-circuit measurement + reset, against exact transfer-matrix referees (qcore.hwjob harness; see
scripts/HARDWARE.md).

What runs (default plan, one SamplerV2 job, 19 circuits × 2 000 shots ≈ 29 QPU s by the harness rule × cost factor)
    A star b0 – p – b1 chosen from the backend's coupling map and calibration (outliers dropped,
    holographic_mps.device.choose_star): p is the reused qubit, b0 (and b1) the bond register.
      holographic  ghz_z, ghz_x, xi5_z (χ = 2) and tfim4 (χ = 4) × L ∈ {25, 50, 100, 200}: per site the step gates,
                   measure p into sites[i], reset p, an explicit delay (t_meas + t_reset) on the bond qubits;
                   meta["cost_factor"] = max(1, L/40)                                                            (16)
      unitary      xi5_z prepared without reuse on a SWAP-free path of L + 1 qubits, L ∈ {25, 50, 100}          (3)
    --full: + L = 300, + families xi5_x, xi15_z, prod_z, + unitary ghz_z (≈ 89 QPU s).

Analysis (holographic_mps.hw.analyse; shared with run.py)
    Every number has an exact referee: the MPS of the circuit contracted in numpy (mps.Chain), and a calibration
    noise model contracted the same way (noise.instrument). Per circuit: ⟨Z_i⟩ vs i (bias build-up, late-chain slope),
    the anchor-averaged connected correlation C̄(r) and its decay λ vs the exact λ on the same r range (1 − ratio =
    error per reuse; GHZ: the exact λ is 1), windowed decay along the chain, TVD / Bhattacharyya fidelity of every
    2- and 3-site window marginal with ideal-sampler, uniform and product-of-marginals controls at the same shots;
    then a per-reuse noise model (amplitude damping, dephasing, depolarising on the bond + readout of p) fitted
    jointly to the χ = 2 circuits, compared with T1/T2/readout of the calibration and transferred to χ = 4.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (no key)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit              # local noisy rehearsal
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job JOB_ID   # read-only
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qcore.hwjob import run_cli  # noqa: E402
from holographic_mps.hw import DEFAULT_SHOTS, NAME, add_options, analyse, build  # noqa: E402

if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=add_options, default_shots=DEFAULT_SHOTS, description=__doc__.split("\n")[0])
