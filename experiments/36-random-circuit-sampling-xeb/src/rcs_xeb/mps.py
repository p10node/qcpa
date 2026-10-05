"""MPS simulation of the random circuits with bounded bond dimension (quimb CircuitMPS; Zhou, Stoudenmire,
Waintal PRX 10, 041038 (2020)). qcore has no MPS backend, so quimb is used directly; gates are taken from the
qcore IR unchanged. Qubit q = MPS site q (for the 2-D grid the column-major index gives a snake-free
column-by-column chain; vertical-neighbour gates are adjacent, horizontal ones are `rows` sites apart and are
applied by quimb with automatic swaps)."""
from __future__ import annotations

import time

import numpy as np
from qcore import Circuit
from qcore.providers.quimb_tn import _NAMES


def run_mps(circuit: Circuit, chi: int, cutoff: float = 1e-12):
    import quimb.tensor as qtn
    circ = qtn.CircuitMPS(circuit.n_qubits, max_bond=chi, cutoff=cutoff)
    for g in circuit.gates:
        if g.name in ("measure", "id"):
            continue
        circ.apply_gate(_NAMES[g.name], *g.params, *g.qubits)
    return circ


def mps_fidelity(circuit: Circuit, chi: int, psi: np.ndarray, p: np.ndarray | None = None) -> dict:
    """Exact fidelity |<psi|psi_chi>|^2 / <psi_chi|psi_chi> against the exact state, quimb's product-of-truncations
    estimate, and (if p given) the exact expected linear XEB of sampling from |psi_chi|^2 (the MPS spoofer)."""
    t0 = time.perf_counter()
    circ = run_mps(circuit, chi)
    t_sim = time.perf_counter() - t0
    v = np.asarray(circ.psi.to_dense()).reshape(-1)
    nrm = float(np.vdot(v, v).real)
    F = float(abs(np.vdot(psi, v)) ** 2 / nrm)
    out = {"chi": chi, "F": F, "F_est": float(circ.fidelity_estimate()), "max_bond": int(circ.psi.max_bond()),
           "t_sim": t_sim}
    if p is not None:
        q = np.abs(v) ** 2 / nrm
        out["xeb_exact"] = float(len(p) * np.dot(p, q) - 1.0)
        out["q"] = q
    return out


def half_cut_entropy(psi: np.ndarray, n: int) -> float:
    """Von Neumann entropy (bits) of the first floor(n/2) qubits."""
    k = n // 2
    M = psi.reshape(2 ** k, 2 ** (n - k))
    s = np.linalg.svd(M, compute_uv=False)
    lam = s ** 2
    lam = lam[lam > 1e-16]
    return float(-(lam * np.log2(lam)).sum())
