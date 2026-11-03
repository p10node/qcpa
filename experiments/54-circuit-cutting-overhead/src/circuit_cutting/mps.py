"""MPS referee (quimb `CircuitMPS`, bounded bond dimension χ; qcore has no MPS backend, so quimb is used directly on
the qcore IR as in experiment 38's `mps.py`). On an open chain every bond is crossed by one RZZ per Floquet step and
RZZ has operator Schmidt rank 2, so χ = 2^k is exact after k steps — the same structure that bounds the cut."""
from __future__ import annotations

import time

import numpy as np
from qcore import Circuit
from qcore.providers.quimb_tn import _NAMES


def mps_moments(circuit: Circuit, chi: int, monos: list[tuple[int, ...]], cutoff: float = 1e-12) -> dict:
    import quimb as qu
    import quimb.tensor as qtn
    t0 = time.perf_counter()
    circ = qtn.CircuitMPS(circuit.n_qubits, max_bond=chi, cutoff=cutoff)
    for g in circuit.gates:
        if g.name in ("measure", "id"):
            continue
        circ.apply_gate(_NAMES[g.name], *g.params, *g.qubits)
    psi = circ.psi
    t_apply = time.perf_counter() - t0
    out = {}
    Z = qu.pauli("Z")
    for mono in monos:
        if not mono:
            out[mono] = 1.0; continue
        G = Z
        for _ in mono[1:]:
            G = G & Z
        out[mono] = float(np.real(psi.local_expectation_canonical(G, tuple(mono) if len(mono) > 1 else mono[0])))
    return {"values": out, "time_s": time.perf_counter() - t0, "apply_s": t_apply, "max_bond": int(psi.max_bond()),
            "fidelity_estimate": float(circ.fidelity_estimate())}
