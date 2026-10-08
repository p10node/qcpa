"""The logical QAOA circuit (one per instance and angle set), identical for both compilations.

n logical qubits, H on every qubit, then p × [RZZ(−γ_k J_e) on every edge, ordered by a 3-colour edge colouring so
each cost layer has two-qubit depth 3; RX(2β_k) on every qubit], then a measurement of qubit i into bit i of the
single classical register "meas". The transpiler maps logical qubit i onto physical qubit sel.phys[i] (pinned layout,
see `hw.pin_layouts`); with --fractional each RZZ stays one RZZ(θ) pulse (|θ| folded into [0, π/2] by the harness),
without it each RZZ becomes 2 CZ + single-qubit gates.
"""
from __future__ import annotations

import numpy as np

from .graphs import edge_colouring


def qaoa_qiskit(n: int, edges, J, gammas, betas, colours: list[int] | None = None, name: str = "qaoa"):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    qr = QuantumRegister(n, "q")
    cr = ClassicalRegister(n, "meas")
    qc = QuantumCircuit(qr, cr, name=name)
    colours = colours if colours is not None else edge_colouring(n, edges)
    order = sorted(range(len(edges)), key=lambda k: (colours[k], edges[k]))
    J = np.asarray(J, float)
    qc.h(qr)
    for g, b in zip(gammas, betas):
        for k in order:
            a, c = edges[k]
            qc.rzz(float(-g * J[k]), qr[a], qr[c])
        for q in range(n):
            qc.rx(float(2 * b), qr[q])
    qc.measure(qr, cr)
    return qc


def qaoa_qcore(n: int, edges, J, gammas, betas):
    """Same circuit on the qcore IR (used by the tests against qcore's `aer` statevector)."""
    from qcore import Circuit
    c = Circuit(n, name="qaoa")
    for q in range(n):
        c.h(q)
    for g, b in zip(gammas, betas):
        for (a, d), j in zip(edges, J):
            c.rzz(float(-g * j), a, d)
        for q in range(n):
            c.rx(float(2 * b), q)
    return c
