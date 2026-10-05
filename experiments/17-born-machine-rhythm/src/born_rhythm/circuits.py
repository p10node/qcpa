"""Circuit ansaetze for the QCBM and IQP Born machines.

Both ansaetze are defined **twice**: once as a qcore ``Circuit`` IR (for
verification against qcore backends, and for final sampling with
``qcore.get_backend`` once training is done), and once as PennyLane
operations queued directly inside a QNode (for gradient-based training via
autodiff -- the *one place* this experiment talks to a framework directly,
since qcore's ``Backend`` protocol has no autodiff hook; see README S3).

Gate conventions match qcore/PennyLane exactly: RY/RZ/RZZ are
``exp(-i*theta/2*P)`` (see qcore/src/qcore/ir.py:gate_matrix and
qcore/src/qcore/providers/pennylane_dev.py:_apply). Gate order and qubit
indices are identical between the two constructions so that
``tests/test_qcbm.py::test_matches_qcore_backend`` can catch any convention
bug (angle sign, wire order, ...).
"""
from __future__ import annotations

import numpy as np
from qcore import Circuit


# --------------------------------------------------------------------- QCBM: RY/RZ + CZ ring
def qcbm_n_params(n_qubits: int, n_layers: int) -> int:
    return (n_layers + 1) * 2 * n_qubits


def qcbm_ir(theta, n_qubits: int, n_layers: int) -> Circuit:
    theta = np.asarray(theta, float).reshape(n_layers + 1, n_qubits, 2)
    c = Circuit(n_qubits, name="qcbm")
    for l in range(n_layers + 1):
        for q in range(n_qubits):
            c.ry(float(theta[l, q, 0]), q)
        for q in range(n_qubits):
            c.rz(float(theta[l, q, 1]), q)
        if l < n_layers:
            for q in range(n_qubits):
                c.cz(q, (q + 1) % n_qubits)
    return c


def qcbm_pennylane(theta, n_qubits: int, n_layers: int) -> None:
    """Queue the same ansatz with qml ops. `theta` may be an autograd-tracked array."""
    import pennylane as qml
    t = theta.reshape(n_layers + 1, n_qubits, 2)
    for l in range(n_layers + 1):
        for q in range(n_qubits):
            qml.RY(t[l, q, 0], wires=q)
        for q in range(n_qubits):
            qml.RZ(t[l, q, 1], wires=q)
        if l < n_layers:
            for q in range(n_qubits):
                qml.CZ(wires=[q, (q + 1) % n_qubits])


# --------------------------------------------------------------------- IQP: H - diag(RZ, RZZ) - H
def iqp_n_params(n_qubits: int, n_layers: int) -> int:
    return n_layers * 2 * n_qubits  # n_layers * (n RZ + n RZZ over a ring)


def _ring_pairs(n_qubits: int) -> list[tuple[int, int]]:
    return [(q, (q + 1) % n_qubits) for q in range(n_qubits)]


def iqp_ir(theta, n_qubits: int, n_layers: int) -> Circuit:
    """H^{(x)n} [ prod_l ( RZ(theta) per qubit, RZZ(theta) over the ring ) ] H^{(x)n}.

    All gates inside the brackets are diagonal in the computational basis
    (RZ and RZZ commute pairwise), so this is a single H - diagonal - H IQP
    circuit regardless of n_layers: expectation values of Pauli-Z strings
    are classically computable in poly(n) time even though sampling from
    the full distribution is presumed hard (Bremner, Jozsa, Shepherd;
    Recio-Armengol, Bowles et al., "Train on classical, deploy on quantum").
    See README S6 for why this experiment does not exploit that scalability.
    """
    theta = np.asarray(theta, float).reshape(n_layers, 2, n_qubits)
    c = Circuit(n_qubits, name="iqp")
    for q in range(n_qubits):
        c.h(q)
    for l in range(n_layers):
        for q in range(n_qubits):
            c.rz(float(theta[l, 0, q]), q)
        for q, (a, b) in enumerate(_ring_pairs(n_qubits)):
            c.rzz(float(theta[l, 1, q]), a, b)
    for q in range(n_qubits):
        c.h(q)
    return c


def iqp_pennylane(theta, n_qubits: int, n_layers: int) -> None:
    import pennylane as qml
    t = theta.reshape(n_layers, 2, n_qubits)
    for q in range(n_qubits):
        qml.Hadamard(wires=q)
    for l in range(n_layers):
        for q in range(n_qubits):
            qml.RZ(t[l, 0, q], wires=q)
        for q, (a, b) in enumerate(_ring_pairs(n_qubits)):
            qml.IsingZZ(t[l, 1, q], wires=[a, b])
    for q in range(n_qubits):
        qml.Hadamard(wires=q)


ANSATZE = {
    "qcbm": {"n_params": qcbm_n_params, "ir": qcbm_ir, "pennylane": qcbm_pennylane},
    "iqp": {"n_params": iqp_n_params, "ir": iqp_ir, "pennylane": iqp_pennylane},
}
