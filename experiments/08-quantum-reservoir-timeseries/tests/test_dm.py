"""The density-matrix simulator must agree with a qcore backend on pure states."""
import numpy as np
import pytest

from qcore import get_backend
from qcore.ir import Circuit

from qrc_ops.dm import (DensityMatrix, apply_unitary, circuit_unitary, partial_trace,
                        von_neumann_entropy)


def _demo_circuit(n: int) -> Circuit:
    c = Circuit(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    c.ry(0.73, n - 1).rz(0.31, 0).rx(1.17, min(1, n - 1))
    if n >= 2:
        c.cz(0, n - 1).rzz(0.42, 0, n - 1)
    return c


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_dm_matches_backend_statevector(n):
    be = get_backend("numpy")
    c = _demo_circuit(n)
    psi = be.statevector(c)
    st = DensityMatrix.zero(n).apply_circuit(c)
    assert np.max(np.abs(st.rho - np.outer(psi, psi.conj()))) < 1e-10
    assert abs(st.purity() - 1.0) < 1e-10
    # dominant eigenvector reproduces the statevector up to a global phase
    phi = st.statevector()
    assert abs(abs(np.vdot(psi, phi)) - 1.0) < 1e-8


@pytest.mark.parametrize("n", [2, 3, 4])
def test_folded_unitary_equals_gate_by_gate(n):
    c = _demo_circuit(n)
    a = DensityMatrix.zero(n).apply_circuit(c).rho
    b = DensityMatrix.zero(n).apply_full(circuit_unitary(c)).rho
    assert np.max(np.abs(a - b)) < 1e-10


def test_reset_gives_correct_reduced_state():
    # Bell pair: resetting qubit 0 must leave |0><0| (x) I/2
    st = DensityMatrix.zero(2).apply_circuit(Circuit(2).h(0).cx(0, 1))
    assert abs(st.half_chain_entropy() - 1.0) < 1e-10          # 1 bit of entanglement
    st.reset(0)
    want = np.kron(np.array([[1, 0], [0, 0]]), np.eye(2) / 2)
    assert np.max(np.abs(st.rho - want)) < 1e-12
    assert abs(st.purity() - 0.5) < 1e-12


@pytest.mark.parametrize("n,q", [(3, 0), (3, 1), (3, 2), (4, 2)])
def test_reset_matches_partial_trace_definition(n, q):
    c = _demo_circuit(n)
    rho = DensityMatrix.zero(n).apply_circuit(c).rho
    st = DensityMatrix(n, rho.copy()).reset(q)
    rest = [i for i in range(n) if i != q]
    rr = partial_trace(rho, n, rest)
    full = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), rr)   # order [q] + rest
    order = [q] + rest
    perm = [order.index(i) for i in range(n)]
    want = (full.reshape([2] * (2 * n))
                .transpose(perm + [n + p for p in perm])
                .reshape(2 ** n, 2 ** n))
    assert np.max(np.abs(st.rho - want)) < 1e-12
    # the reset qubit is exactly |0>
    assert np.max(np.abs(partial_trace(st.rho, n, [q]) - np.array([[1, 0], [0, 0]]))) < 1e-12
    # the rest is untouched
    assert np.max(np.abs(partial_trace(st.rho, n, rest) - rr)) < 1e-12


def test_partial_trace_and_entropy_basics():
    n = 4
    rho = DensityMatrix.zero(n).apply_circuit(_demo_circuit(n)).rho
    assert abs(np.trace(partial_trace(rho, n, [0, 2])) - 1.0) < 1e-12
    assert von_neumann_entropy(np.eye(4) / 4) == pytest.approx(2.0)
    assert von_neumann_entropy(np.diag([1.0, 0.0])) == pytest.approx(0.0)


def test_apply_unitary_two_qubit_ordering():
    # CNOT built by hand on (1, 0) must match the IR gate on the same qubits
    n = 3
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    st = DensityMatrix.zero(n).apply_circuit(Circuit(n).x(1))
    manual = apply_unitary(st.rho.copy(), cnot, (1, 0), n)
    ref = DensityMatrix.zero(n).apply_circuit(Circuit(n).x(1).cx(1, 0)).rho
    assert np.max(np.abs(manual - ref)) < 1e-12
