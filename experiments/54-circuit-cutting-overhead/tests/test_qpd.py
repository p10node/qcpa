"""The quasi-probability decompositions reproduce their channels exactly (Choi matrices, Pauli-basis action)."""
import math

import numpy as np
import pytest
from qcore.ir import Gate, gate_matrix

from circuit_cutting.qpd import (QPD, LocalOp, Term, apply_local, choi, gamma_rzz, pauli_basis_inputs, qpd_channel,
                                 rzz_qpd, rzz_unitary, unitary_channel, wire_channel, wire_qpd)

THETAS = [-math.pi / 2, math.pi / 2, -math.pi / 8, 0.3, 1.1, 2.5, -2.9]


@pytest.mark.parametrize("theta", THETAS)
def test_rzz_qpd_choi_exact(theta):
    q = rzz_qpd(theta)
    U = rzz_unitary(theta)
    assert len(q.terms) == 6
    assert np.allclose(choi(lambda r: qpd_channel(q, r)), choi(lambda r: unitary_channel(U, r)), atol=1e-13)
    assert q.gamma == pytest.approx(1 + 2 * abs(math.sin(theta)), abs=1e-13) == pytest.approx(gamma_rzz(theta))


def test_rzz_qpd_on_pauli_basis_and_needs_its_signs():
    th = 0.7
    q = rzz_qpd(th)
    U = rzz_unitary(th)
    for lab, P in pauli_basis_inputs(2):                 # 16 inputs determine the linear map
        assert np.allclose(qpd_channel(q, P), unitary_channel(U, P), atol=1e-13), lab
    # removing either part of the sign bookkeeping breaks the identity
    no_meas = QPD("x", [Term(t.coef, LocalOp("Mu") if t.left.measure else t.left,
                             LocalOp("Mu") if t.right.measure else t.right) for t in q.terms])
    no_coef = QPD("y", [Term(abs(t.coef), t.left, t.right) for t in q.terms])
    J = choi(lambda r: unitary_channel(U, r))
    assert np.abs(choi(lambda r: qpd_channel(no_meas, r)) - J).max() > 0.1
    assert np.abs(choi(lambda r: qpd_channel(no_coef, r)) - J).max() > 0.1


def test_cz_is_rzz_cut_plus_local_rz():
    """CZ = e^{iπ/4} (RZ(π/2) ⊗ RZ(π/2)) RZZ(−π/2): the cut of CZ is the RZZ(−π/2) QPD (γ = 3) with local RZs."""
    q = rzz_qpd(-math.pi / 2)
    CZ = gate_matrix(Gate("cz", (0, 1)))
    RZ = gate_matrix(Gate("rz", (0,), (math.pi / 2,)))
    L = np.kron(RZ, RZ)
    for _, P in pauli_basis_inputs(2):
        assert np.allclose(unitary_channel(L, qpd_channel(q, P)), unitary_channel(CZ, P), atol=1e-13)
    assert q.gamma == pytest.approx(3.0)


def test_wire_qpd_is_identity_channel():
    w = wire_qpd()
    assert len(w.terms) == 8 and w.gamma == pytest.approx(4.0)
    for _, P in pauli_basis_inputs(1):
        assert np.allclose(wire_channel(P), P, atol=1e-13)
    rho = np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]])
    assert np.allclose(wire_channel(rho), rho, atol=1e-13)


def test_local_measure_op_is_signed_dephasing():
    rho = np.random.default_rng(0).normal(size=(4, 4)) + 1j * np.random.default_rng(1).normal(size=(4, 4))
    M = rzz_qpd(0.3).terms[2].right
    assert M.measure
    Z = np.diag([1.0, -1.0])
    expect = 0.5 * (np.kron(np.eye(2), Z) @ rho + rho @ np.kron(np.eye(2), Z))     # {Z, σ}/2 = P0σP0 − P1σP1
    assert np.allclose(apply_local(M, rho, 1), expect)
