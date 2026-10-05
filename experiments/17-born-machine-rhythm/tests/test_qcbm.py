"""QCBM/IQP circuit consistency: the qcore IR construction and the hand-written PennyLane
ansatz used for training must describe the *same* unitary (same probabilities), for any
fixed theta -- this is what would catch an angle-sign or wire-order bug between the two
parallel circuit definitions in circuits.py."""
import numpy as np
import pennylane as qml
from qcore import get_backend

from born_rhythm import circuits


def _pennylane_probs(build_fn, theta, n, L):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        build_fn(theta, n, L)
        return qml.probs(wires=range(n))

    return np.asarray(circuit())


def test_qcbm_sums_to_one_and_matches_qcore_backend():
    n, L = 4, 2
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, circuits.qcbm_n_params(n, L))

    ir = circuits.qcbm_ir(theta, n, L)
    p_qcore = get_backend("numpy").probabilities(ir)
    assert abs(p_qcore.sum() - 1.0) < 1e-10

    p_pl = _pennylane_probs(circuits.qcbm_pennylane, theta, n, L)
    np.testing.assert_allclose(p_qcore, p_pl, atol=1e-8)


def test_iqp_sums_to_one_and_matches_qcore_backend():
    n, L = 4, 2
    rng = np.random.default_rng(1)
    theta = rng.uniform(0, 2 * np.pi, circuits.iqp_n_params(n, L))

    ir = circuits.iqp_ir(theta, n, L)
    p_qcore = get_backend("numpy").probabilities(ir)
    assert abs(p_qcore.sum() - 1.0) < 1e-10

    p_pl = _pennylane_probs(circuits.iqp_pennylane, theta, n, L)
    np.testing.assert_allclose(p_qcore, p_pl, atol=1e-8)
