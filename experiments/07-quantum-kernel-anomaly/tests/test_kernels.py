import numpy as np

from qcore import Circuit, get_backend
from qkernel_anomaly.feature_maps import zz_feature_map
from qkernel_anomaly.kernels import build_circuits, fidelity_kernel, projected_features, projected_kernel, statevectors


def test_fidelity_kernel_psd_symmetric_diag_one():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(6, 4))
    be = get_backend("numpy")
    circuits = build_circuits(X, zz_feature_map, reps=2, bandwidth=1.0)
    psi = statevectors(be, circuits)
    K = fidelity_kernel(psi, psi)

    assert np.allclose(K, K.T, atol=1e-10)
    assert np.allclose(np.diag(K), 1.0, atol=1e-8)  # K(x,x) = |<psi|psi>|^2 = 1
    eigs = np.linalg.eigvalsh(K)
    assert eigs.min() > -1e-8  # PSD


def test_projected_kernel_psd_symmetric_diag_one():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, size=(6, 4))
    be = get_backend("numpy")
    circuits = build_circuits(X, zz_feature_map, reps=2, bandwidth=1.0)
    feats = projected_features(be, circuits, n_qubits=4)
    K = projected_kernel(feats, feats, gamma_p=0.5)

    assert np.allclose(K, K.T, atol=1e-10)
    assert np.allclose(np.diag(K), 1.0, atol=1e-8)
    eigs = np.linalg.eigvalsh(K)
    assert eigs.min() > -1e-8


def test_projected_kernel_matches_hand_computed_2qubit_case():
    """Product state from RY-only rotations (no entangler): Bloch vector of qubit k is exactly
    (sin(theta_k), 0, cos(theta_k)). For 2 such qubits,
        sum_k ||rho_k(x)-rho_k(y)||_F^2 = 2 - cos(th1-ph1) - cos(th2-ph2)
    (using (sin a - sin b)^2 + (cos a - cos b)^2 = 2 - 2 cos(a-b), and the 0.5 Frobenius-norm
    factor derived in kernels.projected_kernel). Verified independently of the implementation."""
    theta = np.array([0.4, 1.1])
    phi = np.array([0.9, -0.3])
    gamma_p = 0.7

    be = get_backend("numpy")
    c_x = Circuit(2).ry(float(theta[0]), 0).ry(float(theta[1]), 1)
    c_y = Circuit(2).ry(float(phi[0]), 0).ry(float(phi[1]), 1)

    feats = projected_features(be, [c_x, c_y], n_qubits=2)
    K = projected_kernel(feats[0:1], feats[1:2], gamma_p)[0, 0]

    d_hand = 2.0 - np.cos(theta[0] - phi[0]) - np.cos(theta[1] - phi[1])
    expected = np.exp(-gamma_p * d_hand)
    assert np.isclose(K, expected, atol=1e-9)
