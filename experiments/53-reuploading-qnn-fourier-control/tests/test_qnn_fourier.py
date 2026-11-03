import numpy as np
import pytest
from qcore import get_backend

from qnn_fourier.baselines import fourier_ridge, mse
from qnn_fourier.data import TASKS, make, f_in_spectrum, f_square, f_above_cutoff, teacher_theta
from qnn_fourier.experiments import degree_job, spectrum_job
from qnn_fourier.fourier import (accessible_spectrum, fft_coeffs, fourier_features, frequency_set, grid, ols,
                                 projection_floor_1d)
from qnn_fourier.qnn import QNN, random_theta
from qnn_fourier.train import ShotEstimator, loss_and_grad

CONFIGS = [(1, 3, "z0", True), (2, 2, "z0", True), (3, 1, "z0", True), (4, 2, "z0", False), (2, 2, "parity", True)]


@pytest.mark.parametrize("n,L,ro,od", CONFIGS)
def test_kernel_matches_qcore_numpy(n, L, ro, od):
    rng = np.random.default_rng(0); q = QNN(n, L, ro, od); th = random_theta(q, rng)
    X = rng.uniform(0, 2 * np.pi, size=(4,) if od else (4, n)); A = q.angles(X)
    be = get_backend("numpy")
    ref = [be.expval(q.to_circuit(th, A[i]), q.observable()) for i in range(4)]
    assert np.allclose(q.forward(th, X), ref, atol=1e-12)


def test_one_qubit_one_layer_is_degree_one_and_bounded():
    """n = 1, L = 1: f = a0 + a1 cos x + b1 sin x, and |a0| + sqrt(a1^2 + b1^2) <= 1 (Bloch-vector argument)."""
    q = QNN(1, 1); rng = np.random.default_rng(1)
    F = q.forward(random_theta(q, rng, 200), grid(32)); C = np.abs(fft_coeffs(F))
    assert C[:, 2:].max() < 1e-12 and C[:, 1].max() > 0.1
    a0 = np.real(fft_coeffs(F)[:, 0]); amp = 2 * C[:, 1]
    assert np.all(np.abs(a0) + amp <= 1 + 1e-12)


def test_spectrum_never_exceeds_bounds_and_attains_nL_for_n_le_2():
    for n in (1, 2, 4):
        for L in (1, 2, 3):
            r = spectrum_job(n, L, M=16, N=64, seed=0)
            assert r["K_empirical"] <= r["K_lightcone"] <= r["K_bound_nL"]
            assert r["max_abs_coeff_above_K"] < 1e-12
            if n <= 2:
                assert r["K_empirical"] == n * L
    assert spectrum_job(4, 1, M=16, N=64, seed=0)["K_empirical"] == 3     # light cone: only 3 of 4 qubits count
    assert spectrum_job(4, 2, M=16, N=64, seed=0)["K_empirical"] == 6     # even ring: Z_2 factors cancel at k = 7


def test_per_feature_degrees_match_lightcone():
    for n, L in [(4, 2), (6, 1)]:
        r = degree_job(n, L, seed=0)
        assert r["degrees_empirical"] == r["degrees_predicted"]
    assert degree_job(6, 1, seed=0)["features_ignored"] == 3


@pytest.mark.parametrize("n,L,ro,od", CONFIGS)
def test_parameter_shift_matches_finite_difference(n, L, ro, od):
    rng = np.random.default_rng(2); q = QNN(n, L, ro, od); th = random_theta(q, rng)
    X = rng.uniform(0, 2 * np.pi, size=(5,) if od else (5, n))
    J = q.jacobian(th, X); h = 1e-6; Jfd = np.zeros_like(J)
    for k in range(q.n_params):
        e = np.zeros_like(th); e[k] = h
        Jfd[:, k] = (q.forward(th + e, X) - q.forward(th - e, X)) / (2 * h)
    assert np.allclose(J, Jfd, atol=1e-7)
    y = rng.uniform(-1, 1, 5); _, g = loss_and_grad(q, th, X, y)
    assert np.allclose(g, 2 / 5 * J.T @ (q.forward(th, X) - y), atol=1e-12)


@pytest.mark.parametrize("n,L,od", [(1, 3, True), (4, 2, True), (2, 3, False), (4, 2, False)])
def test_qnn_function_lies_in_span_of_its_accessible_spectrum(n, L, od):
    """The QNN is a linear model in its own Fourier features: OLS reproduces f_theta exactly, so the explicit
    Fourier model's training MSE lower-bounds the QNN's on any data set."""
    q = QNN(n, L, "z0", od); sp = accessible_spectrum(q, M=64); rng = np.random.default_rng(3)
    X = rng.uniform(0, 2 * np.pi, size=(400,) if od else (400, n)); Phi = fourier_features(X, sp["freqs"])
    f = q.forward(random_theta(q, rng), X)
    assert np.max(np.abs(Phi @ ols(Phi, f) - f)) < 1e-9
    y = rng.uniform(-1, 1, 400)
    assert mse(Phi @ ols(Phi, y), y) <= mse(f, y) + 1e-12


def test_fourier_ridge_reproduces_in_spectrum_target_exactly():
    rng = np.random.default_rng(4); X = rng.uniform(0, 2 * np.pi, 30); Xt = grid(257)
    r = fourier_ridge(X, f_in_spectrum(X), Xt, frequency_set([3]))
    assert r["n_params"] == 7 and mse(r["pred_te"], f_in_spectrum(Xt)) < 1e-12


def test_truncation_floors_match_closed_form():
    assert projection_floor_1d(f_above_cutoff, 4) == pytest.approx(0.4 ** 2 / 2, rel=1e-9)
    for K in (3, 4):
        odd = [k for k in range(1, K + 1) if k % 2]
        expect = 0.64 - sum((3.2 / (np.pi * k)) ** 2 / 2 for k in odd)
        assert projection_floor_1d(f_square, K, N=1 << 16) == pytest.approx(expect, abs=2e-4)


def test_shot_estimators_unbiased_and_aer_noise_independent():
    q = QNN(1, 2); rng = np.random.default_rng(5); th = random_theta(q, rng); X = rng.uniform(0, 2 * np.pi, 3)
    exact = q.forward(th, X); shots = 1000; sd = np.sqrt((1 - exact ** 2) / shots)
    est = ShotEstimator(q, shots, "aer", seed=0)
    a = est.estimate(np.stack([th, th]), X)                  # the same circuits twice
    assert np.all(np.abs(a - exact) < 5 * sd + 1e-9)
    assert not np.allclose(a[0], a[1])                        # fresh seed per run: independent shot noise
    b = ShotEstimator(q, shots, "binomial", seed=0).estimate(np.tile(th, (400, 1)), X)
    assert np.all(np.abs(b.mean(0) - exact) < 5 * sd / np.sqrt(400) + 1e-9)
    assert np.allclose(b.std(0), sd, rtol=0.15)


def test_data_is_seeded_and_teacher_balanced():
    for task in TASKS:
        a, b, c = make(task, 0), make(task, 0), make(task, 1)
        assert np.array_equal(a["Xtr"], b["Xtr"]) and np.array_equal(a["ytr"], b["ytr"])
        assert not np.array_equal(a["Xtr"], c["Xtr"])
    T, th = teacher_theta(); X = np.random.default_rng(6).uniform(0, 2 * np.pi, (2000, 4))
    assert 0.35 < np.mean(T.forward(th, X) > 0) < 0.65
