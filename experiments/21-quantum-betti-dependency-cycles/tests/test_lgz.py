import math

import numpy as np
import pytest

from qcore import Circuit, get_backend

from qbetti import lgz
from qbetti import stochastic as st
from qbetti.complex import clique_complex
from qbetti.graphs import all_instances


def test_dirac_restricted_to_weight_block_equals_classical_laplacian():
    for inst in all_instances(0):
        cx = clique_complex(inst.graph)
        if cx.n > 10:
            continue
        B = lgz.dirac_operator(cx)
        assert np.allclose(B, B.T)
        L = lgz.full_laplacian(B)
        for k in range(min(2, cx.dim) + 1):
            idx = lgz.simplex_state_indices(cx, k)
            assert np.allclose(L[np.ix_(idx, idx)], cx.laplacian(k), atol=1e-10), (inst.name, k)


def test_laplacian_is_block_diagonal_in_hamming_weight():
    cx = clique_complex(all_instances(0)[0].graph)
    L = lgz.full_laplacian(lgz.dirac_operator(cx))
    w = np.array([bin(i).count("1") for i in range(1 << cx.n)])
    assert np.abs(L[w[:, None] != w[None, :]]).max() == 0.0


def test_spectral_bound_exceeds_every_eigenvalue():
    for inst in all_instances(0):
        cx = clique_complex(inst.graph)
        Lam = lgz.spectral_bound(cx.n)
        for k in range(min(2, cx.dim) + 1):
            assert lgz.spectrum_info(cx.laplacian(k))["lambda_max"] < Lam


def test_inverse_qft_matches_the_inverse_dft_matrix():
    for m in (2, 3, 4):
        N = 1 << m
        out = np.zeros((N, N), dtype=complex)
        for y in range(N):
            psi = np.zeros(N, dtype=complex)
            psi[y] = 1.0
            res = lgz.inverse_qft(psi.reshape((2,) * m), range(m)).reshape(-1)
            out[:, y] = res
        k, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        assert np.abs(out - np.exp(-2j * np.pi * k * y / N) / math.sqrt(N)).max() < 1e-12


@pytest.mark.parametrize("m", [3, 4, 5])
def test_qpe_on_a_known_eigenvector_returns_its_phase(m):
    """An eigenvalue whose phase is exactly y/2^m must be read out with probability 1."""
    N = 1 << m
    Lambda = 8.0
    ys = [0, 1, 3, N - 1]
    L = np.diag([y * Lambda / N for y in ys])
    Us = lgz.unitary_powers(L, 2 * np.pi / Lambda, m)
    probs = lgz.qpe_ancilla_probs(Us, np.eye(len(ys), dtype=complex), m)
    for i, y in enumerate(ys):
        assert int(np.argmax(probs[i])) == y
        assert probs[i, y] > 1 - 1e-9


def test_zero_eigenvalue_always_reads_phase_zero():
    cx = clique_complex(all_instances(0)[0].graph)
    L = cx.laplacian(1)
    Lam = lgz.spectral_bound(cx.n)
    ev, V = np.linalg.eigh(L)
    kernel = V[:, ev < 1e-8]
    assert kernel.shape[1] >= 1
    for m in (3, 5):
        Us = lgz.unitary_powers(L, 2 * np.pi / Lam, m)
        p = lgz.qpe_ancilla_probs(Us, kernel.T.astype(complex), m)
        assert p[:, 0].min() > 1 - 1e-9


def test_full_2n_register_matches_the_weight_block():
    """The simulation shortcut used in run.py is exact."""
    inst = [i for i in all_instances(0) if i.name == "dep_django_app"][0]
    cx = clique_complex(inst.graph)
    L = cx.laplacian(1)
    idx = lgz.simplex_state_indices(cx, 1)
    Lam = lgz.spectral_bound(cx.n)
    for m in (3, 5):
        a = lgz.zero_phase_probs(L, Lam, m)
        b = lgz.zero_phase_probs(L, Lam, m, embed=(idx, cx.n))
        assert np.abs(a - b).max() < 1e-10


def test_zero_phase_probability_recovers_beta_over_nk_when_m_is_large():
    for inst in all_instances(0)[:6]:
        cx = clique_complex(inst.graph)
        for k in (0, 1):
            if cx.count(k) == 0:
                continue
            L = cx.laplacian(k)
            info = lgz.spectrum_info(L)
            Lam = lgz.spectral_bound(cx.n)
            m = min(10, (lgz.m_required(info["lambda_min"], Lam) or 1) + 5)
            p0 = lgz.zero_phase_probs(L, Lam, m)
            assert abs(info["n_k"] * p0.mean() - info["kernel_dim"]) < 0.05, (inst.name, k)


def test_leakage_formula_matches_the_simulated_circuit():
    inst = [i for i in all_instances(0) if i.name == "dep_circular_import"][0]
    cx = clique_complex(inst.graph)
    L, Lam = cx.laplacian(1), lgz.spectral_bound(cx.n)
    beta = lgz.spectrum_info(L)["kernel_dim"]
    nk = L.shape[0]
    for m in (3, 4, 5):
        sim = nk * lgz.zero_phase_probs(L, Lam, m).mean() - beta
        assert abs(sim - lgz.leakage_bias(L, Lam, m)) < 1e-9


def test_register_state_matches_qcore_backend():
    be = get_backend("numpy", seed=0)
    n, m, simplex = 4, 3, (0, 2)
    c = Circuit(m + n)
    for v in simplex:
        c.x(m + v)
    for a in range(m):
        c.h(a)
    ref = be.statevector(c)
    D = 1 << n
    psi = np.zeros((1, 1 << m, D), dtype=complex)
    psi[0, 0, lgz.state_index(simplex, n)] = 1.0
    psi = psi.reshape((1,) + (2,) * m + (D,))
    Hm = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    for a in range(m):
        psi = lgz._apply_1q(psi, 1 + a, Hm)
    assert np.abs(ref - np.ascontiguousarray(psi).reshape(-1)).max() < 1e-12


def test_resource_counts():
    assert lgz.controlled_u_calls(1024, 7) == 1024 * 127
    assert lgz.m_required(1.0, 8.0) == 3
    assert lgz.m_required(0.5, 8.0) == 4
    assert lgz.m_required(None, 8.0) is None


def test_stochastic_rank_estimator_recovers_beta():
    rng = np.random.default_rng(0)
    for inst in all_instances(0)[:6]:
        cx = clique_complex(inst.graph)
        L = cx.laplacian(1)
        info = lgz.spectrum_info(L)
        Lam = lgz.spectral_bound(cx.n)
        lam_t = info["lambda_min"] / 2
        d = st.degree_needed(np.linalg.eigvalsh(L), Lam, lam_t, info["kernel_dim"], tol=0.1)
        assert d is not None
        est = st.hutchinson_estimates(L, Lam, lam_t, d, 512, rng).mean()
        assert abs(est - info["kernel_dim"]) < 0.5, (inst.name, est, info["kernel_dim"])


def test_chebyshev_step_filter_is_a_step():
    ev = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    val = st.filter_on_eigenvalues(ev, 8.0, 0.25, 256)
    assert abs(val - 1.0) < 0.05        # only the zero eigenvalue passes the filter
