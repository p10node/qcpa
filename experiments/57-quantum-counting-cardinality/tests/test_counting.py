"""Grover operator, QPE counting circuit and estimators against exact theory."""
import math

import numpy as np
import pytest

from qcore import Circuit, get_backend
from quantum_counting.classical import binary_search_count
from quantum_counting.data import make_table
from quantum_counting.estimators import (_nll, grover_hits, iqae, lis_schedule, mlae_batch, qpe_mhat,
                                         sample_without_replacement)
from quantum_counting.grover import (counting_register_distribution, grover_power_circuit, grover_restricted_unitary,
                                     grover_theta, index_register_distribution, mhat_from_k, qpe_counting_circuit,
                                     qpe_distribution, qpe_error_bound, p_good)
from quantum_counting.ir_ops import qft

BE = get_backend("aer", seed=0)


@pytest.mark.parametrize("n,kind,M", [(4, "range", 3), (5, "hash", 7), (4, "lookup", 5)])
def test_grover_eigenphases_are_pm_2theta(n, kind, M):
    pred = make_table(kind, n, M, seed=0)
    G = -grover_restricted_unitary(pred, BE)                 # standard sign: IR diffusion is -D
    assert np.allclose(G.conj().T @ G, np.eye(2 ** n), atol=1e-9)
    ph = np.angle(np.linalg.eigvals(G))
    th = grover_theta(M, 2 ** n)
    for s in (1, -1):
        assert np.min(np.abs(np.angle(np.exp(1j * (ph - s * 2 * th))))) < 1e-8
    others = np.abs(np.abs(ph) - 2 * th) > 1e-6
    assert np.allclose(np.abs(np.sin(ph[others])), 0, atol=1e-8)   # complement: eigenvalues +-1


def test_grover_powers_follow_sin2():
    pred = make_table("hash", 6, 9, seed=4)
    rows = pred.marked_rows()
    for k in range(5):
        c, lay = grover_power_circuit(pred, k)
        p = index_register_distribution(BE.probabilities(c), lay)
        assert abs(p[rows].sum() - p_good(k, 9, 64)) < 1e-10


def test_qft_matches_dft():
    t = 4
    for x in (0, 3, 9, 15):
        c = Circuit(t)
        for q in range(t):
            if (x >> (t - 1 - q)) & 1:
                c.x(q)
        qft(c, list(range(t)))
        ref = np.exp(2j * np.pi * x * np.arange(2 ** t) / 2 ** t) / 2 ** (t / 2)
        assert np.allclose(BE.statevector(c), ref, atol=1e-10)


@pytest.mark.parametrize("n,t,kind,M", [(4, 4, "range", 3), (5, 4, "lookup", 5), (5, 5, "hash", 11)])
def test_qpe_circuit_matches_closed_form(n, t, kind, M):
    pred = make_table(kind, n, M, seed=0)
    c, lay = qpe_counting_circuit(pred, t)
    pk = counting_register_distribution(BE.probabilities(c), lay)
    assert 0.5 * np.abs(pk - qpe_distribution(t, M, 2 ** n)).sum() < 1e-9


def test_qpe_exact_at_power_of_two_friendly_ratios():
    # M/N = 1/2 -> theta = pi/4 -> phase 1/4 exactly representable for t >= 2; M = 0 -> phase 0
    for M, k_expected in ((8, 2), (0, 0)):
        pred = make_table("range", 4, M, seed=0)
        c, lay = qpe_counting_circuit(pred, 3)
        pk = counting_register_distribution(BE.probabilities(c), lay)
        k = int(np.argmax(pk))
        assert pk[k] > 1 - 1e-9 or (M == 8 and abs(pk[2] + pk[6] - 1) < 1e-9)
        assert abs(mhat_from_k(k, 3, 16) - M) < 1e-9
    rng = np.random.default_rng(0)
    for t in (2, 5, 10):                                   # closed form at production size
        assert np.allclose(qpe_mhat(rng, t, 2048, 4096, 50), 2048, rtol=0, atol=1e-9)
        assert np.allclose(qpe_mhat(rng, t, 0, 4096, 50), 0, rtol=0, atol=1e-9)


def test_qpe_bhmt_bound_holds_with_probability_8_over_pi2():
    N, t = 256, 6
    mh = mhat_from_k(np.arange(2 ** t), t, N)
    for M in range(0, N + 1, 3):
        p = qpe_distribution(t, M, N)
        assert p[np.abs(mh - M) <= qpe_error_bound(t, M, N) + 1e-9].sum() >= 8 / math.pi ** 2 - 1e-9


def test_mlae_beam_search_matches_global_grid_mle():
    rng = np.random.default_rng(1)
    N, M, shots = 4096, 16, 32
    sch = lis_schedule(5)
    hits = grover_hits(rng, sch, shots, M, N, 60)
    th = mlae_batch(hits, sch, shots)
    mults = 2.0 * np.array(sch) + 1
    grid = np.linspace(0, np.pi / 2, 100001)
    for i in range(len(hits)):
        g = grid[np.argmin(_nll(grid[None, :], mults, hits[i:i + 1], shots)[0])]
        f_beam = _nll(np.array([[th[i]]]), mults, hits[i:i + 1], shots)[0, 0]
        f_grid = _nll(np.array([[g]]), mults, hits[i:i + 1], shots)[0, 0]
        assert f_beam <= f_grid + 1e-4                       # same mode (grid resolution only)
    assert np.median(np.abs(N * np.sin(th) ** 2 - M) / M) < 0.1


def test_iqae_interval_covers_and_is_tight():
    rng = np.random.default_rng(2)
    N, M = 4096, 64
    res = [iqae(rng, M, N, 0.05 * M / N) for _ in range(40)]
    cover = np.mean([r.ci_lo * N <= M <= r.ci_hi * N for r in res])
    assert cover >= 0.9
    assert np.median([abs(r.a_hat * N - M) / M for r in res]) < 0.05


def test_sampling_without_replacement_exact_at_full_scan_and_unbiased():
    rng = np.random.default_rng(3)
    assert np.all(sample_without_replacement(rng, 4096, 37, 4096, 20) == 37)
    est = sample_without_replacement(rng, 100, 37, 4096, 20000)
    assert abs(est.mean() / 37 - 1) < 0.03


def test_white_box_binary_search_counts_range_exactly():
    for M in (0, 1, 37, 2048, 4095, 4096):
        pred = make_table("range", 12, M, seed=0)
        cnt, ev = binary_search_count(pred)
        assert cnt == M and ev <= 13
