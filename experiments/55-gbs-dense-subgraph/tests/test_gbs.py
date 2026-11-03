import itertools
import math

import numpy as np

from gbs_subgraph.gbs import (mean_photon_number, photon_number_distribution, pnr_collision_free,
                              scale_for_mean_photons, sector_report, takagi_real_symmetric, threshold_click_probs,
                              vacuum_probability)
from gbs_subgraph.graphs import erdos_renyi
from gbs_subgraph.hafnian import haf_repeated


def _pattern_prob(B, pat, vac):
    return abs(haf_repeated(B, pat)) ** 2 / np.prod([math.factorial(x) for x in pat]) * vac


def test_takagi_and_scaling():
    A = erdos_renyi(9, 0.4, np.random.default_rng(1))
    s, U = takagi_real_symmetric(A)
    assert np.allclose(U @ np.diag(s) @ U.T, A) and np.allclose(U.conj().T @ U, np.eye(9))
    c = scale_for_mean_photons(s, 3.0)
    assert np.isclose(mean_photon_number(c, s), 3.0) and c * s.max() < 1


def test_two_mode_squeezed_vacuum_closed_form():
    # B = [[0, t], [t, 0]]: P(n, n) = (1 - t^2) t^(2n), all other patterns 0
    t = 0.6
    s, _ = takagi_real_symmetric(np.array([[0.0, 1.0], [1.0, 0.0]]))
    vac = vacuum_probability(t, s)
    B = t * np.array([[0.0, 1.0], [1.0, 0.0]])
    for n in range(6):
        assert np.isclose(_pattern_prob(B, [n, n], vac), (1 - t * t) * t ** (2 * n))
        assert np.isclose(_pattern_prob(B, [n + 1, n], vac), 0.0)
    P, h, _ = pnr_collision_free(np.array([[0.0, 1.0], [1.0, 0.0]]), t)
    assert np.allclose(P, [1 - t * t, 0, 0, t * t * (1 - t * t)])


def test_all_patterns_with_collisions_sum_to_photon_number_law_and_one():
    # 4-mode graph: sum over every pattern with N photons (incl. collisions) == convolution law P(N); total -> 1
    A = np.array([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]], float)
    s, _ = takagi_real_symmetric(A)
    c = scale_for_mean_photons(s, 1.0)
    vac = vacuum_probability(c, s)
    PN = photon_number_distribution(c, s, 40)
    assert np.isclose(PN.sum(), 1.0, atol=1e-9)
    total = 0.0
    for N in range(0, 9):
        pN = sum(_pattern_prob(c * A, pat, vac) for pat in itertools.product(range(N + 1), repeat=4) if sum(pat) == N)
        assert np.isclose(pN, PN[N], rtol=1e-10, atol=1e-14)
        total += pN
    assert 0.98 < total <= 1.0 + 1e-12


def test_collision_free_sector_normalisation_and_c_invariance():
    A = erdos_renyi(10, 0.4, np.random.default_rng(5))
    s, _ = takagi_real_symmetric(A)
    sizes = np.bitwise_count(np.arange(1 << 10))
    conds = []
    for target in (1.0, 4.0, 9.0):
        c = scale_for_mean_photons(s, target)
        P, h, _ = pnr_collision_free(A, c)
        PN = photon_number_distribution(c, s, 20)
        assert P.sum() <= 1 + 1e-12
        for N in range(0, 11, 2):           # collision-free mass in each sector never exceeds the sector
            assert P[sizes == N].sum() <= PN[N] + 1e-12
        rep = sector_report(A, c, 4, P_cf=P, sizes=sizes)
        assert np.isclose(rep["P_cf_k"] + rep["P_outside_cf_k_sector"], 1.0)
        pk = P[sizes == 4] / P[sizes == 4].sum()
        assert np.allclose(pk, h[sizes == 4] ** 2 / (h[sizes == 4] ** 2).sum())
        conds.append(pk)
    assert np.allclose(conds[0], conds[1]) and np.allclose(conds[0], conds[2])   # k-photon law is c-independent


def test_threshold_probabilities_dominate_pnr_and_match_pattern_sums():
    A = np.array([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]], float)
    s, _ = takagi_real_symmetric(A)
    c = scale_for_mean_photons(s, 0.2)
    vac = vacuum_probability(c, s)
    Pt = threshold_click_probs(A, c)
    P, _, _ = pnr_collision_free(A, c)
    assert np.isclose(Pt.sum(), 1.0) and np.all(Pt >= P - 1e-15)
    for S in range(16):
        supp = [(S >> i) & 1 for i in range(4)]
        tot = sum(_pattern_prob(c * A, pat, vac) for pat in itertools.product(range(9), repeat=4)
                  if all((p > 0) == bool(b) for p, b in zip(pat, supp)) and sum(pat) <= 12)
        assert np.isclose(Pt[S], tot, rtol=2e-4, atol=1e-12)    # gap = photon-number truncation at 12 (6e-5 rel.)


def test_rate_of_k_photon_events_peaks_at_mean_photon_number_k():
    A = erdos_renyi(10, 0.4, np.random.default_rng(9))
    s, _ = takagi_real_symmetric(A)
    sizes = np.bitwise_count(np.arange(1 << 10))
    k = 4
    rates = []
    for f in (0.5, 0.8, 1.0, 1.25, 2.0):
        c = scale_for_mean_photons(s, f * k)
        P, _, _ = pnr_collision_free(A, c)
        rates.append(P[sizes == k].sum())
    assert int(np.argmax(rates)) == 2
