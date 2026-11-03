"""Order finding: gate level == tables == closed-form theory; semiclassical == full QFT; post-processing; baselines."""
import math

import numpy as np
from qcore import get_backend

from shor_resources.numtheory import (cf_denominators, classify_base, coprime_bases, euler_phi, gnfs_core_years,
                                      is_probable_prime, jordan_j2_ratio, mult_order, pollard_brent, trial_division)
from shor_resources.shor import (block_table, counting_marginal, qpe_distribution_from_tables, qpe_distribution_theory,
                                 semiclassical_exact, semiclassical_sample, shor_circuit, success_metrics)


def _tables(N):
    return {c: block_table(c, N)["table"] for c in [1] + coprime_bases(N)}


def test_gate_level_full_qft_matches_tables_and_theory():
    N, a, m = 15, 7, 3                      # 18 qubits on aer
    c = shor_circuit(a, N, m)
    p = get_backend("aer", seed=0).probabilities(c)
    Pg = counting_marginal(p, c.n_qubits, m)
    assert np.allclose(Pg, qpe_distribution_from_tables(a, N, m, _tables(N)), atol=1e-10)
    assert np.allclose(Pg, qpe_distribution_theory(4, m), atol=1e-10)


def test_tables_equal_theory_all_bases_all_widths():
    N = 21
    t = _tables(N)
    for a in coprime_bases(N):
        r = mult_order(a, N)
        for m in range(1, 13):
            P = qpe_distribution_from_tables(a, N, m, t)
            assert abs(P.sum() - 1) < 1e-12
            assert np.max(np.abs(P - qpe_distribution_theory(r, m))) < 1e-12


def test_semiclassical_equals_full_qft():
    for N, a in ((21, 2), (35, 2), (33, 5)):
        t = _tables(N)
        m = 2 * N.bit_length()
        S = semiclassical_exact(a, N, m, t)
        P = qpe_distribution_from_tables(a, N, m, t)
        assert 0.5 * np.abs(S - P).sum() < 1e-12
    ys = semiclassical_sample(2, 21, 10, _tables(21), 3000, np.random.default_rng(0))
    emp = np.bincount(ys, minlength=1024) / 3000
    assert 0.5 * np.abs(emp - qpe_distribution_from_tables(2, 21, 10, _tables(21))).sum() < 0.1


def test_continued_fractions_recover_reduced_period():
    N = 35
    m = 12
    Q = 2 ** m
    d = cf_denominators(Q, N)
    for a in coprime_bases(N):
        r = mult_order(a, N)
        for s in range(r):
            y = round(s * Q / r) % Q
            assert d[y] == r // math.gcd(s, r)


def test_success_probability_respects_textbook_bound():
    for N in (21, 33, 35):
        t = _tables(N)
        m = 2 * N.bit_length()
        d = cf_denominators(2 ** m, N)
        for a in coprime_bases(N):
            r = mult_order(a, N)
            sm = success_metrics(qpe_distribution_from_tables(a, N, m, t), d, a, N, r)
            assert sm["p_order_one_run"] >= 4 / math.pi ** 2 * euler_phi(r) / r - 1e-12
            assert sm["p_order_one_run"] <= euler_phi(r) / r + 0.05


def test_base_classification_and_number_theory():
    good = [b["a"] for b in map(lambda a: classify_base(a, 15), coprime_bases(15)) if b["good"]]
    assert good == [2, 4, 7, 8, 11, 13]
    for N in (15, 21, 33, 35):
        for a in coprime_bases(N):
            b = classify_base(a, N)
            if b["good"]:
                assert all(1 < f < N and N % f == 0 for f in b["factors"])
    assert abs(jordan_j2_ratio(12) - (1 - 1 / 4) * (1 - 1 / 9)) < 1e-12 and euler_phi(12) == 4


def test_classical_factorers():
    rng = np.random.default_rng(0)
    primes = [p for p in range(3, 200) if is_probable_prime(p)]
    for i, p in enumerate(primes[:20]):
        for q in primes[i + 1:i + 6]:
            N = p * q
            assert trial_division(N) == p
            f = pollard_brent(N, rng)
            assert f in (p, q)
    assert abs(gnfs_core_years(829) - 2700) < 1e-9 and gnfs_core_years(2048) > gnfs_core_years(1024) > 2700
