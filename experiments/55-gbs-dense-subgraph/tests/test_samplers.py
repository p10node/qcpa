import itertools

import numpy as np

from gbs_subgraph import exact, samplers
from gbs_subgraph.graphs import erdos_renyi, make_instances, planted_clique
from gbs_subgraph.hafnian import masks_by_popcount, popcount


def test_densest_k_bruteforce_matches_ilp_and_explicit_enumeration():
    for i, (n, p, k) in enumerate([(10, 0.4, 4), (12, 0.3, 5), (13, 0.5, 6), (14, 0.25, 7)]):
        rng = np.random.default_rng(i)
        A = planted_clique(n, p, k - 1, rng) if i % 2 else erdos_renyi(n, p, rng)
        bf = exact.brute_force(A, k)
        ref = max(int(A[np.ix_(c, c)].sum() // 2) for c in map(list, itertools.combinations(range(n), k)))
        il = exact.ilp(A, k, time_limit=30)
        assert bf["edges"] == ref == il["edges"] and il["optimal"]
        assert popcount(np.array([il["mask"]]))[0] == k


def test_best_of_S_formula_matches_monte_carlo():
    rng = np.random.default_rng(3)
    e = rng.integers(0, 6, size=40)
    p = rng.random(40); p /= p.sum()
    S_grid = [1, 3, 10]
    exact_vals = samplers.best_of_S(p, e, S_grid)
    draws = rng.choice(40, size=(20000, 10), p=p)
    mc = [np.max(e[draws[:, :S]], axis=1).mean() for S in S_grid]
    assert np.allclose(exact_vals, mc, atol=0.03)
    assert np.isclose(exact_vals[0], p @ e)
    # post-selected device shots: q = 1 recovers the plain formula, q < 1 is worse
    assert np.allclose(samplers.best_of_S(p, e, S_grid, q=1.0), exact_vals)
    assert np.all(samplers.best_of_S(p, e, S_grid, q=0.1) <= exact_vals + 1e-12)


def test_first_moment_controls():
    n, k = 9, 4
    levels = masks_by_popcount(n)
    km = levels[k]
    bits = samplers.mask_to_bits(km, n)
    rng = np.random.default_rng(1)
    target_law = rng.random(km.size) ** 3
    target_law /= target_law.sum()
    pi = samplers.inclusion_marginals(target_law, bits)
    assert np.isclose(pi.sum(), k)
    p_me, w, err = samplers.cps_fit(bits, pi)
    assert err < 1e-9 and np.allclose(samplers.inclusion_marginals(p_me, bits), pi, atol=1e-9)
    w = rng.random(n) + 0.1
    p_ss = samplers.successive_sampling_dist(w, k, levels, km)
    assert np.isclose(p_ss.sum(), 1.0)
    mc = samplers.successive_sample(w, k, np.random.default_rng(2), 4000)
    idx = {int(m): i for i, m in enumerate(km)}
    emp = np.bincount([idx[int(m)] for m in mc], minlength=km.size) / 4000
    assert np.allclose(samplers.inclusion_marginals(emp, bits), samplers.inclusion_marginals(p_ss, bits), atol=0.03)


def test_beta_fit_recovers_a_planted_exponent():
    rng = np.random.default_rng(4)
    e = rng.integers(0, 10, size=3000)
    for beta in (0.0, 2.0, 5.0):
        p = np.where(e > 0, np.maximum(e, 1e-300) ** beta, 0.0)
        p /= p.sum()
        assert abs(samplers.fit_beta(p, e, 6)["beta"] - beta) < 1e-6


def test_local_search_greedy_and_shrink_return_valid_k_sets():
    A = erdos_renyi(14, 0.35, np.random.default_rng(8))
    k = 6
    opt = exact.brute_force(A, k)["edges"]
    curve = samplers.local_search(A, k, 500, np.random.default_rng(0))
    assert curve.shape == (500,) and np.all(np.diff(curve) >= 0) and curve[-1] <= opt
    g = samplers.greedy_peel(A, k)
    assert bin(g).count("1") == k
    gb = samplers.bool_from_mask(g, 14)
    first = samplers.local_search(A, k, 50, np.random.default_rng(0), first=gb)
    assert first[0] == int(A[np.ix_(gb, gb)].sum() // 2)
    big = masks_by_popcount(14)[9]
    shr = samplers.shrink_masks(A, big, k)
    assert np.all(popcount(shr) == k) and np.all((shr & ~big) == 0)
    assert samplers.shrink_masks(A, np.array([(1 << 14) - 1]), k)[0] == g    # shrinking everything = greedy peeling


def test_greedy_and_masks_beyond_64_vertices():
    A = erdos_renyi(90, 0.3, np.random.default_rng(11))
    g = samplers.greedy_peel(A, 8)
    gb = samplers.bool_from_mask(g, 90)
    assert gb.sum() == 8 and samplers.mask_from_bool(gb) == g
    sub = A[np.ix_(gb, gb)].sum() // 2
    assert sub >= 12                       # a min-degree peel of G(90, 0.3) keeps a dense 8-set, not a sparse one


def test_instances_are_seeded_per_instance():
    a = make_instances(0, 2, families=["er16", "planted-block"])
    b = make_instances(0, 2, families=["er16", "planted-block"])
    assert all(np.array_equal(x["A"], y["A"]) for x, y in zip(a, b))
    assert not np.array_equal(a[0]["A"], a[1]["A"])
    m = make_instances(0, 1, families=["matchless"])[0]
    from gbs_subgraph.hafnian import all_principal_hafnians
    km = masks_by_popcount(16)[6]
    e = samplers.edge_counts(m["A"], km)
    h = all_principal_hafnians(m["A"], max_size=6)[km]
    assert np.all(h[e == e.max()] == 0)       # the adversarial family: no optimal 6-set has a perfect matching
