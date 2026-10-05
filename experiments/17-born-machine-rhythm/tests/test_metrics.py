import numpy as np

from born_rhythm import kernel, metrics


def test_mmd2_self_is_approximately_zero():
    n = 4
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(2 ** n))
    assert abs(kernel.mmd2(p, p, n)) < 1e-9


def test_mmd2_factorised_matches_brute_force():
    n = 4
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(2 ** n))
    q = rng.dirichlet(np.ones(2 ** n))
    fast = kernel.mmd2(p, q, n)
    brute = kernel.brute_force_mmd2(p, q, n)
    assert abs(fast - brute) < 1e-9
    assert fast > 0  # distinct distributions -> strictly positive MMD^2 (mixture of valid kernels)


def test_mmd2_is_symmetric_and_nonnegative():
    n = 4
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(2 ** n))
    q = rng.dirichlet(np.ones(2 ** n))
    assert abs(kernel.mmd2(p, q, n) - kernel.mmd2(q, p, n)) < 1e-9
    assert kernel.mmd2(p, q, n) >= -1e-9


def test_syncopation_known_patterns():
    # Four-on-the-floor: every onset is on the strongest local beat, next step is always
    # weaker -> zero syncopation (Longuet-Higgins & Lee 1984).
    assert metrics.syncopation_score("1000100010001000") == 0.0
    # A single note anticipating a strong beat (onset at step 7, rest at step 8, the
    # half-bar boundary): weight(8)=3, weight(7)=0 -> syncopation = 3.
    assert metrics.syncopation_score("0000000100000000") == 3.0
    # Silence: no onsets, zero syncopation by definition.
    assert metrics.syncopation_score("0000000000000000") == 0.0


def test_metrical_weight_profile_16():
    assert metrics.metrical_weight(0, 16) == 4
    assert metrics.metrical_weight(8, 16) == 3
    assert metrics.metrical_weight(4, 16) == 2 and metrics.metrical_weight(12, 16) == 2
    assert metrics.metrical_weight(1, 16) == 0 and metrics.metrical_weight(15, 16) == 0


def test_nearest_euclidean_distance_zero_on_a_euclidean_rhythm():
    from born_rhythm.data import euclidean_bits
    e = euclidean_bits(5, 16)
    assert metrics.nearest_euclidean_distance(e, ks=(3, 5, 7, 9, 11)) == 0
