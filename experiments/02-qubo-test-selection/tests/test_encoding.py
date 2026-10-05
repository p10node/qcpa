import numpy as np

from tcs_qubo.data import generate_instance, defects4j_style_instance, coverage_matrix
from tcs_qubo.model import build_qubo, default_lam_c, DEFAULT_LAM_F, DEFAULT_MU
from tcs_qubo.baselines import exact_solve, greedy_select, local_search_repair
from tcs_qubo.metrics import coverage_fraction, is_feasible, n_flaky_selected


def manual_energy(instance, x, lam_c, lam_f, mu):
    """Direct evaluation of the objective as written in the README/spec, independent of QUBO."""
    A = coverage_matrix(instance)
    x = np.asarray(x, float)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    e = float(weights @ x)
    coverage = A @ x
    e += lam_c * float(np.sum((1 - coverage) ** 2))
    n = instance.n_tests
    overlap = A.T @ A
    for i in range(n):
        for j in range(i + 1, n):
            e += mu * overlap[i, j] * x[i] * x[j]
    return e


def test_qubo_energy_matches_manual_formula():
    inst = generate_instance(8, seed=1)
    lam_c, lam_f, mu = 4.0, DEFAULT_LAM_F, DEFAULT_MU
    qubo = build_qubo(inst, lam_c=lam_c, lam_f=lam_f, mu=mu)
    rng = np.random.default_rng(0)
    for _ in range(30):
        x = rng.integers(0, 2, inst.n_tests)
        np.testing.assert_allclose(qubo.energy(x), manual_energy(inst, x, lam_c, lam_f, mu), atol=1e-8)


def test_exact_solve_matches_bruteforce():
    inst = generate_instance(8, seed=2)
    qubo = build_qubo(inst)
    e_fast, x_fast = exact_solve(qubo)
    e_bf, x_bf = qubo.bruteforce()
    assert abs(e_fast - e_bf) < 1e-6
    # optima need not be unique bit-for-bit, but energies (and hence feasibility/cost) must match
    assert abs(qubo.energy(x_fast) - qubo.energy(x_bf)) < 1e-6


def test_generated_instances_are_always_coverable():
    """Every requirement must be reachable by >= 1 test (data.py's feasibility guarantee); each
    test's *initial* random draw covers 2-5 requirements, though the post-hoc patch step that
    repairs any orphan requirement may push a test slightly past 5 -- that is intentional and
    documented in data.py, so we only check the lower bound here."""
    for n in (8, 12, 16, 20):
        for seed in range(3):
            inst = generate_instance(n, seed=seed)
            A = coverage_matrix(inst)
            assert np.all(A.sum(axis=1) >= 1), "every requirement must be covered by >= 1 test"
            for t in inst.tests:
                assert len(t.covers) >= 2


def test_lam_c_dominance_is_scale_invariant():
    """Once lam_c dominates the linear weight term, *which* x minimises the QUBO should depend
    only on the coverage structure, not on the exact magnitude of lam_c. This is the property
    default_lam_c() is supposed to guarantee (see model.py's LAM_C_SAFETY docstring); it does NOT
    guarantee the minimiser is fully feasible (see test_squared_penalty_can_prefer_undercoverage
    below and README S6) -- only that raising lam_c further cannot change the answer."""
    for n in (8, 12, 16):
        inst = generate_instance(n, seed=0)
        lo = build_qubo(inst, lam_c=default_lam_c(inst, DEFAULT_LAM_F, safety=3.0))
        hi = build_qubo(inst, lam_c=default_lam_c(inst, DEFAULT_LAM_F, safety=10.0))
        _, x_lo = exact_solve(lo)
        _, x_hi = exact_solve(hi)
        np.testing.assert_array_equal(x_lo, x_hi)


def test_exact_cover_instance_is_found_feasible():
    """Sanity check on the 'nice' case: when the tests' coverage sets truly partition R (no
    overlap at all), the squared penalty has a zero-penalty feasible solution and the exact
    solve must find it -- confirms the encoding is correct, not merely that lam_c is large."""
    from tcs_qubo.data import TestCase, Instance
    tests = [
        TestCase("t0", cost=1.0, flakiness=0.0, covers=frozenset({0, 1})),
        TestCase("t1", cost=1.0, flakiness=0.0, covers=frozenset({2, 3})),
        TestCase("t2", cost=1.0, flakiness=0.0, covers=frozenset({4, 5})),
    ]
    inst = Instance(name="exact_cover_toy", tests=tests, n_requirements=6, meta={})
    qubo = build_qubo(inst)
    e, x = exact_solve(qubo)
    assert is_feasible(inst, x)
    assert coverage_fraction(inst, x) == 1.0
    np.testing.assert_array_equal(x, [1, 1, 1])


def test_squared_penalty_can_prefer_undercoverage_over_redundancy():
    """Documented finding (README S6, reproduced with real numbers there): because
    (1 - cov_r)^2 penalises overcoverage exactly as much as undercoverage of the same
    magnitude, when the only tests that would cover a remaining requirement also redundantly
    double-cover requirements that are already covered, the QUBO's unconstrained optimum can
    prefer leaving it uncovered rather than pay for the resulting overcoverage elsewhere. No
    value of lam_c changes this (see test_lam_c_dominance_is_scale_invariant above) -- only a
    different penalty shape (e.g. the at-least-one + slack-bit encoding discussed in README S2)
    would remove it. Greedy, which is a constructive heuristic and not derived from this QUBO
    objective, is unaffected and always reaches full coverage (see README S6 for how often this
    actually happens across the synthetic benchmark: about 1/20 of instances have a fully
    feasible exact optimum)."""
    inst = generate_instance(8, seed=0)  # a concrete, previously-verified instance with this property
    qubo = build_qubo(inst)
    _, x = exact_solve(qubo)
    assert not is_feasible(inst, x)
    assert coverage_fraction(inst, x) < 1.0
    x_greedy = greedy_select(inst, lam_f=DEFAULT_LAM_F)
    assert is_feasible(inst, x_greedy)
    assert coverage_fraction(inst, x_greedy) == 1.0


def test_greedy_selection_is_feasible():
    for n in (8, 12, 16, 20):
        for seed in range(3):
            inst = generate_instance(n, seed=seed)
            x = greedy_select(inst, lam_f=DEFAULT_LAM_F)
            assert is_feasible(inst, x)
            assert coverage_fraction(inst, x) == 1.0


def test_flakiness_term_reduces_flaky_selection():
    """Two tests cover the same single requirement; test A is expensive+flaky, test B is
    equally cheap but not flaky, and every other requirement needs some other test. With
    lam_f=0 the optimiser is indifferent (ties broken by float noise); with lam_f>0 it must
    strictly prefer B."""
    from tcs_qubo.data import TestCase, Instance
    tests = [
        TestCase("A_flaky", cost=1.0, flakiness=0.9, covers=frozenset({0})),
        TestCase("B_clean", cost=1.0, flakiness=0.0, covers=frozenset({0})),
        TestCase("C_other", cost=1.0, flakiness=0.0, covers=frozenset({1})),
    ]
    inst = Instance(name="toy", tests=tests, n_requirements=2, meta={})
    qubo = build_qubo(inst, lam_c=default_lam_c(inst, lam_f=3.0), lam_f=3.0, mu=0.0)
    _, x = exact_solve(qubo)
    assert x[0] == 0 and x[1] == 1  # picks the non-flaky test, not the flaky one
    assert n_flaky_selected(inst, x) == 0


def test_defects4j_style_instance_is_feasible_and_solvable():
    inst = defects4j_style_instance()
    assert inst.n_tests == 10
    qubo = build_qubo(inst)
    e, x = exact_solve(qubo)
    assert is_feasible(inst, x)


def test_local_search_repair_never_increases_energy():
    inst = generate_instance(10, seed=5)
    qubo = build_qubo(inst)
    rng = np.random.default_rng(3)
    x0 = rng.integers(0, 2, inst.n_tests)
    e0 = qubo.energy(x0)
    x1 = local_search_repair(qubo, x0)
    assert qubo.energy(x1) <= e0 + 1e-9
