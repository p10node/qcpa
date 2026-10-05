import numpy as np, itertools
from join_qubo.data import synthetic_query, job_like_query, c_out, all_orders_cost
from join_qubo.classical import dp_left_deep, brute_force, greedy, genetic
from join_qubo.qubo_model import build_qubo, order_to_x, x_to_order, repair, adjacency_weight, prefix_log_cost


def test_dp_equals_brute_force():
    for n, kind, seed in [(4, "chain", 0), (5, "star", 1), (6, "cycle", 2)]:
        q = synthetic_query(n, kind, seed)
        c_dp, order = dp_left_deep(q)
        c_bf, _ = brute_force(q)
        assert abs(c_dp - c_bf) < 1e-9 * c_bf and abs(c_out(q, order) - c_dp) < 1e-9 * c_dp
    q = job_like_query(); c_dp, _ = dp_left_deep(q); c_bf, _ = brute_force(q); assert abs(c_dp - c_bf) < 1e-9 * c_bf


def test_onehot_roundtrip_and_penalty_zero_on_permutations():
    q = synthetic_query(4, "chain", 3); n = q.n; qubo = build_qubo(q, "adjacency")
    qp = build_qubo(q, "prefix_log")
    for perm in itertools.permutations(range(n)):
        assert abs(qp.energy(order_to_x(perm, n)) - prefix_log_cost(q, list(perm))) < 1e-9
        x = order_to_x(perm, n)
        assert x_to_order(x, n) == list(perm)
        # on a permutation the penalty vanishes: energy == sum of adjacency weights
        expected = sum(adjacency_weight(q, perm[p], perm[p + 1]) for p in range(n - 1))
        assert abs(qubo.energy(x) - expected) < 1e-9
    # an infeasible vector pays at least the penalty
    x = np.zeros(n * n, dtype=int); x[0] = 1
    assert qubo.energy(x) > 2 * max(adjacency_weight(q, r, s) for r in range(n) for s in range(n) if r != s)
    # prefix_log: every infeasible vector costs more than every permutation
    worst_perm = max(qp.energy(order_to_x(perm, n)) for perm in itertools.permutations(range(n)))
    rng = np.random.default_rng(1)
    for _ in range(200):
        xr = rng.integers(0, 2, n * n)
        if x_to_order(xr, n) is None:
            assert qp.energy(xr) > worst_perm


def test_repair_returns_permutation():
    rng = np.random.default_rng(0); n = 5
    for _ in range(20):
        x = rng.integers(0, 2, n * n)
        order = repair(x, n, rng)
        assert sorted(order) == list(range(n))
    perm = [3, 1, 4, 0, 2]
    assert repair(order_to_x(perm, n), n) == perm


def test_greedy_and_ga_are_valid_and_not_worse_than_random():
    q = synthetic_query(6, "star", 4)
    costs = list(all_orders_cost(q).values()); median = float(np.median(costs))
    for order in (greedy(q), genetic(q, seed=0, gens=10)):
        assert sorted(order) == list(range(6)) and c_out(q, order) <= median
