import itertools
import numpy as np
import networkx as nx
from occq.model import Batch, make_batch, aborts, violations, feedback_vertex_set_exact, order_from_kept
from occq.solvers import fifo, writers_last, greedy_fvs, exact, rounds_until_all_commit, two_phase_locking
from occq.qubo_model import build_qubo, decode_linear, decode_fvs, audit_linear


def _tiny():
    # 0 writes a, 1 reads a and writes b, 2 reads b, 3 reads a and c ; edges 0->1, 0->3, 1->2 (a DAG): 0 aborts possible
    R = [frozenset({0}), frozenset({0, 1}), frozenset({1}), frozenset({0, 2})]
    W = [frozenset({0}), frozenset({1}), frozenset(), frozenset()]
    return Batch("tiny", R, W, 3, 0.0)


def test_aborts_semantics_and_dag_is_abort_free():
    b = _tiny()
    assert aborts(b, [0, 1, 2, 3])[0] == 2          # 0 commits, 1 aborts (read a), 2 commits, 3 aborts
    assert aborts(b, [2, 1, 3, 0])[0] == 0          # reverse topological order
    o, info = exact(b); assert aborts(b, o)[0] == 0


def test_exact_equals_bruteforce_over_orders():
    rng = np.random.default_rng(0)
    for _ in range(5):
        b = make_batch(6, 30, 0.99, rng)
        o, _ = exact(b); best = min(aborts(b, p)[0] for p in itertools.permutations(range(6)))
        assert aborts(b, o)[0] == best


def test_heuristics_and_iteration_terminate():
    rng = np.random.default_rng(1)
    b = make_batch(10, 50, 0.99, rng)
    for f in (fifo, writers_last, greedy_fvs):
        o = f(b); assert sorted(o) == list(range(10))
    it = rounds_until_all_commit(b, fifo); assert it["all_committed"] and it["executions"] >= 10
    tp = two_phase_locking(b, rng); assert tp["makespan"] > 0 and tp["aborts"] >= 0


def test_fvs_qubo_energy_equals_minus_kept_on_valid_assignments():
    rng = np.random.default_rng(2); b = make_batch(5, 20, 0.99, rng)
    q, meta = build_qubo(b, "fvs"); n = b.n; G = b.graph()
    kept, _ = feedback_vertex_set_exact(G); order = order_from_kept(G, kept)
    x = np.zeros(n * n)
    for p, v in enumerate(order):
        if v in kept:
            x[v * n + p] = 1
    assert abs(q.energy(x) + len(kept)) < 1e-9
    # a kept set with a violated edge costs more than keeping one vertex fewer
    if G.number_of_edges():
        i, j = next(iter(G.edges)); y = np.zeros(n * n); y[i * n + 0] = 1; y[j * n + 1] = 1
        assert q.energy(y) > -1


def test_linear_qubo_decode_and_audit():
    rng = np.random.default_rng(3); b = make_batch(5, 20, 0.99, rng); n = b.n
    q, meta = build_qubo(b, "linear")
    for perm in itertools.permutations(range(n)):
        x = np.zeros(n * n)
        for p, v in enumerate(perm):
            x[v * n + p] = 1
        assert abs(q.energy(x) - violations(b.graph(), perm)) < 1e-9
        o, ok = decode_linear(x, n); assert ok and o == list(perm)
    o, ok = decode_linear(np.zeros(n * n), n); assert not ok and sorted(o) == list(range(n))
    opt = aborts(b, exact(b)[0])[0]
    a = audit_linear(b, q, opt); assert a["min_aborts"] == opt and -1 <= a["spearman_violations_vs_aborts"] <= 1
