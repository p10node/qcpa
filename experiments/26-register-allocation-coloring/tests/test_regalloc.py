import itertools
import numpy as np
import networkx as nx
from regalloc_q.interference import interference_graph, interval_graph, bytecode_instances, Instance
from regalloc_q.solvers import exact_spill, chaitin_briggs, dsatur_spill, meanfield_anneal, repair, is_valid, spill_cost, chromatic_number
from regalloc_q.qubo_model import build_qubo, assignment_to_x, decode, audit, true_objective


def _small_fn(a, b):
    c = a + b
    d = a * b
    e = c - d
    return e * c


def test_liveness_interference_edges():
    inst = interference_graph(_small_fn)
    G = inst.graph
    assert set(G.nodes) == {"a", "b", "c", "d", "e"}
    assert G.has_edge("a", "b") and G.has_edge("c", "d") and G.has_edge("c", "e")   # live together
    assert not G.has_edge("d", "e")   # d is dead once e is defined
    assert inst.weights["a"] >= 3      # parameter + two uses


def test_chordal_clique_equals_chromatic():
    rng = np.random.default_rng(3)
    for n in (6, 9, 12):
        inst = interval_graph(n, rng)
        assert nx.is_chordal(inst.graph)
        clique, _ = nx.max_weight_clique(inst.graph, weight=None)
        assert chromatic_number(inst) == len(clique)


def test_qubo_penalty_zero_on_feasible_and_objective_equals_spill():
    inst = interval_graph(6, np.random.default_rng(1)); k = 2
    qubo, nodes = build_qubo(inst, k)
    for choice in itertools.product(range(k + 1), repeat=6):
        spill = {nodes[i] for i in range(6) if choice[i] == k}
        colour = {nodes[i]: choice[i] for i in range(6) if choice[i] < k}
        e = qubo.energy(assignment_to_x(nodes, spill, colour, k))
        if is_valid(inst, spill, colour, k):
            assert abs(e - spill_cost(inst, spill)) < 1e-9
        else:
            assert e > sum(inst.weights.values())     # conflicts cost more than spilling everything


def test_repair_and_classical_solvers():
    inst = bytecode_instances(limit=5)[2]
    for k in (2, 3, 4):
        for fn in (chaitin_briggs, dsatur_spill, lambda I, K: meanfield_anneal(I, K, seed=0, restarts=2, steps=50)):
            s, c, _ = fn(inst, k)
            if not is_valid(inst, s, c, k):
                s, c, _ = repair(inst, s, c, k)
            assert is_valid(inst, s, c, k)
    # Chaitin-Briggs colours a k-colourable graph without spilling
    iv = interval_graph(10, np.random.default_rng(5)); chi = chromatic_number(iv)
    s, c, _ = chaitin_briggs(iv, chi)
    assert not s and is_valid(iv, s, c, chi)


def test_exact_matches_bruteforce_and_audit():
    inst = interval_graph(6, np.random.default_rng(7)); k = 2
    s, c, info = exact_spill(inst, k)
    assert info["exact"] and is_valid(inst, s, c, k)
    qubo, nodes = build_qubo(inst, k)
    a = audit(inst, k, qubo, nodes)
    assert abs(a["true_optimum"] - spill_cost(inst, s)) < 1e-9
    assert a["onehot_argmin_is_optimal"]
    assert a["global_argmin_feasible"]
