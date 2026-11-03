import itertools

import networkx as nx
import numpy as np
import pytest

from qcore import Circuit
from qubit_routing.circuits import (LogicalCircuit, interaction_matrix, kicked_ising_chain, qaoa_maxcut,
                                    random_layered)
from qubit_routing.couplings import by_name, heavy_hex
from qubit_routing.exact import exact_routing_bfs, qap_bruteforce, qap_milp, qubo_min_milp, realise_path
from qubit_routing.layouts import greedy_layout, qap_anneal
from qubit_routing.qubo_layout import (build_layout_qubo, decode_feasible, is_feasible, layout_cost, layout_to_x,
                                       repair, safe_penalty, sa_reads)
from qubit_routing.routing import Router, equivalence_fidelity, sabre_full, tracked_final_positions


def _all_energies(qubo):
    N = qubo.n
    idx = np.arange(2 ** N)
    X = ((idx[:, None] >> np.arange(N - 1, -1, -1)) & 1).astype(np.float64)
    return X, np.einsum("ij,jk,ik->i", X, qubo.Q, X) + qubo.offset


def test_devices():
    hh = heavy_hex(1, 2)
    g = hh.graph()
    assert hh.n == 21 and nx.is_connected(g) and max(d for _, d in g.degree()) == 3
    assert sum(d == 3 for _, d in g.degree()) == 2            # two hexagons share one edge: its 2 vertices have degree 3
    D = hh.dist
    assert (D == D.T).all() and (np.diag(D) == 0).all() and D.max() == hh.diameter
    gr = by_name("grid5x5")
    assert gr.n == 25 and gr.dist[0, 24] == 8 and len(gr.edges) == 40
    assert by_name("line21").dist[0, 20] == 20 and by_name("falcon7").n == 7


def test_interaction_weights():
    lc = kicked_ising_chain(6, 3)
    W = interaction_matrix(lc)
    assert np.triu(W, 1).sum() == len(lc.gates2q) == 15
    assert nx.is_isomorphic(nx.from_numpy_array((W > 0).astype(int)), nx.path_graph(6))
    Wt = interaction_matrix(lc, "time")
    assert (Wt <= W + 1e-12).all() and Wt[0, 1] > 0
    q = qaoa_maxcut(8, 1)
    assert (interaction_matrix(q).sum(axis=1) == 3).all()      # 3-regular, one RZZ per edge


def test_qubo_energy_equals_layout_cost_on_feasible():
    dev = by_name("grid2x3")
    lc = random_layered(5, 6, 3)
    W, D = interaction_matrix(lc), dev.dist
    q = build_layout_qubo(W, D, lam=0.3 * safe_penalty(W, D))
    rng = np.random.default_rng(0)
    for _ in range(50):
        lay = rng.permutation(dev.n)[:lc.n]
        x = layout_to_x(lay, dev.n)
        assert is_feasible(x, lc.n, dev.n)
        assert q.energy(x) == pytest.approx(layout_cost(lay, W, D))
        assert list(decode_feasible(x, lc.n, dev.n)) == list(lay)


@pytest.mark.parametrize("n,dev_name,family", [(3, "line5", "random"), (4, "line4", "qaoa"), (3, "line6", "random"),
                                               (4, "ring4", "random")])
def test_safe_penalty_global_minimum_is_feasible_and_optimal(n, dev_name, family):
    dev = by_name(dev_name)
    lc = qaoa_maxcut(4, 0) if family == "qaoa" else random_layered(n, 5, 7)
    W, D = interaction_matrix(lc), dev.dist
    q = build_layout_qubo(W, D)                                   # safe lambda
    assert q.n <= 21
    X, E = _all_energies(q)
    xmin = X[np.argmin(E)].astype(int)
    assert is_feasible(xmin, lc.n, dev.n)
    bf = qap_bruteforce(W, D)
    assert E.min() == pytest.approx(bf["cost"])
    # every global minimiser is feasible, and a tiny penalty breaks the encoding (all-zeros wins)
    assert all(is_feasible(X[i].astype(int), lc.n, dev.n) for i in np.flatnonzero(np.isclose(E, E.min())))
    qm = qubo_min_milp(q)
    assert qm["optimal"] and qm["energy"] == pytest.approx(E.min())
    q_bad = build_layout_qubo(W, D, lam=0.01)
    _, E_bad = _all_energies(q_bad)
    assert E_bad.min() < bf["cost"] - 1e-9


def test_milp_and_anneal_match_bruteforce():
    for dev_name, lc in [("line6", random_layered(5, 6, 1)), ("grid2x3", qaoa_maxcut(6, 2)),
                         ("falcon7", random_layered(6, 5, 4)), ("falcon7", kicked_ising_chain(6, 2))]:
        dev = by_name(dev_name)
        W, D = interaction_matrix(lc), dev.dist
        bf = qap_bruteforce(W, D)
        mi = qap_milp(W, D, time_limit=30)
        assert mi["optimal"] and mi["cost"] == pytest.approx(bf["cost"])
        assert tuple(mi["layout"]) in {tuple(l) for l in bf["layouts"]}
        qa = qap_anneal(W, D, np.random.default_rng(0), restarts=4)
        assert qa["cost"] >= bf["cost"] - 1e-9
        assert layout_cost(greedy_layout(W, D), W, D) >= bf["cost"] - 1e-9


def test_repair_and_sa_reads():
    dev = by_name("grid2x3")
    lc = qaoa_maxcut(4, 0)
    W, D = interaction_matrix(lc), dev.dist
    q = build_layout_qubo(W, D, lam=0.3 * safe_penalty(W, D))
    X, E, _ = sa_reads(q, 20, seed=3, num_sweeps=200)
    for x, e in zip(X, E):
        assert q.energy(x) == pytest.approx(e)                  # same BQM as qcore's QUBO.solve_sa
        lay = repair(x, lc.n, dev.n)
        assert len(set(lay.tolist())) == lc.n
        if is_feasible(x, lc.n, dev.n):
            assert list(lay) == list(decode_feasible(x, lc.n, dev.n))
    bf = qap_bruteforce(W, D)["cost"]
    e_best, _ = build_layout_qubo(W, D).solve_sa(num_reads=20, seed=3)      # safe lambda: never below the optimum
    assert e_best >= bf - 1e-9
    # at 0.3 x the safe bound this instance's QUBO minimum is infeasible (energy below every layout): the audit
    # in run.py certifies this per instance with the exact QUBO minimum (MILP) or an infeasible read below the best layout
    qmin = qubo_min_milp(q)
    assert qmin["optimal"] and qmin["energy"] < bf - 1e-9 and not is_feasible(qmin["x"], lc.n, dev.n)
    bad = np.zeros(lc.n * dev.n, dtype=int); bad[[0, 1, dev.n]] = 1   # logical 0 twice, logical 1 collides
    assert not is_feasible(bad, lc.n, dev.n)
    assert len(set(repair(bad, lc.n, dev.n).tolist())) == lc.n


@pytest.mark.parametrize("dev_name", ["line8", "grid3x3", "heavyhex12", "falcon7"])
def test_router_output_is_equivalent_up_to_final_permutation(dev_name):
    dev = by_name(dev_name)
    router = Router(dev, seed=5, trials=2)
    rng = np.random.default_rng(1)
    for lc in [qaoa_maxcut(6, 3), random_layered(min(7, dev.n), 6, 2), kicked_ising_chain(6, 3)]:
        lay = rng.permutation(dev.n)[:lc.n]
        res = router.route(lc, lay, keep=True)
        assert res.final_pos == tracked_final_positions(res.circuit, lay)
        assert equivalence_fidelity(lc, res.circuit, lay, res.final_pos, dev.n) > 1 - 1e-9
        # every 2q gate of the routed circuit acts on a coupling edge
        for inst in res.circuit.data:
            if inst.operation.num_qubits == 2:
                a, b = (res.circuit.find_bit(q).index for q in inst.qubits)
                assert dev.adjacency[a, b]
        assert res.n2q == len(lc.gates2q) + 3 * res.swaps
        sf = sabre_full(lc, dev, seed=0, trials=4, keep=True)
        assert sf["final_pos"] == tracked_final_positions(sf["circuit"], sf["layout"])
        assert equivalence_fidelity(lc, sf["circuit"], sf["layout"], sf["final_pos"], dev.n) > 1 - 1e-9
    # a wrong permutation is detected
    lc = random_layered(6, 6, 9)
    lay = list(range(6))
    res = router.route(lc, lay, keep=True)
    if res.swaps:
        assert equivalence_fidelity(lc, res.circuit, lay, lay, dev.n) < 0.99


def test_exact_bfs_routing():
    # one CX between the ends of a 5-qubit line: 3 SWAPs from the identity layout, 0 with a free layout
    lc = LogicalCircuit("cx_ends", "toy", 5, Circuit(5).h(0).cx(0, 4))
    dev = by_name("line5")
    assert exact_routing_bfs(lc.gates2q, 5, dev.adjacency, layout=list(range(5)))["swaps"] == 3
    assert exact_routing_bfs(lc.gates2q, 5, dev.adjacency)["swaps"] == 0
    # K4 interactions on a line need SWAPs whatever the layout
    k4 = qaoa_maxcut(4, 0)
    assert exact_routing_bfs(k4.gates2q, 4, by_name("line4").adjacency)["swaps"] >= 1
    for dev_name, lc in [("line6", qaoa_maxcut(6, 3)), ("grid2x3", random_layered(6, 6, 2)), ("falcon7", random_layered(6, 5, 5))]:
        dev = by_name(dev_name)
        ex = exact_routing_bfs(lc.gates2q, lc.n, dev.adjacency)
        assert ex["complete"]
        circ, final = realise_path(lc.circuit, ex["layout"], ex["swap_edges"], dev.adjacency)
        assert sum(g.name == "swap" for g in circ.gates) == ex["swaps"]
        assert equivalence_fidelity(lc, circ, ex["layout"], final, dev.n) > 1 - 1e-9
        # exact <= SABRE, and <= the common router from the exact layout
        assert ex["swaps"] <= sabre_full(lc, dev, seed=1, trials=8)["swaps"]
        assert ex["swaps"] <= Router(dev).route(lc, ex["layout"]).swaps
        fixed = exact_routing_bfs(lc.gates2q, lc.n, dev.adjacency, layout=ex["layout"])
        assert fixed["swaps"] == ex["swaps"]
        # multi-source search over a set of layouts = min of single-layout searches
        rng = np.random.default_rng(2)
        some = [rng.permutation(dev.n)[:lc.n] for _ in range(4)]
        multi = exact_routing_bfs(lc.gates2q, lc.n, dev.adjacency, layouts=some)["swaps"]
        assert multi == min(exact_routing_bfs(lc.gates2q, lc.n, dev.adjacency, layout=l)["swaps"] for l in some)
