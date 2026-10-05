"""Validation of the Szegedy walk simulator (README section 3)."""
import networkx as nx
import numpy as np
import pytest

from qpagerank.classical import pagerank_power
from qpagerank.graphs import adjacency, paparo7
from qpagerank.metrics import compare, ties_resolved
from qpagerank.szegedy import (ALPHA, DenseWalk, SparseWalk, dense_google_matrix,
                               explicit_walk_operator, run_walk, sparse_transition)


def _random_adj(n, p, seed, dangling=()):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < p).astype(float)
    np.fill_diagonal(A, 0.0)
    for i in dangling:
        A[i] = 0.0
    return A


def test_google_matrix_is_column_stochastic_with_dangling_rows():
    A = _random_adj(6, 0.4, 0, dangling=(2, 4))
    for alpha in (0.85, 1.0):
        for policy in ("uniform", "selfloop"):
            G = dense_google_matrix(A, alpha, policy)
            assert np.allclose(G.sum(axis=0), 1.0)
            assert (G >= 0).all()
    G = dense_google_matrix(A, 1.0, "uniform")
    assert np.allclose(G[:, 2], 1 / 6)                 # dangling column -> uniform


def test_walk_operator_is_unitary_n5():
    A = _random_adj(5, 0.5, 1, dangling=(2,))
    W = explicit_walk_operator(dense_google_matrix(A, ALPHA))
    assert np.abs(W.T @ W - np.eye(25)).max() < 1e-12
    assert np.abs(W @ W.T - np.eye(25)).max() < 1e-12


def test_fast_dense_step_matches_explicit_operator_and_preserves_norm():
    A = _random_adj(5, 0.5, 2)
    G = dense_google_matrix(A, ALPHA)
    W = explicit_walk_operator(G)
    walk = DenseWalk.from_matrix(G)
    state = walk.start()
    psi = state[0].copy()
    assert abs((psi ** 2).sum() - 1.0) < 1e-12          # |psi_0> is normalised
    for _ in range(8):
        state = walk.advance(state)
        psi = (W @ psi.ravel()).reshape(5, 5)
        phi, tr = state
        assert np.abs((phi.T if tr else phi) - psi).max() < 1e-11
        assert np.abs(walk.measure(state) - (psi ** 2).sum(axis=0)).max() < 1e-12
        assert abs((psi ** 2).sum() - 1.0) < 1e-10


def test_quantum_pagerank_sums_to_one():
    for g in (nx.karate_club_graph(), paparo7()):
        A = adjacency(g)
        r = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, ALPHA)), 120)
        assert abs(r["mean"].sum() - 1.0) < 1e-10
        assert (r["mean"] >= 0).all()
        assert (r["std"] >= 0).all()


def test_classical_pagerank_matches_networkx():
    for g in (nx.karate_club_graph(), nx.les_miserables_graph(),
              nx.scale_free_graph(60, seed=4), paparo7()):
        g = nx.DiGraph(g) if g.is_directed() else g
        nodes = list(g.nodes())
        pr = pagerank_power(adjacency(g, nodes), ALPHA)["pr"]
        ref = nx.pagerank(g, alpha=ALPHA, weight=None, tol=1e-13, max_iter=500)
        assert max(abs(pr[i] - ref[n]) for i, n in enumerate(nodes)) < 1e-9


def test_sparse_alpha1_equals_dense_alpha1_on_n50():
    g = nx.barabasi_albert_graph(50, 3, seed=1)
    A = adjacency(g)
    d = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, 1.0, "selfloop")), 80)
    s = run_walk(SparseWalk.from_matrix(sparse_transition(A, "selfloop")), 80)
    assert np.abs(d["mean"] - s["mean"]).max() < 1e-12
    assert np.abs(d["std"] - s["std"]).max() < 1e-12


def test_sparse_matches_dense_on_a_digraph_with_dangling_nodes():
    g = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 1), (4, 3), (0, 5)])   # 5 is dangling
    g.add_nodes_from(range(6))
    A = adjacency(g, list(range(6)))
    d = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, 1.0, "selfloop")), 60)
    s = run_walk(SparseWalk.from_matrix(sparse_transition(A, "selfloop")), 60)
    assert np.abs(d["mean"] - s["mean"]).max() < 1e-12


@pytest.mark.parametrize("g", [nx.circular_ladder_graph(8), nx.cycle_graph(9)])
def test_vertex_transitive_graph_gives_uniform_ranks(g):
    """Automorphisms of G commute with W and fix |psi_0>, so orbits share a rank."""
    A = adjacency(g)
    q = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, ALPHA)), 150)["mean"]
    c = pagerank_power(A, ALPHA)["pr"]
    assert np.ptp(q) < 1e-12
    assert np.ptp(c) < 1e-12


def test_symmetric_graph_orbits_share_a_rank():
    """Barbell: the two ends are exchanged by an automorphism."""
    g = nx.barbell_graph(5, 2)
    A = adjacency(g)
    q = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, ALPHA)), 200)["mean"]
    n = g.number_of_nodes()
    assert np.abs(q - q[::-1]).max() < 1e-11           # the mirror is an automorphism
    assert n == 12


def test_ties_resolved_counts_pairs():
    c = np.array([0.1, 0.1, 0.1, 0.4])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    out = ties_resolved(c, q)
    assert out["tied_pairs_classical"] == 3 and out["ties_resolved_quantum"] == 3
    out = ties_resolved(c, np.array([0.1, 0.1, 0.3, 0.4]))
    assert out["tied_pairs_classical"] == 3 and out["ties_resolved_quantum"] == 2


def test_compare_is_self_consistent():
    x = np.array([0.4, 0.3, 0.2, 0.1])
    out = compare(x, x.copy())
    assert out["kendall"] == pytest.approx(1.0) and out["hub_suppression"] == pytest.approx(1.0)
    assert out["gini_classical"] == pytest.approx(out["gini_quantum"])
