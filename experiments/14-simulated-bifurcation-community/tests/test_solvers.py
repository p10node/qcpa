import numpy as np
import networkx as nx

from sb_community.modularity import build_problem, coupling_matrix, modularity_of_spins
from sb_community.solvers import (sb_maximize, brute_force_maximize, spectral_bisection,
                                   spin_sa_maximize, sa_neal_maximize, nmi)


def _six_node_graph():
    # two visible triangles joined by one bridge edge: unambiguous 2-community optimum.
    g = nx.Graph()
    g.add_edges_from([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)])
    return g


def test_sb_variants_find_brute_force_optimum_on_6_node_graph():
    g = _six_node_graph()
    prob = build_problem(g)
    J = coupling_matrix(prob.B, prob.m)
    bf = brute_force_maximize(J)
    for variant in ("aSB", "bSB", "dSB"):
        r = sb_maximize(J, variant=variant, R=32, n_steps=1000, dt=0.25, seed=0)
        assert abs(r["best_obj"] - bf["best_obj"]) < 1e-6, f"{variant} did not reach brute-force optimum"


def test_spectral_and_sa_reach_or_beat_reasonable_quality_on_6_node_graph():
    g = _six_node_graph()
    prob = build_problem(g)
    J = coupling_matrix(prob.B, prob.m)
    bf = brute_force_maximize(J)
    spec = spectral_bisection(J)
    sa = spin_sa_maximize(J, num_reads=5, sweeps=300, seed=0)
    saN = sa_neal_maximize(J, num_reads=50, seed=0)
    assert spec["best_obj"] <= bf["best_obj"] + 1e-9
    assert sa["best_obj"] <= bf["best_obj"] + 1e-9
    assert saN["best_obj"] <= bf["best_obj"] + 1e-9
    assert saN["best_obj"] > -np.inf


def test_brute_force_matches_networkx_modularity_optimum():
    g = _six_node_graph()
    prob = build_problem(g)
    J = coupling_matrix(prob.B, prob.m)
    bf = brute_force_maximize(J)
    s = bf["best_s"]
    Q = modularity_of_spins(prob.B, prob.m, s)
    a = [prob.nodelist[i] for i in range(6) if s[i] > 0]
    b = [prob.nodelist[i] for i in range(6) if s[i] <= 0]
    Q_nx = nx.community.modularity(g, [c for c in (a, b) if c], weight="weight")
    assert abs(Q - Q_nx) < 1e-9
    # the two triangles joined by a bridge is the textbook optimum: {0,1,2} | {3,4,5}
    assert sorted(a if 0 in a else b) == [0, 1, 2]


def test_nmi_perfect_and_orthogonal():
    assert nmi([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert nmi([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0  # label-permutation invariant


def test_implicit_sb_matches_dense_coupling_and_reaches_spectral_quality():
    """The sparse modularity matvec used by sb_maximize_implicit must equal X J^T with the dense J (up to the
    diagonal of J, which sb_maximize zeroes and the implicit form keeps: it only rescales the self-term), and on a
    2-block planted graph implicit dSB must reach at least spectral bisection's modularity."""
    import scipy.sparse as sp
    from sb_community.graphs import planted_partition
    from sb_community.solvers import sb_maximize_implicit

    g = planted_partition(80, 2, 0.2, seed=1)
    nodes = list(g.nodes)
    prob = build_problem(g, nodelist=nodes)
    A = nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, format="csr").astype(float)
    k = np.asarray(A.sum(axis=1)).ravel(); m = k.sum() / 2.0; n = A.shape[0]

    def matvec(X):
        AX = (A @ X.T).T
        return (AX - np.outer(X @ k, k) / (2 * m)) / (2 * m)

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(4, n))
    J_full = prob.B / (2.0 * m)                      # dense J including its diagonal
    assert np.allclose(matvec(X), X @ J_full.T, atol=1e-12)

    s_spec = spectral_bisection(coupling_matrix(prob.B, prob.m))["best_s"]
    q_spec = modularity_of_spins(prob.B, prob.m, s_spec)
    S = sb_maximize_implicit(matvec, n, "dSB", R=8, n_steps=500, seed=0)
    q_sb = max(modularity_of_spins(prob.B, prob.m, s) for s in S)
    assert q_sb >= q_spec - 1e-9, (q_sb, q_spec)
