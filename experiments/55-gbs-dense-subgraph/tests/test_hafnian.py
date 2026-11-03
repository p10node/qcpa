import networkx as nx
import numpy as np
import pytest

from gbs_subgraph.hafnian import (all_principal_hafnians, double_factorial, haf_bruteforce, haf_dp,
                                  haf_power_trace, haf_repeated)


def _rand_sym(rng, n, complex_=False):
    A = rng.normal(size=(n, n))
    if complex_:
        A = A + 1j * rng.normal(size=(n, n))
    return A + A.T


@pytest.mark.parametrize("n", [0, 2, 4, 6, 8])
@pytest.mark.parametrize("complex_", [False, True])
def test_hafnian_algorithms_match_matching_enumeration(n, complex_):
    rng = np.random.default_rng(100 + n)
    for _ in range(3):
        A = _rand_sym(rng, n, complex_) if n else np.zeros((0, 0))
        ref = haf_bruteforce(A)
        assert np.isclose(haf_dp(A), ref, rtol=1e-10, atol=1e-10)
        assert np.isclose(haf_power_trace(A), ref, rtol=1e-8, atol=1e-8)
        if n:
            assert np.isclose(all_principal_hafnians(A)[(1 << n) - 1], ref, rtol=1e-10, atol=1e-10)


def test_all_principal_hafnians_every_subset():
    rng = np.random.default_rng(7)
    A = _rand_sym(rng, 7)
    h = all_principal_hafnians(A)
    for mask in range(1 << 7):
        idx = [i for i in range(7) if mask >> i & 1]
        assert np.isclose(h[mask], haf_bruteforce(A[np.ix_(idx, idx)]), atol=1e-10)


@pytest.mark.parametrize("m", range(1, 8))
def test_complete_graph_hafnian_is_double_factorial(m):
    K = np.ones((2 * m, 2 * m)) - np.eye(2 * m)
    want = double_factorial(2 * m - 1)
    assert all_principal_hafnians(K)[-1] == want
    assert round(haf_power_trace(K)) == want


def test_known_perfect_matching_counts_and_odd_size():
    def adj(G):
        return nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    assert round(haf_power_trace(adj(nx.petersen_graph()))) == 6
    assert all_principal_hafnians(adj(nx.convert_node_labels_to_integers(nx.hypercube_graph(3))))[-1] == 9
    assert all_principal_hafnians(adj(nx.convert_node_labels_to_integers(nx.hypercube_graph(4))))[-1] == 272
    assert all_principal_hafnians(adj(nx.cycle_graph(10)))[-1] == 2
    assert haf_bruteforce(np.ones((5, 5))) == 0 and haf_power_trace(np.ones((5, 5))) == 0


def test_repeated_rows_use_off_diagonal_copies():
    t = 0.3
    for l in range(1, 5):          # single mode, 2l photons: Haf = (2l-1)!! t^l
        assert np.isclose(haf_repeated(np.array([[t]]), [2 * l]), double_factorial(2 * l - 1) * t ** l)
