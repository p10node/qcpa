import numpy as np, networkx as nx
from qcore import Hamiltonian, get_backend
from qaoa_maxcut.qaoa import qaoa_circuit, energy_fn
from qaoa_maxcut.classical import exact_maxcut, cut_value, qp_relaxation, greedy_local_search


def test_maxcut_hamiltonian_matches_cut():
    g = nx.random_regular_graph(3, 8, seed=1)
    H = Hamiltonian.maxcut(g)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 2, 8)
        assert -H.energy_of_bitstring("".join(map(str, x))) == cut_value(g, x)


def test_qaoa_p1_beats_random_and_warm_start_state_is_relaxation():
    g = nx.random_regular_graph(3, 6, seed=2)
    H = Hamiltonian.maxcut(g); be = get_backend("numpy")
    emin, emax = exact_maxcut(H)
    f = energy_fn(be, H, 1)
    np.testing.assert_allclose(f([0.0, 0.0]), -g.number_of_edges() / 2, atol=1e-9)  # uniform superposition: half the edges
    assert f([0.616, 0.393]) < -g.number_of_edges() / 2 - 1.0  # literature p=1 angles beat random cut
    warm = qp_relaxation(g)
    c = qaoa_circuit(H, [], [], warm=warm)
    p = be.probabilities(c)
    # marginal P(q=1) must equal c_q
    n = 6
    for q in range(n):
        idx = np.arange(2 ** n); bit = (idx >> (n - 1 - q)) & 1
        assert abs(p[bit == 1].sum() - warm[q]) < 1e-9
