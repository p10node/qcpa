import numpy as np
import networkx as nx

from sb_community.modularity import (build_problem, coupling_matrix, modularity_of_spins,
                                      modularity_ising_hamiltonian, modularity_qubo_from_J,
                                      recursive_bisection, communities_to_labels,
                                      generalized_submatrix)


def _spins_to_partition(nodelist, s):
    a = [nodelist[i] for i in range(len(s)) if s[i] > 0]
    b = [nodelist[i] for i in range(len(s)) if s[i] <= 0]
    return [c for c in (a, b) if c]


def test_bipartition_energy_matches_networkx_modularity_for_random_partitions():
    rng = np.random.default_rng(0)
    for seed in range(5):
        g = nx.gnm_random_graph(20, 45, seed=seed)
        if g.number_of_edges() == 0:
            continue
        prob = build_problem(g)
        for _ in range(10):
            s = rng.choice([-1.0, 1.0], size=prob.n)
            Q = modularity_of_spins(prob.B, prob.m, s)
            Q_nx = nx.community.modularity(g, _spins_to_partition(prob.nodelist, s), weight="weight")
            assert abs(Q - Q_nx) < 1e-9


def test_ising_hamiltonian_energy_matches_modularity_up_to_sign():
    g = nx.karate_club_graph()
    prob = build_problem(g)
    H = modularity_ising_hamiltonian(prob.B, prob.m)
    rng = np.random.default_rng(1)
    for _ in range(10):
        s = rng.choice([-1.0, 1.0], size=prob.n)
        bits = "".join("0" if si > 0 else "1" for si in s)
        Q = modularity_of_spins(prob.B, prob.m, s)
        assert abs(H.energy_of_bitstring(bits) - (-Q)) < 1e-9


def test_qubo_energy_matches_modularity():
    g = nx.karate_club_graph()
    prob = build_problem(g)
    J = coupling_matrix(prob.B, prob.m)
    qubo = modularity_qubo_from_J(J)
    rng = np.random.default_rng(2)
    for _ in range(10):
        x = rng.integers(0, 2, prob.n)
        s = 1 - 2 * x.astype(float)
        F = 0.5 * float(s @ J @ s)
        assert abs(qubo.energy(x) - (-F)) < 1e-9


def test_recursive_bisection_stops_and_improves_on_trivial_partition():
    g = nx.karate_club_graph()
    prob = build_problem(g)

    def spectral_fn(J):
        w, V = np.linalg.eigh(J)
        s = np.sign(V[:, -1])
        s[s == 0] = 1.0
        return s

    comms = recursive_bisection(prob, spectral_fn)
    assert len(comms) >= 2
    Q = nx.community.modularity(g, comms, weight="weight")
    assert Q > 0.3  # karate club has well known Q ~ 0.4 at the optimum


def test_generalized_submatrix_row_sums_zero_within_subset():
    g = nx.karate_club_graph()
    prob = build_problem(g)
    idx = np.arange(10)
    Bg = generalized_submatrix(prob.B, idx)
    assert np.allclose(Bg.sum(axis=1), 0.0, atol=1e-9)
