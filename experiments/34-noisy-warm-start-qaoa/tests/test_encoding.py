import itertools
import numpy as np
import networkx as nx
from qcore import Hamiltonian, get_backend

from noisy_wsqaoa.assignment import (build_qubo, feasible_mask, is_permutation, bits_matrix, exact_assignment,
                                     greedy_assignment, perm_to_x, audit, random_costs)
from noisy_wsqaoa.classical import cut_value, uniform_sampling_baseline, warm_vector
from noisy_wsqaoa.qaoa import qaoa_circuit, product_state_circuit


def test_feasibility_decoder_is_permutation_matrix():
    feas = feasible_mask(3)
    assert feas.sum() == 6                                   # 3! permutation matrices among 2^9 bitstrings
    B = bits_matrix(9)
    for idx in range(512):
        assert feas[idx] == is_permutation(B[idx], 3)
    for perm in itertools.permutations(range(3)):
        x = perm_to_x(perm); assert feas[int("".join(map(str, x)), 2)]
    assert not is_permutation([1, 1, 0, 0, 0, 1, 0, 0, 0])   # two slots for item 0, none for item 2
    assert not is_permutation([1, 0, 0, 1, 0, 0, 0, 0, 1])   # slot 0 used twice


def test_assignment_qubo_energy_equals_cost_on_permutations_and_argmin_is_optimal():
    rng = np.random.default_rng(3)
    for _ in range(5):
        cost = random_costs(rng)
        q, lam = build_qubo(cost)
        for perm in itertools.permutations(range(3)):
            assert abs(q.energy(perm_to_x(perm)) - sum(cost[i, perm[i]] for i in range(3))) < 1e-9
        E = q.to_hamiltonian().diagonal()
        B = bits_matrix(9)
        for idx in rng.integers(0, 512, 20):
            assert abs(E[idx] - q.energy(B[idx])) < 1e-9     # Hamiltonian diagonal is big-endian and matches the QUBO
        a = audit(q, cost)
        assert a["argmin_feasible"] and a["argmin_cost_optimal"] and a["penalty_gap"] > 0
        opt, _ = exact_assignment(cost); g, _ = greedy_assignment(cost)
        assert g >= opt


def test_maxcut_hamiltonian_matches_cut():
    g = nx.random_regular_graph(3, 8, seed=1); H = Hamiltonian.maxcut(g)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 2, 8)
        assert -H.energy_of_bitstring("".join(map(str, x))) == cut_value(g, x)


def test_warm_start_product_state_marginals():
    x = np.array([1, 0, 0, 1, 1, 0]); c = warm_vector(x, 0.1)
    p = get_backend("numpy").probabilities(product_state_circuit(c))
    B = bits_matrix(6)
    for q in range(6):
        assert abs(p[B[:, q] == 1].sum() - c[q]) < 1e-12
    assert abs(p[int("".join(map(str, x)), 2)] - 0.9 ** 6) < 1e-12
    # zero QAOA layers of the warm-started circuit == the product state
    g = nx.random_regular_graph(3, 6, seed=2)
    p2 = get_backend("numpy").probabilities(qaoa_circuit(Hamiltonian.maxcut(g), [], [], warm=c))
    np.testing.assert_allclose(p, p2, atol=1e-12)


def test_uniform_baseline_exact():
    E = np.array([0.0, -1.0, -1.0, 0.0])
    u = uniform_sampling_baseline(E, shots=1)
    assert u["p_optimal"] == 0.5 and abs(u["mean_ratio"] - 0.5) < 1e-12 and abs(u["best_of_shots_ratio"] - 0.5) < 1e-12
    assert abs(uniform_sampling_baseline(E, shots=2)["best_of_shots_ratio"] - 0.75) < 1e-12
