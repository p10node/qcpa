import numpy as np
from qcore import Circuit, get_backend
from grover_hash.hash import gate_list, apply_classical, permutation_table, truncated_hash_table, preimages
from grover_hash.grover import apply_gates, grover_circuit, iteration_circuit, k_opt, theory_success, success_probability, oracle, n_ancillas
from grover_hash.resources import count, per_iteration_model


def test_gate_list_is_a_permutation_and_matches_vectorised_table():
    w, r = 8, 3
    gates = gate_list(w, r, seed=1)
    tab = permutation_table(w, r, seed=1)
    assert len(set(tab.tolist())) == 1 << w
    for x in (0, 1, 37, 200, 255):
        assert apply_classical(x, gates, w) == tab[x]


def test_circuit_permutation_matches_classical_bit_exactly():
    w, r = 6, 2
    gates = gate_list(w, r, seed=2); be = get_backend("numpy")
    for x in (0, 5, 33, 63):
        c = Circuit(w)
        for i in range(w):
            if (x >> i) & 1:
                c.x(i)
        apply_gates(c, gates)
        psi = be.statevector(c); k = int(np.argmax(np.abs(psi)))
        assert abs(abs(psi[k]) - 1) < 1e-12
        # qcore big-endian index -> word bits (qubit i = bit i)
        word = sum(((k >> (w - 1 - q)) & 1) << q for q in range(w))
        assert word == apply_classical(x, gates, w)


def test_oracle_marks_exactly_the_preimages():
    w, t, r = 6, 3, 2
    tab = truncated_hash_table(w, t, r, seed=0); target = int(tab[7]); sols = set(preimages(tab, target).tolist())
    gates = gate_list(w, r, seed=0); na = n_ancillas(w, t); be = get_backend("numpy")
    c = Circuit(w + na)
    for q in range(w):
        c.h(q)
    oracle(c, gates, w, t, target, list(range(w, w + na)))
    psi = be.statevector(c); n = c.n_qubits
    for k in range(len(psi)):
        anc = k & ((1 << na) - 1)            # ancilla qubits are the last (least significant) ones
        if anc:
            assert abs(psi[k]) < 1e-12
            continue
        word = sum(((k >> (n - 1 - q)) & 1) << q for q in range(w))
        expected = -1.0 if word in sols else 1.0
        assert abs(psi[k] * np.sqrt(2 ** w) - expected) < 1e-9


def test_grover_success_matches_theory_and_resource_model():
    w, t, r = 8, 4, 2
    tab = truncated_hash_table(w, t, r, seed=0); target = int(tab[3]); sols = preimages(tab, target); M = len(sols)
    be = get_backend("numpy"); ko = k_opt(1 << w, M)
    for k in (0, 1, ko):
        p = success_probability(be, grover_circuit(w, t, r, target, k), w, sols)
        assert abs(p - theory_success(1 << w, M, k)) < 1e-9
    assert theory_success(1 << w, M, ko) > 0.9
    res = count(iteration_circuit(w, t, r, target)); model = per_iteration_model(w, t, r)
    assert res["ccx"] == model["ccx"] and res["cx"] == model["cx"] and res["t_count"] == model["t_count"]
