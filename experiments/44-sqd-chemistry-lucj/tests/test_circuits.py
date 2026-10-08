"""LUCJ circuit: particle-number conservation on Aer, ffsim agreement, and the SWAP-free heavy-hex embedding."""
import numpy as np
import pytest

from sqd_chemistry import layout, lucj
from sqd_chemistry.chem import ci_strings


def _aer_probs(qc, qubits):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    c = QuantumCircuit(*qc.qregs, global_phase=qc.global_phase)
    for inst in qc.data:                       # drop measurements; Aer has no `global_phase` instruction
        if inst.operation.name in ("measure", "barrier"):
            continue
        if inst.operation.name == "global_phase":
            c.global_phase += inst.operation.params[0]
            continue
        c.append(inst.operation, [c.qubits[qc.find_bit(q).index] for q in inst.qubits])
    from qiskit import transpile
    sim = AerSimulator(method="statevector")
    c = transpile(c, basis_gates=["cx", "u", "p", "rz", "cp", "x", "sx"], optimization_level=0)
    c.save_probabilities(qubits)
    return np.asarray(sim.run(c, shots=1).result().data(0)["probabilities"])


def _ffsim_probs_in_qubit_index(vec, norb, nelec):
    """|amp|^2 over 2 norb-qubit basis states, index bit q = qcore column q (alpha p -> q = p, beta p -> norb + p)."""
    sa, sb = ci_strings(norb, nelec[0]), ci_strings(norb, nelec[1])
    p = np.abs(np.asarray(vec).reshape(len(sa), len(sb))) ** 2
    full = np.zeros(2 ** (2 * norb))
    idx = (sa[:, None] | (sb[None, :] << norb)).ravel()
    np.add.at(full, idx, p.ravel())
    return full


def test_lucj_circuit_conserves_particle_number_and_matches_ffsim(n2_10o):
    s = n2_10o
    _, pab = lucj.interaction_pairs(s.norb)
    op = lucj.lucj_operator(s.t2, s.t1, s.norb, 1, pab)
    dec = lucj.decomposed_circuit(op, s.norb, s.nelec)
    assert set(dec.count_ops()) <= {"xx_plus_yy", "cp", "p", "x", "global_phase"}
    probs = _aer_probs(dec, list(range(2 * s.norb)))
    idx = np.arange(len(probs))
    na = np.array([bin(i & 0x3FF).count("1") for i in idx])
    nb = np.array([bin(i >> 10).count("1") for i in idx])
    assert probs[(na == 5) & (nb == 5)].sum() > 1 - 1e-10       # all weight in the (5, 5) sector
    ref = _ffsim_probs_in_qubit_index(lucj.lucj_state(op, s.norb, s.nelec), s.norb, s.nelec)
    assert np.abs(probs - ref).max() < 1e-9


def test_interaction_pattern():
    pa, pab = lucj.interaction_pairs(16)
    assert pa == [(p, p + 1) for p in range(15)] and pab == [(0, 0), (4, 4), (8, 8), (12, 12)]


def test_physical_embedding_is_exact_and_swap_free(fez):
    """Small random LUCJ (norb 6, 2 alpha-beta pairs) on fake_fez: every 2q gate on a coupler, the harness transpiles
    it with routing disabled, and the noiseless output (data + ancillas) equals ffsim's with the ancillas in |0>."""
    import ffsim
    from qcore.hwjob import Item, transpile_items
    norb, nelec = 6, (3, 3)
    pa, pab = lucj.interaction_pairs(norb)
    op = ffsim.random.random_ucj_op_spin_balanced(norb, n_reps=1, interaction_pairs=(pa, pab),
                                                  with_final_orbital_rotation=True, seed=7)
    dec = lucj.decomposed_circuit(op, norb, nelec)
    cen = lucj.gate_census(dec)
    assert not cen["other_2q"]
    emb = layout.find_embedding(fez, norb, pab, cen, max_mappings=200)
    qc = layout.physical_circuit(dec, norb, emb, fez.num_qubits)
    assert layout.check_adjacency(qc, fez) == []
    cm = {tuple(sorted(e)) for e in fez.coupling_map.get_edges()}
    for p, _ in pab:                                          # ancilla adjacent to both spin-orbitals p
        assert tuple(sorted((emb.alpha[p], emb.anc[p]))) in cm and tuple(sorted((emb.beta[p], emb.anc[p]))) in cm
    assert len(set(emb.all_qubits)) == 2 * norb + len(pab)
    it = Item("t", qc, meta={"trivial_layout": True})
    transpile_items([it], fez, opt_level=1, seed=0, allow_swaps=False)
    assert it.swaps == 0 and sorted(it.physical_qubits) == sorted(emb.all_qubits)
    probs = _aer_probs(qc, emb.data_qubits + [emb.anc[p] for p, _ in pab])
    n_data = 2 * norb
    data_marg = probs.reshape(2 ** len(pab), 2 ** n_data)
    assert data_marg[1:].sum() < 1e-10                         # ancillas return to |0>
    ref = _ffsim_probs_in_qubit_index(ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nelec), op, norb=norb,
                                                          nelec=nelec), norb, nelec)
    assert np.abs(data_marg[0] - ref).max() < 1e-9


def test_ladder_search_on_synthetic_heavy_hex_rows():
    """Two 16-qubit rows joined by bridges every 4 columns hold the full 4-pair N = 16 ladder."""
    import rustworkx as rx
    G = rx.PyGraph()
    G.add_nodes_from(list(range(36)))
    for r in (0, 16):
        for c in range(15):
            G.add_edge(r + c, r + c + 1, 0.003)
    for k, c in enumerate((3, 7, 11, 15)):
        G.add_edge(c, 32 + k, 0.003)
        G.add_edge(32 + k, 16 + c, 0.003)
    emb = next(layout.enumerate_embeddings(G, 16, [(0, 0), (4, 4), (8, 8), (12, 12)], max_count=1))
    alpha, beta, anc = emb
    assert len(set(alpha) | set(beta) | set(anc.values())) == 36
    for p in (0, 4, 8, 12):
        assert G.has_edge(alpha[p], anc[p]) and G.has_edge(anc[p], beta[p])


def test_rebuild_on_a_given_embedding(fez, n2_10o):
    """`hardware_run_ibm.py --job` rebuilds on the submitted layout (pending record), not on a fresh search."""
    from sqd_chemistry import circuits as C
    dc = C.build_device_circuit("10o_eq", fez, system=n2_10o)
    emb = layout.Embedding.from_public(dc.embedding.public())
    again = C.build_device_circuit("10o_eq", fez, system=n2_10o, embedding=emb)
    assert again.label == dc.label and again.embedding.all_qubits == dc.embedding.all_qubits
    broken = layout.Embedding.from_public({**dc.embedding.public(), "alpha": dc.embedding.alpha[::-1],
                                           "beta": dc.embedding.beta[::-1]})    # ancillas no longer adjacent
    with pytest.raises(RuntimeError, match="off the coupling map"):
        C.build_device_circuit("10o_eq", fez, system=n2_10o, embedding=broken)
