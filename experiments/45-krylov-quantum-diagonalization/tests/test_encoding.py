"""Unit tests: matrix elements, symmetry handling, referees, Trotter circuits, MPS tools, device mapping."""
import math

import numpy as np
import pytest
import scipy.linalg as sla

from qcore import Hamiltonian, get_backend
from krylov_qd.circuits import logical_cz_count, prepare, to_device, trotter_circuit, trotter_states_mps
from krylov_qd.exact import ed_ground_state, full_hamiltonian, tfim_free_fermion_e0
from krylov_qd.heuristic import bfs_order, cipsi_order
from krylov_qd.models import FAMILIES, U64, SpinModel, neel_config, tfim_chain, xxz_chain
from krylov_qd.skqd import curve, wilson
from krylov_qd.states import DenseState, uniform_sector
from krylov_qd.subspace import projected_hamiltonian, recover_configurations, subspace_energy

RING6 = tuple((i, (i + 1) % 6) for i in range(6))
MODELS = [xxz_chain(8, 1.0), xxz_chain(7, 0.5), tfim_chain(8, 1.0), tfim_chain(6, 0.5),
          SpinModel("xxz", 6, RING6, delta=0.7, graph="ring"), SpinModel("tfim", 6, RING6, h=0.8, graph="ring")]


def dense(model):
    return Hamiltonian(model.pauli_terms(), n_qubits=model.n).to_matrix()


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.label)
def test_projected_matrix_elements_match_dense(model):
    Hd = dense(model)
    assert np.allclose(full_hamiltonian(model).toarray(), Hd.real) and np.allclose(Hd.imag, 0)
    rng = np.random.default_rng(1)
    S = np.sort(rng.choice(2 ** model.n, size=min(40, 2 ** model.n), replace=False)).astype(U64)
    HS = projected_hamiltonian(model, S, symmetric=False).toarray()
    assert np.allclose(HS, Hd.real[np.ix_(S.astype(int), S.astype(int))])


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.label)
def test_full_basis_skqd_reproduces_ed(model):
    E_exact = np.linalg.eigvalsh(dense(model))[0]
    allx = np.arange(2 ** model.n, dtype=U64)
    assert subspace_energy(model, allx) == pytest.approx(E_exact, abs=1e-9)
    E_ed, _, _ = ed_ground_state(model)
    assert E_ed == pytest.approx(E_exact, abs=1e-9)


def test_symmetry_filters():
    m = xxz_chain(6)
    x = m.from_strings(["010101", "011101", "000111", "111111"])
    assert list(m.sector_ok(x)) == [True, False, True, False]
    assert list(m.prepare(x)) == [int("010101", 2), int("000111", 2)]
    t = tfim_chain(5, 1.0)
    a, b = t.from_strings(["01101", "10010"])          # a flip pair → same representative
    assert t.canon(np.array([a]))[0] == t.canon(np.array([b]))[0] == min(a, b)
    # flip-symmetric sector of a TFIM: spectrum = eigenvalues of H on the P = +1 subspace
    t = tfim_chain(6, 0.7)
    Hd = dense(t).real
    P = np.zeros_like(Hd)
    for x in range(64):
        P[x ^ 63, x] = 1.0
    w, V = np.linalg.eigh(Hd)
    even = [wi for wi, v in zip(w, V.T) if np.allclose(P @ v, v, atol=1e-8)]
    reps = np.arange(32, dtype=U64)
    ws = np.linalg.eigvalsh(projected_hamiltonian(t, reps).toarray())
    assert np.allclose(sorted(ws), sorted(even)[:len(ws)], atol=1e-9) and len(even) == 32


def test_free_fermion_tfim():
    for n, h in ((8, 1.0), (9, 0.5), (10, 1.7)):
        E, _, _ = ed_ground_state(tfim_chain(n, h))
        assert tfim_free_fermion_e0(n, 1.0, h) == pytest.approx(E, abs=1e-9)


def test_known_heisenberg_energy():
    # spin-1/2 open Heisenberg chain, L = 8: E0 = -3.374932598688 (S·S units) → ×4 in Pauli units
    E, _, _ = ed_ground_state(xxz_chain(8, 1.0))
    assert E == pytest.approx(4 * -3.374932598688, abs=1e-8)


@pytest.mark.parametrize("fk", ["xxz_d1", "xxz_d0.5", "tfim_h1_z", "tfim_h1_x"])
def test_trotter_circuit_vs_exact_evolution(fk):
    fam = FAMILIES[fk]
    m = fam.model(6)
    be = get_backend("numpy")
    H = full_hamiltonian(m).toarray()
    psi0 = be.statevector(prepare(m, fam.psi0))
    t = 0.4
    ex = sla.expm(-1j * H * t) @ psi0
    infid = []
    for steps in (4, 8):
        psi = be.statevector(trotter_circuit(m, fam.psi0, t / steps, steps))
        infid.append(1 - abs(np.vdot(ex, psi)) ** 2)
        unmerged = be.statevector(trotter_circuit(m, fam.psi0, t / steps, steps, merge=False))
        assert abs(np.vdot(psi, unmerged)) ** 2 == pytest.approx(1.0, abs=1e-12)
    assert infid[1] < 1e-4
    assert infid[0] / infid[1] > 10              # second order: infidelity ∝ dt^4 (ratio 16)


def test_initial_states_and_cz_count():
    m = xxz_chain(6)
    assert neel_config(m) == int("010101", 2)
    c = trotter_circuit(m, "neel", 0.1, 2)
    # 2 steps, merged: L1 three times (3 bonds), L2 twice (2 bonds) → 13 bonds × 3 CZ
    assert logical_cz_count(c) == 3 * (3 * 3 + 2 * 2)
    t = tfim_chain(6)
    assert logical_cz_count(trotter_circuit(t, "zero", 0.1, 3)) == 2 * 15
    assert logical_cz_count(trotter_circuit(t, "zero", 0.1, 3), fractional=True) == 15


def test_dense_state_sampling_and_prob():
    rng = np.random.default_rng(0)
    st = DenseState(np.array([3, 1, 7], dtype=U64), np.array([0.6, 0.0, 0.8]))
    s = st.sample(20000, rng)
    assert set(np.unique(s)) <= {3, 7}
    assert np.mean(s == 7) == pytest.approx(0.64, abs=0.02)
    assert list(st.prob(np.array([7, 2], dtype=U64))) == pytest.approx([0.64, 0.0])


def test_dmrg_and_mps_sampler_match_ed():
    from krylov_qd.exact import dmrg_ground_state
    for m in (xxz_chain(10, 0.5), tfim_chain(10, 1.0)):
        E_ed, st_ed, _ = ed_ground_state(m)
        E, mps, info = dmrg_ground_state(m, chi_max=32)
        assert E == pytest.approx(E_ed, abs=1e-8)
        assert np.allclose(mps.prob(st_ed.configs), st_ed.p, atol=1e-8)          # bit order + weights
        assert mps.prob(st_ed.configs).sum() == pytest.approx(1.0, abs=1e-8)
        x = mps.sample(40000, np.random.default_rng(3))
        u, c = np.unique(x, return_counts=True)
        top = np.argsort(-c)[:5]
        assert np.allclose(c[top] / x.size, st_ed.prob(u[top]), atol=0.01)


def test_mps_trotter_matches_statevector():
    be = get_backend("numpy")
    for fk in ("xxz_d1", "tfim_h1_z", "tfim_h0.5_x"):
        fam = FAMILIES[fk]
        m = fam.model(8)
        states, info = trotter_states_mps(m, fam.psi0, 0.3, 3, chi=64)
        for j in (0, 3):
            psi = be.statevector(trotter_circuit(m, fam.psi0, 0.3, j))
            assert abs(np.vdot(states[j].to_dense(), psi)) ** 2 == pytest.approx(1.0, abs=1e-9)


def test_configuration_recovery_and_uniform_sector():
    m = xxz_chain(8)
    rng = np.random.default_rng(0)
    raw = m.from_strings(["01010101", "11010101", "00000101", "11111111"])
    rec = recover_configurations(m, raw, np.full(8, 0.5), rng)
    assert m.sector_ok(rec).all() and rec[0] == raw[0]
    u = uniform_sector(m, 2000, rng)
    assert m.sector_ok(u).all() and np.unique(u).size > 60


def test_classical_orders_reach_exact():
    m = xxz_chain(8, 1.0)
    E, _, _ = ed_ground_state(m)
    for order in (cipsi_order(m, 70), bfs_order(m, 70, np.random.default_rng(0))):
        assert order.size == 70 and np.unique(order).size == 70
        assert subspace_energy(m, order, prepared=True) == pytest.approx(E, abs=1e-9)   # C(8,4) = 70
    c = curve(m, [np.repeat(cipsi_order(m, 70), 3)], [10, 70], E)
    assert c["median"][1] == pytest.approx(0, abs=1e-9) and c["median"][0] > 0


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)


def test_to_device_bit_order():
    from qiskit_aer import AerSimulator
    from qcore.backend import counts_reverse_keys
    m = xxz_chain(4)
    c = prepare(m, "neel")                               # |0101⟩: logical qubits 1 and 3 flipped
    qc = to_device(c, [5, 2, 0, 3], 7)
    counts = counts_reverse_keys(AerSimulator().run(qc, shots=10).result().get_counts())
    assert counts == {"0101": 10}


def test_find_path_on_fake_fez():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from krylov_qd.layout import find_patch, find_path
    be = FakeFez()
    edges = {tuple(sorted(e)) for e in be.coupling_map.get_edges()}
    p, info = find_path(be, 30)
    assert len(set(p)) == 30 and all(tuple(sorted(e)) in edges for e in zip(p, p[1:]))
    phys, ledges, inf = find_patch(be, 20)
    assert len(set(phys)) == 20 and all(tuple(sorted((phys[i], phys[j]))) in edges for i, j in ledges)


def test_dmrg_graph_mpo_and_unbalanced_sector():
    from krylov_qd.exact import dmrg_ground_state, graph_mpo
    R = tuple((i, (i + 1) % 8) for i in range(8)) + ((0, 3),)          # 8-ring + chord (bipartite)
    for m in (SpinModel("xxz", 8, R, delta=0.7, graph="g", n_up=4), SpinModel("tfim", 8, R, h=0.8, graph="g")):
        E, _, _ = ed_ground_state(m)
        assert np.linalg.eigvalsh(graph_mpo(m).to_dense())[0] == pytest.approx(E, abs=1e-9)
    # star-like tree: colour classes 1 / 4 → Lieb ground multiplet S = 3/2; DMRG must land in the Néel sector
    T = ((0, 1), (0, 2), (0, 3), (0, 4))
    m = FAMILIES["xxz_d1"].model(5, edges=T, graph="tree")
    E_ed, _, _ = ed_ground_state(m)
    E, st, info = dmrg_ground_state(m, chi_max=16)
    assert E == pytest.approx(E_ed, abs=1e-8) and info["in_sector_fraction_of_samples"] == 1.0
