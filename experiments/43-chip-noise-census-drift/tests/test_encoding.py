"""Unit tests of the circuit encoding: Cliffords and RB inverses, mirror targets (Stim vs statevector), the device
graph colouring and patch, the witness decomposition, and the twin's channels."""
import math

import numpy as np
import pytest
import stim
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Operator

from noise_census import clifford1q as C1
from noise_census.circuits import CensusConfig, build_census, make_plan, mirror_circuit, rb_circuit
from noise_census.device import device_graph, edge_colouring, find_patch, is_matching
from noise_census.stimtools import exact_outcome, to_stim
from noise_census.witness import exp38_exact, heavy_hex, patch_lattice


@pytest.fixture(scope="module")
def fez():
    from qiskit_ibm_runtime import fake_provider
    return fake_provider.FakeFez()


@pytest.fixture(scope="module")
def fez_plan(fez):
    return make_plan(fez, CensusConfig())


def test_clifford_group_tables():
    assert C1.N_CLIFFORD == 24
    for a in range(24):
        assert C1.MUL[a, C1.INV[a]] == 0 and C1.MUL[C1.INV[a], a] == 0
        u = C1.MATS[a]
        assert np.allclose(u @ u.conj().T, np.eye(2))
        tab = stim.Circuit("\n".join(f"{g} 0" for g in C1.stim_ops(a))).to_tableau() if C1.WORDS[a] else stim.Tableau(1)
        assert tab == stim.Tableau.from_unitary_matrix(u, endian="little")


def test_rb_sequences_invert_exactly_in_stim():
    rng = np.random.default_rng(1)
    for _ in range(300):
        m = int(rng.integers(1, 80))
        seq = C1.rb_sequence(rng, m)
        assert len(seq) == m + 1 and C1.compose(seq) == 0
        c = stim.Circuit("\n".join(f"{g} 0" for s in seq for g in C1.stim_ops(s)))
        assert c.to_tableau() == stim.Tableau(1)


def test_simultaneous_rb_circuit_is_identity(fez_plan):
    qc = rb_circuit(fez_plan, 16, 0, seed=7)
    assert exact_outcome(qc) == "0" * len(fez_plan["qubits"])
    body = qc.remove_final_measurements(inplace=False)
    body.data = [i for i in body.data if i.operation.name != "barrier"]
    assert Clifford(body) == Clifford(QuantumCircuit(body.num_qubits))


def _small_plan(m=1, k=2):
    lat = heavy_hex(m, k)                                    # 21-qubit two-hexagon patch: degree 3, three colours
    edges = [tuple(e) for e in lat.edges]
    return {"num_qubits": lat.n, "qubits": list(range(lat.n)), "edges": [list(e) for e in edges],
            "colours": [[list(e) for e in c] for c in edge_colouring(edges, n_colours=3)], "dt": None}


@pytest.mark.parametrize("colours,depth", [([0], 3), ([1], 2), ([2], 4), ([0, 1, 2], 2)])
def test_mirror_target_matches_statevector(colours, depth):
    plan = _small_plan()
    from qiskit_aer import AerSimulator
    qc = mirror_circuit(plan, colours, depth, seed=3, name="t")
    target = exact_outcome(qc)                                 # Stim
    body = qc.remove_final_measurements(inplace=False)
    body.save_statevector()
    sv = np.asarray(AerSimulator(method="statevector").run(body).result().get_statevector())   # independent referee
    p = np.abs(sv) ** 2
    k = int(np.argmax(p))
    assert p[k] == pytest.approx(1.0, abs=1e-9)
    bits = format(k, f"0{qc.num_qubits}b")[::-1]               # qiskit index is little-endian → qubit-ordered
    assert "".join(bits[q] for q in plan["qubits"]) == target
    assert 0 < target.count("1") < len(target)


def test_mirror_targets_are_random_and_survive_transpilation(fez, fez_plan):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    qc = mirror_circuit(fez_plan, [0], 2, seed=5, name="mir")
    t = exact_outcome(qc)
    assert 0.2 < t.count("1") / len(t) < 0.8
    isa = generate_preset_pass_manager(optimization_level=1, backend=fez, seed_transpiler=0, routing_method="none").run(qc)
    assert list(isa.layout.final_index_layout()) == list(range(fez.num_qubits))
    assert exact_outcome(isa) == t
    assert isa.count_ops()["cz"] == 2 * 2 * len(fez_plan["colours"][0])


def test_census_default_set(fez_plan):
    rows = build_census(fez_plan, CensusConfig())
    labels = [r["label"] for r in rows]
    assert len(rows) == 32 == CensusConfig().n_circuits()
    assert len(set(labels)) == 32
    assert CensusConfig.full().n_circuits() == 59
    ro = [r for r in rows if r["meta"]["family"] == "readout"]
    assert ro[0]["exact"]["target"] == "0" * 156 and ro[1]["exact"]["target"] == "1" * 156


@pytest.mark.parametrize("name", ["FakeFez", "FakeTorino"])
def test_edge_colouring_three_matchings(name):
    from qiskit_ibm_runtime import fake_provider
    be = getattr(fake_provider, name)()
    dg = device_graph(be)
    assert len(dg.colours) == 3
    assert all(is_matching(c) for c in dg.colours)
    assert sorted(e for c in dg.colours for e in c) == sorted(dg.edges)
    rng = np.random.default_rng(0)                            # random bipartite graphs of max degree ≤ 3
    for _ in range(20):
        E = set()
        deg = {}
        for _ in range(60):
            u, v = int(rng.integers(20)), 20 + int(rng.integers(20))
            if deg.get(u, 0) < 3 and deg.get(v, 0) < 3 and (u, v) not in E:
                E.add((u, v)); deg[u] = deg.get(u, 0) + 1; deg[v] = deg.get(v, 0) + 1
        cols = edge_colouring(sorted(E))
        assert len(cols) <= 3 and all(is_matching(c) for c in cols) and sum(map(len, cols)) == len(E)


def test_patch_embedding(fez, fez_plan):
    lat = patch_lattice()
    w = fez_plan["witness"]
    phys = w["phys"]
    E = {tuple(e) for e in fez_plan["edges"]}
    assert len(set(phys)) == lat.n == 21
    assert all(tuple(sorted((phys[i], phys[j]))) in E for i, j in lat.edges)
    assert w["exact"]["z_bulk"] == pytest.approx(0.2480740913, abs=1e-9)


def test_witness_decomposition_equals_rzz():
    a = QuantumCircuit(2); a.rzz(-math.pi / 2, 0, 1)
    b = QuantumCircuit(2); b.cz(0, 1); b.rz(-math.pi / 2, 0); b.rz(-math.pi / 2, 1)
    assert Operator(a).equiv(Operator(b))
    assert exp38_exact(0.8, 20) is not None


def test_pta_ordering_and_depolarising():
    from qiskit_aer.noise import depolarizing_error, pauli_error
    from noise_census.twin import kraus_of, pta_1q, pta_2q
    p = pta_1q(kraus_of(depolarizing_error(0.04, 1)))
    assert np.allclose(p, [0.97, 0.01, 0.01, 0.01])
    q = pta_2q(kraus_of(pauli_error([("IX", 1.0)])))      # qiskit label: X on qubit 0 (= first qarg)
    assert q[4 * 1 + 0] == pytest.approx(1.0)              # (a = X on the first qarg, b = I)
    q = pta_2q(kraus_of(pauli_error([("ZI", 0.3), ("II", 0.7)])))
    assert q[0 * 4 + 3] == pytest.approx(0.3)              # Z on the second qarg


def test_twin_product_path_matches_aer_density_matrix(fez):
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from noise_census.twin import TwinSampler
    qs = [3, 40, 101]
    qc = QuantumCircuit(QuantumRegister(fez.num_qubits, "q"), ClassicalRegister(3, "c"), name="prod")
    qc.x(qs[0]); qc.sx(qs[1]); qc.h(qs[2]); qc.s(qs[2]); qc.sx(qs[2])
    for q in qs:
        qc.delay(5000, q, unit="dt")
    qc.sx(qs[1])
    for k, q in enumerate(qs):
        qc.measure(q, k)
    isa = generate_preset_pass_manager(optimization_level=0, backend=fez, routing_method="none").run(qc)
    ts = TwinSampler(fez, 4000, seed=1)
    rng = np.random.default_rng(0)
    # exact twin P(1) per clbit: run the product propagation with 'infinite' shots via its probabilities
    bits = ts.run_product(isa, 100_000, rng)
    exact = bits.mean(0)
    sim = AerSimulator(noise_model=ts.nm, method="density_matrix", seed_simulator=3)
    counts = sim.run(isa, shots=20_000).result().get_counts()
    p_aer = np.zeros(3)
    for k, c in counts.items():
        b = k.replace(" ", "")[::-1]
        p_aer += c * np.array([int(x) for x in b])
    p_aer /= 20_000
    se = np.sqrt(p_aer * (1 - p_aer) / 20_000 + exact * (1 - exact) / 100_000)
    assert np.all(np.abs(p_aer - exact) < 5 * se + 1e-4), (p_aer, exact)


def test_job_rebuild_uses_the_pending_plan(fez, tmp_path):
    """--job ID rebuilds the submitted circuits from the pending record's plan (not from today's calibration) and
    takes its tag, so the harness's label check passes and the analysis uses the submission-day calibration."""
    import argparse
    import json
    from noise_census import hw
    args = argparse.Namespace(job=None, out=str(tmp_path), hw_backend=fez, hw_fake=True, submit=False, dd=False,
                              twirl=False, opt_level=1, shots=1000, tag="2026-10-09", full=False, rb_lengths=[1, 4],
                              rb_seqs=1, mirror_depths=[1], mirror_all_depths=[], readout_random=1, taus_us=[5.0],
                              ramsey_quad=False, no_witness=True, circuit_seed=11, max_cz_error=0.5, twin_traj=2,
                              n_boot=20, seed=0)
    items = hw.build(args)
    plan = items[0].meta["plan"]
    plan["calibration"]["last_update"] = "submission day"
    pend = {"backend": fez.name, "job_id": "JOB1", "args": {"tag": "2026-10-09"},
            "items": [{"label": it.label, "meta": it.meta} for it in items]}
    (tmp_path / "exp43-noise-census_pending_JOB1.json").write_text(json.dumps(pend, default=str))
    again = argparse.Namespace(**{**vars(args), "job": "JOB1", "tag": "2026-10-12", "rb_lengths": [1, 4, 16]})
    rebuilt = hw.build(again)
    assert [it.label for it in rebuilt] == [it.label for it in items]
    assert again.tag == "2026-10-09"
    assert rebuilt[0].meta["plan"]["calibration"]["last_update"] == "submission day"
    assert [it.exact for it in rebuilt] == [it.exact for it in items]


def test_pauli_trajectory_draws_have_the_channel_rates():
    from noise_census.twin import draw_pauli
    rng = np.random.default_rng(0)
    p = np.array([0.9, 0.05, 0.03, 0.02])
    k = np.array([draw_pauli(p, rng) for _ in range(200_000)])
    freq = np.bincount(k, minlength=4) / len(k)
    assert np.allclose(freq, p, atol=0.003)
    p2 = np.r_[0.99, np.full(15, 0.01 / 15)]
    k2 = np.array([draw_pauli(p2, rng) for _ in range(100_000)])
    assert np.mean(k2 > 0) == pytest.approx(0.01, abs=0.0015)
