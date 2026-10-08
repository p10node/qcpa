"""Conversion of the circuit that runs (ISA on fake:fez, or logical) into Stim, register bookkeeping against
qcore.hwjob and Aer, the noise model against Aer's stabilizer simulator, and fit closure."""
import math

import numpy as np
import pytest

from clifford_mipt.analysis import DemTerms, fit_scales
from clifford_mipt.device import Calibration, calibration_from_backend, choose_chain, sub_chain
from clifford_mipt.model import make_spec, to_qiskit, to_stim
from clifford_mipt.noise import StimModel, _bloch, _rz, pub_from_joint, split_clifford
from clifford_mipt.replay import compile_affine, counts_to_records, evaluate


@pytest.fixture(scope="module")
def fez():
    from qcore.hwjob import get_backend
    be = get_backend("fake:fez")
    cal = calibration_from_backend(be)
    chain = choose_chain(be, cal, 40)["chain"]
    return be, cal, chain


@pytest.fixture(scope="module")
def isa_items(fez):
    from qcore.hwjob import Item, transpile_items
    be, cal, chain = fez
    items = []
    for n, p, T in [(20, 0.3, 8), (40, 0.1, 8), (20, 0.0, 4)]:
        s = make_spec(n, p, T)
        it = Item(label=s.label, circuit=to_qiskit(s, sub_chain(chain, n), be.num_qubits), meta={"final_register": "fin"})
        it._spec = s
        items.append(it)
    transpile_items(items, be, 3, 0)
    return items


def test_chain_is_a_clean_path(fez):
    be, cal, chain = fez
    from clifford_mipt.device import coupling_graph
    G = coupling_graph(be)
    assert len(chain) == 40 and len(set(chain)) == 40
    assert all(G.has_edge(chain[i], chain[i + 1]) for i in range(39))
    assert sub_chain(chain, 20) == chain[10:30]


def test_isa_is_swap_free_and_equivalent(isa_items):
    """opt-level-3 ISA (rz/sx/x/cz, rz moved through CZ by the transpiler) → Stim noiselessly: zero inconsistencies."""
    for it in isa_items:
        s = it._spec
        assert it.swaps == 0 and it.n_2q == s.n_cz
        aff = compile_affine(s)
        J = StimModel(it.isa, None).sample_joint(400, 1)
        assert not evaluate(aff, J)["wrong"].any()


def test_split_clifford():
    rng = np.random.default_rng(0)
    from clifford_mipt.noise import _M1
    for _ in range(50):
        U = np.eye(2, dtype=complex)
        for g in rng.choice(["h", "s", "sx", "x"], size=5):
            U = _M1[g] @ U
        phi = rng.uniform(-3, 3)
        C, ph = split_clifford(_rz(phi) @ U)
        R = _bloch(C)
        assert np.allclose(np.abs(R).sum(0), 1) and np.allclose(np.abs(R).sum(1), 1)   # signed permutation
        assert np.allclose(_bloch(_rz(ph) @ C), _bloch(_rz(phi) @ U))


def test_register_bookkeeping_vs_pub_joint_counts_on_aer():
    """A 4-qubit dynamic circuit on Aer's SamplerV2: qcore.hwjob.pub_joint_counts gives joint strings that the replay
    finds perfectly consistent (so register order and bit order are right), with the same support as the joint
    strings our own Stim PUB produces through the same function."""
    from qiskit_aer.primitives import SamplerV2
    from qcore.hwjob import pub_joint_counts, pub_registers
    def ok(sp):
        a = compile_affine(sp)
        return len(a.mid_det_idx) >= 2 and a.det_final.sum() >= 1 and a.random.sum() <= 6 and sp.n_meas_layers >= 2
    s = next(sp for k in range(200) for sp in [make_spec(4, 0.5, 4, seed=k)] if ok(sp))
    aff = compile_affine(s)
    qc = to_qiskit(s)
    pub = SamplerV2(default_shots=2000, seed=11).run([qc]).result()[0]
    joint = pub_joint_counts(pub)
    B, w = counts_to_records(joint)
    assert B.shape[1] == s.M and w.sum() == 2000
    ev = evaluate(aff, B)
    assert not ev["wrong"].any()
    regs = pub_registers(pub)
    assert list(regs) == [n for n, _ in s.registers()]
    for name, qs in s.registers():
        assert all(len(k) == len(qs) for k in regs[name])
    J = StimModel(qc, None).sample_joint(2000, 3)
    ours = pub_joint_counts(pub_from_joint(J, qc))
    assert set(ours) == set(joint) and len(joint) == 2 ** int(aff.random.sum())      # same full support
    assert not evaluate(aff, counts_to_records(ours)[0])["wrong"].any()


def test_noise_model_matches_aer_stabilizer():
    """Same Pauli noise (2q depolarising on CZ + symmetric readout) in Aer's stabilizer method and in our Stim
    conversion: pooled detector flip rates agree within 4 standard errors."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    from qiskit_aer.primitives import SamplerV2
    s = make_spec(8, 0.3, 6, seed=2)
    aff = compile_affine(s)
    qc = to_qiskit(s)
    e_cz, e_ro, shots = 0.03, 0.02, 3000
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(16 / 15 * 1.25 * e_cz, 2), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - e_ro, e_ro], [e_ro, 1 - e_ro]]))
    sam = SamplerV2(default_shots=shots, seed=7, options={"backend_options": {"method": "stabilizer", "noise_model": nm}})
    from qcore.hwjob import pub_joint_counts
    B, w = counts_to_records(pub_joint_counts(sam.run([qc]).result()[0]))
    rate_aer = float(w @ evaluate(aff, B)["wrong"][:, ~aff.random].mean(1)) / shots
    cal = Calibration(readout={q: e_ro for q in range(8)}, ro10=None, ro01=None, sx={q: 0.0 for q in range(8)},
                      t1={q: 1.0 for q in range(8)}, t2={q: 1.0 for q in range(8)}, t_meas={q: 1e-6 for q in range(8)},
                      cz={(a, b): e_cz for a in range(8) for b in range(8) if a != b})
    J = StimModel(qc, cal, classes=("gate", "readout")).sample_joint(20000, 9)
    rate_stim = float(evaluate(aff, J)["wrong"][:, ~aff.random].mean())
    se = math.sqrt(rate_aer * (1 - rate_aer) / shots / max(1, (~aff.random).sum() / 4))
    assert abs(rate_aer - rate_stim) < 4 * se + 2e-3, (rate_aer, rate_stim)


def test_dem_prediction_and_fit_closure(fez, isa_items):
    """Detector flip probabilities from the per-class DEM match Stim sampling of the full model, and the 3-scale fit
    recovers λ ≈ 1 on model samples."""
    be, cal, chain = fez
    terms, ks, Ss = [], [], []
    for it in isa_items[:2]:
        s = it._spec
        aff = compile_affine(s)
        t = DemTerms(it.isa, cal, aff, 1.5e-6)
        J = StimModel(it.isa, cal).sample_joint(6000, 4)
        wrong = evaluate(aff, J)["wrong"][:, [j for j, _ in t.supports]]
        P = t.flip_prob(np.ones(3))
        assert abs(wrong.mean() - P.mean()) < 4 * math.sqrt(P.mean() / wrong.size) + 2e-3
        terms.append(t)
        ks.append(wrong.sum(0).astype(float))
        Ss.append(6000.0)
    fit = fit_scales(terms, ks, Ss)
    lam = fit["lambda"]
    assert 0.75 < lam["idle"] < 1.3 and 0.6 < lam["readout"] < 1.5 and 0.3 < lam["gate"] < 2.0
