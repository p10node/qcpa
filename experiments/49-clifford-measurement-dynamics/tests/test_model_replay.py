import numpy as np
import pytest
import stim

from brute import replay_statevector
from clifford_mipt.model import CLIFFORD_WORDS, make_spec, to_qiskit, to_stim
from clifford_mipt.replay import compile_affine, evaluate, replay_tableau


def test_24_distinct_cliffords():
    tabs = {str(stim.Tableau.from_circuit(stim.Circuit("\n".join(f"{g} 0" for g in w)) if w else stim.Circuit("I 0")))
            for w in CLIFFORD_WORDS}
    assert len(CLIFFORD_WORDS) == 24 and len(tabs) == 24


def test_common_random_numbers_nested():
    a, b = make_spec(20, 0.1, 8), make_spec(20, 0.3, 16)
    assert (a.cliff == b.cliff[:8]).all()
    assert (a.meas <= b.meas[:8]).all()                         # measured set nested in p
    assert not make_spec(20, 0.0, 8).meas.any()
    assert make_spec(20, 1.0, 4).meas.all()


def test_joint_layout_matches_stim_record_order():
    s = make_spec(10, 0.3, 6)
    lay = s.joint_layout()
    assert len(lay) == s.M == to_stim(s).num_measurements
    mids = [(t, q) for t in range(1, s.T + 1) for q in s.measured(t)]
    assert lay == mids + [(0, q) for q in range(s.n)]
    qc = to_qiskit(s)
    assert [r.name for r in qc.cregs] == [n for n, _ in s.registers()]
    assert sum(r.size for r in qc.cregs) == s.M


@pytest.mark.parametrize("n,p,T", [(12, 0.3, 8), (20, 0.1, 16), (16, 0.5, 6), (10, 0.0, 4)])
def test_forced_replay_reproduces_stim_records(n, p, T):
    """Replaying Stim's own noiseless samples: every determined outcome matches, every deterministic final bit is
    right — the compiled form and the tableau replay agree shot by shot."""
    s = make_spec(n, p, T, seed=3)
    aff = compile_affine(s)
    rec = to_stim(s).compile_sampler(seed=5).sample(300).astype(np.uint8)
    ev = evaluate(aff, rec)
    assert not ev["wrong"].any()
    for r in rec[:25]:
        out = replay_tableau(s, r)
        assert not out["inconsistent"].any() and out["final_correct"].all()
        assert (out["random"] == aff.random).all()


@pytest.mark.parametrize("seed", range(4))
def test_affine_equals_tableau_on_corrupted_records(seed):
    s = make_spec(14, 0.3, 8, seed=seed)
    aff = compile_affine(s)
    rng = np.random.default_rng(seed)
    clean = to_stim(s).compile_sampler(seed=seed).sample(40).astype(np.uint8)
    flips = (rng.random(clean.shape) < 0.05).astype(np.uint8)
    rec = np.concatenate([clean ^ flips, rng.integers(0, 2, (20, s.M)).astype(np.uint8)])
    ev = evaluate(aff, rec)
    for i, r in enumerate(rec):
        out = replay_tableau(s, r)
        assert (out["inconsistent"] == ev["wrong"][i]).all()
        assert ((~out["final_correct"][aff.det_final]) == ev["final_det_wrong"][i]).all()


@pytest.mark.parametrize("n,p,T,seed", [(4, 0.5, 4, 0), (5, 0.3, 6, 1), (6, 0.4, 5, 2), (6, 0.2, 8, 3), (6, 0.0, 3, 4)])
def test_deterministic_bits_vs_brute_force_statevector(n, p, T, seed):
    """At n ≤ 6 a numpy statevector replay (projectors, no Stim) gives the same random/determined classification,
    inconsistencies, deterministic final bits and values, for clean and corrupted records."""
    s = make_spec(n, p, T, seed=seed)
    aff = compile_affine(s)
    rng = np.random.default_rng(seed)
    clean = to_stim(s).compile_sampler(seed=seed).sample(10).astype(np.uint8)
    recs = np.concatenate([clean, rng.integers(0, 2, (10, s.M)).astype(np.uint8)])
    ev = evaluate(aff, recs)
    for i, r in enumerate(recs):
        bf = replay_statevector(s, r)
        assert (bf["random_mid"] == aff.random[: s.n_mid]).all()
        assert (bf["inconsistent_mid"] == ev["wrong"][i, : s.n_mid]).all()
        assert (bf["det_final"] == aff.det_final).all()
        fin = r[s.n_mid:]
        assert ((bf["det_value"] != fin)[bf["det_final"]] == ev["final_det_wrong"][i]).all()
