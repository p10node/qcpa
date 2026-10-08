"""Unit tests: observable conventions, light-cone extraction, arm -> harness flags, SPD (noiseless, noisy, > 64 qubits)
vs exact references, Clifford stabilizers, extrapolators, readout inversion, lattices."""
from __future__ import annotations

import importlib.util
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from qcore import Circuit, get_backend
from qcore.ir import Gate

from mitigation_showdown import referees as R
from mitigation_showdown.analysis import fold_point, mitigated_estimates, readout_rates
from mitigation_showdown.arms import ARMS
from mitigation_showdown.circuits import (device_circuit, ki_circuit, kicked_ising_step, observable_set,
                                          to_device_string, z_string)
from mitigation_showdown.lattices import Lattice, edge_colouring, heavy_hex, is_proper_colouring
from mitigation_showdown.predict import extrapolate, extrapolation_weights, predict_arm
from mitigation_showdown.spd import GateNoise, PauliSum, evolve_steps

ROOT = Path(__file__).resolve().parents[1]
warnings.simplefilter("ignore", DeprecationWarning)


def _hw_module():
    spec = importlib.util.spec_from_file_location("hw48", ROOT / "scripts" / "hardware_run_ibm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _line(n: int, phys=None) -> Lattice:
    edges = [(i, i + 1) for i in range(n - 1)]
    return Lattice(f"line{n}", n, edges, edge_colouring(edges), n // 2, list(range(n)), phys, "patch")


# --------------------------------------------------------------------------------------------- conventions
def test_observable_strings_vs_statevector_3q():
    """qcore order s[q] = Pauli on qubit q: statevector (big-endian), the harness's SparsePauliOp(s[::-1]) on qiskit's
    little-endian state, SPD and the device-width embedding must agree on 3 qubits."""
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qcore.hwjob import Item, observables_to_qiskit
    lat = _line(3, phys=[5, 1, 3])
    c = Circuit(3)
    c.gates += [Gate("rx", (0,), (0.7,)), Gate("rx", (2,), (1.9,)), Gate("rzz", (0, 1), (-math.pi / 2,)),
                Gate("rx", (1,), (0.4,)), Gate("rzz", (1, 2), (-math.pi / 2,)), Gate("rx", (0,), (0.3,))]
    strings = ["ZII", "IIZ", "ZIZ", "ZZZ"]
    p = R.statevector_probs(c)
    ref = [R.z_from_probs(p, 3, [q for q, ch in enumerate(s) if ch == "Z"]) for s in strings]
    from qcore.providers.aer import to_qiskit
    qc = to_qiskit(c, with_measure=False)
    sv = Statevector(qc)
    it = Item("t", qc, observables=strings)
    it._qc, it.isa = qc, qc
    ops = observables_to_qiskit(it)
    est = [float(np.real(sv.expectation_value(o))) for o in ops]
    np.testing.assert_allclose(est, ref, atol=1e-12)
    spd = [evolve_steps(3, [(1.0, s)], c, 1, 0.0)["values"][0] for s in strings]
    np.testing.assert_allclose(spd, ref, atol=1e-12)
    assert abs(ref[0] - ref[1]) > 1e-3                        # the test can tell qubit 0 from qubit 2
    # device-width embedding of a kicked-Ising circuit: logical i on physical phys[i]
    qd = device_circuit(lat, 0.8, 2, 7)
    svd = Statevector(qd)
    lc = ki_circuit(lat, 0.8, 2)
    pl = R.statevector_probs(lc)
    for s in strings:
        want = R.z_from_probs(pl, 3, [q for q, ch in enumerate(s) if ch == "Z"])
        got = float(np.real(svd.expectation_value(SparsePauliOp(to_device_string(lat, s, 7)[::-1]))))
        assert abs(got - want) < 1e-12


# --------------------------------------------------------------------------------------------- light cone
def test_lightcone_matches_full_statevector():
    lat = heavy_hex(1, 2)
    obs = observable_set(lat)
    strings = [obs["strings"][lat.bulk], obs["strings"][0], obs["strings"][-1], obs["strings"][12]]
    for k in (2, 3):
        ex = R.exact_values(lat, 0.8, k, strings)
        lc = R.lightcone_values(lat, 0.8, k, strings, max_qubits=17)
        assert lc["values"], "no cone fitted"
        for i, (v, size) in lc["values"].items():
            assert size < lat.n
            assert abs(v - ex[i]) < 1e-10
        assert R.cone(lat, [lat.bulk], 1) == [lat.bulk]    # one step: RX after the first RZZ layer, which is a phase


def test_lightcone_mps_on_cone():
    lat = heavy_hex(1, 2)
    s = observable_set(lat)["strings"][-1]
    r = R.lightcone_mps_value(lat, 0.8, 3, s, 64)
    assert abs(r["value"] - R.exact_values(lat, 0.8, 3, [s])[0]) < 1e-8


# --------------------------------------------------------------------------------------------- arms -> flags
def test_arm_flags_and_estimator_options():
    assert ARMS["raw"].harness_flags() == ["--resilience", "0"]
    assert ARMS["trex"].harness_flags() == ["--resilience", "1"]
    assert ARMS["zne"].harness_flags() == ["--resilience", "2", "--zne-factors", "1", "3", "5"]
    assert ARMS["pea"].harness_flags() == ["--resilience", "2", "--zne-factors", "1", "1.5", "2", "--pea"]
    assert ARMS["fold"].harness_flags() == [] and ARMS["fold"].mode == "sampler"
    hw = _hw_module()
    argv = hw.apply_arm(["--backend", "fake:fez", "--arm", "zne"])
    assert argv[-2:] == ["--out", str(ROOT / "results" / "hardware" / "zne")]
    assert argv[4:-2] == ARMS["zne"].harness_flags()
    assert hw.apply_arm(["--arm", "pea", "--out", "x"])[-1] == "--pea"
    for bad in (["--arm", "raw", "--resilience", "2"], ["--arm", "zne", "--zne-factors", "1", "2"], ["--pea"],
                ["--resil", "1"]):
        with pytest.raises(SystemExit):
            hw.apply_arm(bad)
    from qcore.hwjob import get_backend as hwb, make_estimator
    be = hwb("fake:fez")
    for name in ("raw", "trex", "zne", "pea"):
        a = ARMS[name]
        zf = list(a.factors) if a.amplifier else None
        est = make_estimator(be, 1000, a.resilience, zf, a.amplifier == "pea", False, 1)
        o = est.options
        assert o.resilience_level == a.resilience
        if zf:
            assert list(o.resilience.zne.noise_factors) == zf
            assert (o.resilience.zne.amplifier == "pea") == (name == "pea")
    # the PEA patch lifts max_layers_to_learn on the estimator the harness builds
    import qcore.hwjob as H
    orig = H.make_estimator
    try:
        hw._patch_pea_learning(None)
        est = H.make_estimator(be, 1000, 2, [1, 1.5, 2], True, False, 1)
        assert est.options.resilience.layer_noise_learning.max_layers_to_learn is None
    finally:
        H.make_estimator = orig


def test_local_mode_ignores_mitigation_options():
    """Documents a harness limitation: qiskit-ibm-runtime's local mode (fake backends) runs BackendEstimatorV2 and
    ignores resilience / ZNE / PEA, so every Estimator arm rehearses as the raw estimate (same seed -> same numbers)."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    from qcore.hwjob import make_estimator
    be = FakeManilaV2()            # same local-mode code path as fake:fez, 5-qubit noise model (fast)
    qc = QuantumCircuit(2)
    qc.rx(0.9, 0)
    qc.rzz(-math.pi / 2, 0, 1)
    qc.rx(0.9, 1)
    isa = generate_preset_pass_manager(optimization_level=1, backend=be, initial_layout=[0, 1], seed_transpiler=0).run(qc)
    obs = [SparsePauliOp("IZ").apply_layout(isa.layout), SparsePauliOp("ZZ").apply_layout(isa.layout)]
    vals = []
    for res, zf, pea in ((0, None, False), (2, [1, 3, 5], False), (2, [1, 1.5, 2], True)):
        est = make_estimator(be, 400, res, zf, pea, False, 7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vals.append(np.asarray(est.run([(isa, obs)]).result()[0].data.evs, float))
    np.testing.assert_array_equal(vals[0], vals[1])
    np.testing.assert_array_equal(vals[0], vals[2])


# --------------------------------------------------------------------------------------------- SPD
def test_spd_vs_exact_12q():
    lat = heavy_hex(1, 1)
    obs = observable_set(lat)
    step = kicked_ising_step(lat, 0.8)
    groups = {"zb": [(1.0, obs["strings"][lat.bulk])], "sum": [(1.0, s) for s in obs["strings"][:lat.n]],
              "w10": [(1.0, obs["strings"][-1])]}
    res = {g: evolve_steps(lat.n, t, step, 4, 0.0)["values"] for g, t in groups.items()}
    for k in range(1, 5):
        ex = R.exact_values(lat, 0.8, k, obs["strings"])
        assert abs(res["zb"][k - 1] - ex[lat.bulk]) < 1e-10
        assert abs(res["sum"][k - 1] - sum(ex[:lat.n])) < 1e-9
        assert abs(res["w10"][k - 1] - ex[-1]) < 1e-10
    trunc = evolve_steps(lat.n, groups["zb"], step, 4, 1e-3)["values"]
    assert max(abs(a - b) for a, b in zip(trunc, res["zb"])) < 0.02


def test_spd_beyond_64_qubits_clifford():
    """Multi-word masks: a 90-qubit chain at θ = π/2 (Clifford), strings touching qubits on both sides of bit 64,
    SPD vs Stim."""
    lat = _line(90)
    strings = [z_string(90, [70]), z_string(90, [63, 64]), z_string(90, [10, 65, 80]), z_string(90, [0, 89])]
    st = R.clifford_values(lat, math.pi / 2, 7, strings)
    step = kicked_ising_step(lat, math.pi / 2)
    for s, v in zip(strings, st):
        assert abs(evolve_steps(90, [(1.0, s)], step, 7, 0.0)["values"][-1] - v) < 1e-12
    ps = PauliSum.from_strings(90, [(1.0, strings[2]), (0.5, strings[2]), (1.0, strings[0])])
    assert len(ps) == 2 and np.isclose(sorted(np.abs(ps.c))[-1], 1.5)


def test_noisy_spd_vs_density_matrix():
    """Heisenberg damping of the depolarising channels == density-matrix evolution (qcore density backend)."""
    from qcore import Hamiltonian, NoiseModel
    lat = _line(4)
    p1, p2 = 0.02, 0.05
    be = get_backend("density", noise=NoiseModel.depolarizing_model(p1, p2))
    step = kicked_ising_step(lat, 0.7)
    gn = GateNoise([1 - p1] * 4, {e: 1 - p2 for e in lat.edges})
    for s in ("IZII", "ZIIZ", "IZZI"):
        v = evolve_steps(4, [(1.0, s)], step, 3, 0.0, noise=gn)["values"][-1]
        ref = be.expval(ki_circuit(lat, 0.7, 3), Hamiltonian([(1.0, s)]))
        assert abs(v - ref) < 1e-10
    # amplification λ: f -> f^λ equals the channel applied λ times (integer λ)
    v3 = evolve_steps(4, [(1.0, "IZII")], step, 2, 0.0, noise=gn.scaled(3.0, 3.0))["values"][-1]
    p1_3, p2_3 = 1 - (1 - p1) ** 3, 1 - (1 - p2) ** 3
    be3 = get_backend("density", noise=NoiseModel.depolarizing_model(p1_3, p2_3))
    assert abs(v3 - be3.expval(ki_circuit(lat, 0.7, 2), Hamiltonian([(1.0, "IZII")]))) < 1e-10


# --------------------------------------------------------------------------------------------- Clifford
def test_stim_and_stabilizer_vs_exact():
    lat = heavy_hex(1, 2)
    obs = observable_set(lat)
    for k in (3, 5):
        st = R.z_stabilizer(lat, k)
        strings = obs["strings"][:5] + [obs["strings"][-1]] + ([st["string"]] if st else [])
        ex = R.exact_values(lat, math.pi / 2, k, strings)
        cl = R.clifford_values(lat, math.pi / 2, k, strings)
        np.testing.assert_allclose(cl, ex, atol=1e-10)
        if st:
            assert set(st["string"]) <= {"I", "Z"} and abs(abs(st["value"]) - 1) < 1e-12
            assert abs(ex[-1] - st["value"]) < 1e-10


# --------------------------------------------------------------------------------------------- extrapolation, model
def test_extrapolators():
    xs = [1, 3, 5]
    ys = [0.8 * math.exp(-x / 4) for x in xs]
    r = extrapolate(xs, ys)
    assert r["used"] == "exponential" and abs(r["value"] - 0.8) < 1e-12
    assert abs(extrapolate(xs, [0.5, 0.3, 0.1])["all"]["linear"] - 0.6) < 1e-12
    r = extrapolate(xs, [0.1, -0.05, 0.02])                 # sign change: exponential fails, linear is used
    assert r["used"] == "linear" and r["all"]["exponential"] is None
    w = extrapolation_weights(xs, [0.5, 0.3, 0.1], ("linear",))
    assert abs(w.sum() - 1) < 1e-6
    E = {"ideal": 0.6, "l1": 0.5, "l1.5": 0.46, "l2": 0.42, "l3": 0.35, "l5": 0.24, "g3": 0.3}
    raw, trex = predict_arm(ARMS["raw"], E, 0.9), predict_arm(ARMS["trex"], E, 0.9)
    assert abs(raw["bias"] - (0.45 - 0.6)) < 1e-12 and abs(trex["bias"] - (0.5 - 0.6)) < 1e-12
    assert trex["se"] > raw["se"]                            # readout correction costs variance
    assert math.isinf(raw["qpu_s_to_target"])               # bias 0.15 > 0.02: no shot count reaches the target


# --------------------------------------------------------------------------------------------- readout inversion
def test_readout_inversion_unbiased():
    rng = np.random.default_rng(3)
    n, S = 3, 200_000
    true = rng.random((S, n)) < np.array([0.1, 0.5, 0.8])   # true bit = 1 with these probabilities, independent
    e0, e1 = np.array([0.02, 0.05, 0.01]), np.array([0.04, 0.08, 0.03])
    flip = np.where(true, rng.random((S, n)) < e1, rng.random((S, n)) < e0)
    meas = true ^ flip
    counts = {}
    for row in meas.astype(int):
        k = "".join(map(str, row))
        counts[k] = counts.get(k, 0) + 1
    ro = {"alpha": (e1 - e0).tolist(), "beta": (1 - e0 - e1).tolist()}
    strings = ["ZZI", "ZIZ"]
    est = mitigated_estimates(counts, strings + ["ZZZ"], ["w10", "stab", "x"], n, 1, ro)
    z = 1 - 2 * np.array([0.1, 0.5, 0.8])
    assert abs(est["zb"][0] - z[1]) < 4 * est["zb"][1]
    assert abs(est["w10"][0] - z[0] * z[1]) < 4 * est["w10"][1]
    assert abs(est["stab"][0] - z[0] * z[2]) < 4 * est["stab"][1]
    rr = readout_rates({"000": 1960, "100": 40}, {"111": 1900, "011": 100})      # counts > 255 (uint8 trap)
    assert np.allclose(rr["e0"], [0.02, 0, 0]) and np.allclose(rr["e1"], [0.05, 0, 0])


# --------------------------------------------------------------------------------------------- lattices
def test_lattices_on_fake_fez():
    from qcore.hwjob import get_backend as hwb
    from mitigation_showdown.lattices import device_lattices
    p = heavy_hex(1, 2)
    assert p.n == 21 and p.bulk == 7 and len(p.edges) == 22 and is_proper_colouring(p.edges, p.colours)
    be = hwb("fake:fez")
    lats, info = device_lattices(be, (21, 50, 100))
    cmap = {tuple(sorted(e)) for e in be.coupling_map.get_edges()}
    dropped = {tuple(d["edge"]) for d in info["dropped"]["couplers"]}
    for L in lats:
        assert len(set(L.phys)) == L.n and is_proper_colouring(L.edges, L.colours) and len(L.colours) == 3
        for i, j in L.edges:
            e = tuple(sorted((L.phys[i], L.phys[j])))
            assert e in cmap and e not in dropped              # SWAP-free and no broken coupler
        assert len(L.path10) == 10 and all(b in L.graph()[a] for a, b in zip(L.path10, L.path10[1:]))
    assert [L.n for L in lats] == [21, 50, 100]
