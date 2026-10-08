"""Unit tests: path finder, GHZ plans (exact stabilizers), frame propagation vs Stim feedback, qiskit circuits end to
end through the harness's count conversion, estimators and readout mitigation."""
import itertools

import networkx as nx
import numpy as np
import pytest

from dynamic_entanglement.analysis import (ReadoutModel, counts_to_arrays, ff_contrast, fidelity_from_rows,
                                           parity_oscillation, phase_row_stats, split, summarise_circuit_pair,
                                           x_row_stats, z_row_stats)
from dynamic_entanglement.circuits import (PROTOCOLS, frame_bits, ghz_positions, make_plan, stim_check_stabilizers,
                                           stim_records, to_qiskit, to_stim)
from dynamic_entanglement.noise import Calibration, NoiseModel, idle_qubit_time, plan_duration
from dynamic_entanglement.path import (branch_and_bound, brute_force_longest, improve_local, is_path, longest_path,
                                       best_window)


# ----------------------------------------------------------------------------- path finder
def _random_graphs():
    rng = np.random.default_rng(3)
    out = [nx.grid_2d_graph(3, 3), nx.petersen_graph(), nx.path_graph(7), nx.star_graph(5),
           nx.balanced_tree(2, 3), nx.cycle_graph(8)]
    for _ in range(12):
        n = int(rng.integers(5, 10))
        out.append(nx.gnp_random_graph(n, 0.35, seed=int(rng.integers(1 << 30))))
    return [nx.convert_node_labels_to_integers(g) for g in out]


@pytest.mark.parametrize("G", _random_graphs())
def test_branch_and_bound_is_exact_on_small_graphs(G):
    if G.number_of_edges() == 0:
        return
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    res = branch_and_bound(H, budget=10**6)
    assert res.exhausted
    assert is_path(H, res.path)
    assert len(res.path) == brute_force_longest(H)


def test_tree_longest_path_is_diameter_plus_one():
    T = nx.balanced_tree(3, 3)                       # diameter 6 → 7 nodes
    assert len(longest_path(T).path) == 7


def test_local_search_extends_a_short_path_and_stays_simple():
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4))
    p, moves = improve_local(G, [0, 1])               # two corner nodes
    assert is_path(G, p) and len(p) > 2 and moves > 0


def test_heavy_hex_like_graph_budget_cut_still_valid():
    # a ladder of hexagons (heavy-hex-like, degree ≤ 3); a tiny budget forces the local-search branch
    G = nx.convert_node_labels_to_integers(nx.hexagonal_lattice_graph(3, 4))
    res = longest_path(G, budget=50, restarts=2)
    assert is_path(G, res.path)
    assert len(res.path) >= 0.6 * G.number_of_nodes()


def test_best_window_prefers_low_error_segment():
    path = list(range(10))
    ee = {(i, i + 1): 0.01 for i in range(9)}
    ee[(1, 2)] = 0.5                                   # a bad coupler near the start
    ro = np.full(10, 0.01)
    s, w = best_window(path, 4, ee, ro)
    assert not (1 in w and 2 in w)                    # the window avoids the (1, 2) coupler
    assert len(w) == 4 and w == path[s:s + 4]


# ----------------------------------------------------------------------------- plans: exact stabilizers
@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 9, 10, 13, 16])
@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("reuse", ["reset", "frame", "none"])
def test_every_plan_prepares_ghz_exactly(n, protocol, reuse):
    if protocol == "unitary" and reuse != "reset":
        return
    plan = make_plan(n, protocol, reuse=reuse)
    for _ in range(6):                                # random mid-circuit outcomes each time
        r = stim_check_stabilizers(plan)
        assert r["ok"], r


def test_depths_and_counts():
    for n in (8, 16, 100):
        a, b, c = (make_plan(n, p) for p in PROTOCOLS)
        assert a.depth_2q == n // 2 and a.n_cx == n - 1
        assert b.depth_2q == 3 and c.depth_2q == 3 and b.n_cx == c.n_cx
        assert b.n_mid == n // 2 - 1 and b.n_ff == n // 2 - 1 and c.n_ff == 0
    assert make_plan(10, "unitary", ladder="end").depth_2q == 9


def test_frame_bits_matches_stim_feedback():
    """deferred frame (software) ≡ Stim's classically controlled X (dynamic), noiseless, sample by sample."""
    for n in (8, 11, 30):
        for basis in "ZX":
            for proto in ("dynamic", "deferred"):
                plan = make_plan(n, proto)
                mid, fin = stim_records(to_stim(plan, basis), 3000, 5, plan.n_mid)
                f = frame_bits(mid, plan.frame_x)
                if basis == "Z":
                    z = fin ^ f
                    assert np.all(z == z[:, :1])
                    assert 0.4 < z[:, 0].mean() < 0.6
                else:
                    assert np.all(fin.sum(1) % 2 == 0)
            # the conditions the dynamic plan applies are exactly the deferred plan's frame
            dyn, dfr = make_plan(n, "dynamic"), make_plan(n, "deferred")
            conds = [()] * n
            for kind, ops in dyn.layers:
                for o in ops:
                    if o.name == "xif":
                        for q in o.qubits:
                            conds[q] = o.cond
            assert conds == dfr.frame_x


def test_reuse_frame_mode_folds_outcome():
    plan = make_plan(8, "deferred", reuse="frame")
    assert all(k != "reset" for k, _ in plan.layers)
    assert stim_check_stabilizers(plan)["ok"]


def test_noisy_dynamic_equals_deferred_when_feedforward_is_free():
    """With zero feed-forward latency and no conditional-gate error the two are the same channel."""
    n = 12
    cal = Calibration.uniform(n)
    out = {}
    for proto in ("dynamic", "deferred"):
        plan = make_plan(n, proto)
        nm = NoiseModel(cal, t_ff=0.0)
        nm.after_conditional_x = lambda c, qs: None
        z = stim_records(to_stim(plan, "Z", nm), 40_000, 11, plan.n_mid)
        x = stim_records(to_stim(plan, "X", nm), 40_000, 12, plan.n_mid)
        out[proto] = summarise_circuit_pair(plan, z, x, None, n_boot=50, z_is_samples=True)["raw"]
    for k in ("zz_mean", "p_z", "x_all"):
        assert abs(out["dynamic"][k] - out["deferred"][k]) < 0.02, k


def test_noise_model_monotone_and_durations():
    n = 16
    cal = Calibration.uniform(n)
    a, b, c = (make_plan(n, p) for p in PROTOCOLS)
    assert plan_duration(b, cal, 1e-6) == pytest.approx(plan_duration(c, cal, 1e-6) + 1e-6)
    assert idle_qubit_time(b, cal) > idle_qubit_time(c, cal)
    big = make_plan(200, "unitary")
    assert plan_duration(big, Calibration.uniform(200)) > plan_duration(make_plan(200, "dynamic"), Calibration.uniform(200))


# ----------------------------------------------------------------------------- qiskit circuits end to end
def test_qiskit_circuits_noiseless_through_harness_counts():
    """The qiskit circuits (registers mid then fin, physical qubits, if_test on XOR expressions) give a perfect GHZ
    after the same post-processing as the device data — checks bit order end to end."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2
    from qcore.hwjob import Item, item_counts_from_pub
    n, nq = 8, 12
    phys = [11, 3, 7, 0, 5, 9, 2, 10]                   # arbitrary physical labels: only the bit order matters here
    sampler = SamplerV2(options={"backend_options": {"method": "stabilizer", "seed_simulator": 3,
                                                     "max_parallel_threads": 1}})
    for proto in PROTOCOLS:
        plan = make_plan(n, proto)
        data = {}
        for basis in "ZX":
            qc = to_qiskit(plan, phys, nq, basis)
            it = Item("t", qc, meta={"final_register": "fin"})
            pub = sampler.run([qc], shots=400).result()[0]
            item_counts_from_pub(it, pub)
            data[basis] = it.joint if it.joint else it.counts
        f = summarise_circuit_pair(plan, data["Z"], data["X"], None, n_boot=20)["raw"]
        assert f["F_TG"] == pytest.approx(1.0) and f["F_pop"] == pytest.approx(1.0), proto
        if proto != "unitary":
            fc = ff_contrast(data["Z"], make_plan(n, "dynamic"), deferred=proto == "deferred")
            assert fc["contrast"] == pytest.approx(0.0)


def test_parity_oscillation_circuits_noiseless():
    from qiskit_aer.primitives import SamplerV2
    from qcore.hwjob import Item, item_counts_from_pub
    n = 4
    phys = list(range(n))
    sampler = SamplerV2(options={"backend_options": {"method": "statevector", "seed_simulator": 1,
                                                     "max_parallel_threads": 1}})
    for proto in ("unitary", "dynamic"):
        plan = make_plan(n, proto)
        phis = [j * np.pi / (n + 1) for j in range(n + 1)]
        rows = []
        for phi in phis:
            qc = to_qiskit(plan, phys, n, phi)
            it = Item("t", qc, meta={"final_register": "fin"})
            item_counts_from_pub(it, sampler.run([qc], shots=1500).result()[0])
            U, c = counts_to_arrays(it.joint if it.joint else it.counts)
            _, fin = split(U, plan.n_mid)
            rows.append((phase_row_stats(fin, plan), c))
        po = parity_oscillation(rows, phis, n, 1.0, None, n_boot=50)
        assert np.allclose(po["parity"], po["parity_ideal"], atol=0.1)
        assert po["C"] == pytest.approx(1.0, abs=0.06)


# ----------------------------------------------------------------------------- estimators
def test_estimators_on_known_mixture():
    """ρ = p |GHZ⟩⟨GHZ| + (1 − p) 1/2^n: ⟨ZZ⟩ = ⟨X^⊗n⟩ = p, P_Z = p + (1 − p) 2^{1−n}, F = p + (1 − p)/2^n."""
    n, p, S = 6, 0.7, 200_000
    rng = np.random.default_rng(0)
    ghz = rng.random(S) < p
    zbits = np.where(ghz[:, None], np.repeat(rng.integers(0, 2, S)[:, None], n, 1), rng.integers(0, 2, (S, n)))
    ghzx = rng.random(S) < p
    xb = rng.integers(0, 2, (S, n))
    par = xb.sum(1) % 2
    xb[ghzx & (par == 1), 0] ^= 1                       # GHZ+ shots have even X parity
    plan = make_plan(n, "unitary")
    f = summarise_circuit_pair(plan, (np.zeros((S, 0), np.uint8), zbits.astype(np.uint8)),
                               (np.zeros((S, 0), np.uint8), xb.astype(np.uint8)), None, n_boot=50, z_is_samples=True)["raw"]
    assert f["zz_mean"] == pytest.approx(p, abs=0.01)
    assert f["x_all"] == pytest.approx(p, abs=0.01)
    assert f["p_z"] == pytest.approx(p + (1 - p) * 2 ** (1 - n), abs=0.01)
    F = p + (1 - p) / 2 ** n
    assert f["F_pop"] <= F + 0.01 and f["F_TG"] <= f["F_pop"] + 1e-9
    assert f["F_pop"] == pytest.approx(p + (1 - p) * 2 ** (1 - n) - (1 - p) / 2, abs=0.01)


def test_readout_mitigation_is_unbiased():
    n, S = 10, 200_000
    rng = np.random.default_rng(1)
    a = rng.uniform(0.005, 0.04, n)
    b = rng.uniform(0.01, 0.06, n)
    true = np.repeat(rng.integers(0, 2, S)[:, None], n, 1).astype(np.uint8)        # perfect GHZ Z data
    flip = np.where(true == 0, rng.random((S, n)) < a, rng.random((S, n)) < b)
    meas = true ^ flip.astype(np.uint8)
    plan = make_plan(n, "unitary")
    ro = ReadoutModel(a, b, "test")
    R = z_row_stats(meas, np.zeros((S, 0), np.uint8), plan, ro)
    k = n - 1
    raw_zz, mit_zz = R[:, :k].mean(0), R[:, k + 1:2 * k + 1].mean(0)
    assert raw_zz.mean() < 0.95
    assert np.allclose(mit_zz, 1.0, atol=0.02)
    assert R[:, 2 * k + 1].mean() == pytest.approx(1.0, abs=0.02)                  # mitigated P_Z
    xs = np.zeros((S, n), np.uint8)
    xs[:, 0] = rng.integers(0, 2, S)
    xs[:, 1] = xs[:, 0]                                                              # even parity
    flipx = np.where(xs == 0, rng.random((S, n)) < a, rng.random((S, n)) < b)
    Rx = x_row_stats(xs ^ flipx.astype(np.uint8), np.zeros((S, 0), np.uint8), plan, ro)
    assert Rx[:, 1].mean() == pytest.approx(1.0, abs=0.03) and Rx[:, 0].mean() < 0.8


def test_bootstrap_ci_covers_point():
    rng = np.random.default_rng(2)
    Rz = np.concatenate([rng.choice([-1.0, 1.0], (50, 3), p=[0.1, 0.9]), rng.integers(0, 2, (50, 1))], 1)
    Rx = rng.choice([-1.0, 1.0], (40, 1), p=[0.2, 0.8])
    out = fidelity_from_rows(Rz, np.full(50, 20), Rx, np.full(40, 25), 4, False, n_boot=300)["raw"]
    lo, hi = out["F_pop_ci95"]
    assert lo <= out["F_pop"] <= hi and out["F_pop_se"] > 0


def test_orientation_puts_measurements_on_good_readout():
    from dynamic_entanglement.path import orient_for_measurement
    win = list(range(8))
    ro = np.array([0.01, 0.05, 0.01, 0.05, 0.01, 0.05, 0.01, 0.05])     # odd qubits read out badly
    meas = [o.qubits[0] for k, ops in make_plan(8, "dynamic").layers if k == "meas" for o in ops]
    assert meas == [2, 4, 6]
    w, flipped = orient_for_measurement(win, meas, ro)
    assert not flipped and [w[p] for p in meas] == [2, 4, 6]
    w, flipped = orient_for_measurement(win, meas, ro[::-1].copy())
    assert flipped and all(ro[::-1][w[p]] == 0.01 for p in meas)


def test_window_score_penalises_short_t2():
    path = list(range(12))
    ee = {(i, i + 1): 0.004 for i in range(11)}
    ro = np.full(12, 0.01)
    t2 = np.full(12, 100e-6)
    t2[:4] = 10e-6
    s, w = best_window(path, 6, ee, ro, t2)
    assert min(w) >= 4


def test_exact_model_expectations_match_sampling():
    from dynamic_entanglement.predict import model_expectations, stim_predict
    n = 12
    cal = Calibration.uniform(n)
    for proto in PROTOCOLS:
        plan = make_plan(n, proto)
        e = model_expectations(plan, cal)
        s = stim_predict(plan, cal, 30_000, 4, mitigate=False, n_boot=20)["raw"]
        assert abs(e["x_all"] - s["x_all"]) < 4 * s["x_all_se"] + 1e-3, proto
        assert abs(e["zz_mean"] - s["zz_mean"]) < 0.01, proto
        assert abs(e["F_TG"] - s["F_TG"]) < 4 * s["F_TG_se"] + 1e-3, proto


def test_true_state_fidelity_brackets_the_bounds():
    from dynamic_entanglement.predict import true_state_fidelity, stim_predict
    n = 10
    cal = Calibration.uniform(n)
    for proto in PROTOCOLS:
        plan = make_plan(n, proto)
        f = true_state_fidelity(plan, cal, 20_000, 1)["F_state"]
        r = stim_predict(plan, cal, 20_000, 2, mitigate=False, n_boot=20, readout=False)["raw"]   # no readout error
        assert r["F_TG"] <= r["F_pop"] + 1e-9 <= f + 0.02, proto           # bounds below the true fidelity


def test_feedforward_latency_estimate_recovers_model_latency():
    from dynamic_entanglement.analysis import feedforward_latency_estimate
    from dynamic_entanglement.predict import model_expectations
    n = 8
    cal = Calibration.uniform(n, e_sx=0.0)                  # no conditional-gate error: the estimate is exact
    xb = model_expectations(make_plan(n, "dynamic"), cal, 1.5e-6)["x_all"]
    xc = model_expectations(make_plan(n, "deferred"), cal, 1.5e-6)["x_all"]
    est = feedforward_latency_estimate(xb, 1e-4, xc, 1e-4, cal.t2)
    assert est["t_ff_us"] == pytest.approx(1.5, rel=0.02)
    assert feedforward_latency_estimate(0.001, 0.01, 0.5, 0.01, cal.t2) is None
