"""Unit tests on the encodings: mirror targets, patch factorisation, Clifford+T distributions, T bookkeeping,
device partition, XEB / polarisation estimators, identity with experiment 36's generator."""
from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import stim

from qcore import get_backend
from verifiable_rcs import layered as L
from verifiable_rcs import stats as S
from verifiable_rcs.analysis import analyse_A, analyse_B, analyse_C, counts_matrix
from verifiable_rcs.circuits import make_spec
from verifiable_rcs.device import (bipartite_edge_colouring, build_chip, check_colouring, chip_from_json, chip_to_json,
                                   grow_patches)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fez():
    from qcore.hwjob import get_backend as hw
    return hw("fake:fez")


@pytest.fixture(scope="module")
def chip(fez):
    return build_chip(fez)


@pytest.fixture(scope="module")
def sv():
    return get_backend("aer", seed=0)


class _It:                                             # minimal stand-in for qcore.hwjob.Item
    def __init__(self, counts, meta, exact):
        self.counts, self.meta, self.exact = counts, meta, exact
        self.physical_qubits = []


def _small_region(chip, m=10):
    reg = chip.patches[0][:m]
    assert nx.is_connected(chip.graph.subgraph(reg))
    return reg


# ----------------------------------------------------------------------------- device
def test_chip_partition_and_colouring(chip):
    assert check_colouring(chip.colour)
    assert max(chip.colour.values()) <= 2                       # heavy-hex: 3 colours suffice
    assert sorted(q for p in chip.patches for q in p) == sorted(chip.graph.nodes)
    for m in range(1, len(chip.patches) + 1):                     # nested regions are connected
        assert nx.is_connected(chip.graph.subgraph(chip.region(m)))
    for p in chip.patches:
        assert nx.is_connected(chip.graph.subgraph(p)) and len(p) <= 24
    assert all(chip.cal["cz"][e] < 0.05 for e in chip.colour)    # broken couplers (error 1.0 on fake:fez) dropped
    for n in (20, 40):                                            # small regions avoid readout outliers
        reg, _ = chip.region_for_size(n)
        assert not set(reg) & {q for q, _ in chip.dropped_qubits}
    again = chip_from_json(chip_to_json(chip))
    assert again.patches == chip.patches and again.colour == chip.colour and again.cal["cz"] == {e: chip.cal["cz"][e] for e in chip.colour}


def test_edge_colouring_random_bipartite():
    rng = np.random.default_rng(1)
    for _ in range(5):
        G = nx.bipartite.random_graph(12, 12, 0.25, seed=int(rng.integers(1000)))
        if G.number_of_edges() == 0:
            continue
        col = bipartite_edge_colouring(G)
        assert check_colouring(col) and len(col) == G.number_of_edges()
        assert max(col.values()) + 1 == max(d for _, d in G.degree)


def test_patch_growth_on_grid():
    G = nx.grid_2d_graph(6, 10)
    G = nx.convert_node_labels_to_integers(G)
    patches, _ = grow_patches(G, 20, 24)
    assert sorted(q for p in patches for q in p) == list(range(60))
    assert all(nx.is_connected(G.subgraph(p)) for p in patches)


# ----------------------------------------------------------------------------- experiment 36 identity
def test_chain_generator_is_experiment_36s():
    spec = make_spec("1d", 20, 8, 0)
    c = spec.circuit()
    assert spec.gate_counts() == (180, 76)
    r36 = ROOT.parent / "36-random-circuit-sampling-xeb" / "src" / "rcs_xeb" / "circuits.py"
    if r36.exists():
        body = lambda t: t[t.index("from __future__"):]
        assert body((ROOT / "src" / "verifiable_rcs" / "circuits.py").read_text()) == body(r36.read_text())
    assert c.n_qubits == 20


# ----------------------------------------------------------------------------- A: mirror target
@pytest.mark.parametrize("d", [1, 3, 6])
def test_mirror_target_is_exact(chip, sv, d):
    reg = _small_region(chip, 10)
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d)
    bw = L.haar_brickwork(reg, cz, d, 3, chip.n_device)
    P = L.random_pauli_layer(reg, 3, d, chip.n_device)
    ops, t = L.haar_mirror(bw, P)
    p = np.abs(sv.statevector(L.to_qcore(ops, reg, measure=False))) ** 2
    assert p[int("".join(str(t[q]) for q in reg), 2)] == pytest.approx(1.0, abs=1e-9)
    # the second half is not the literal inverse: its single-qubit gates differ from U's inverse gates
    assert L.count_ops(ops)["u3"] == 2 * (d + 1) * len(reg)


def test_mirror_target_matches_stim_for_clifford_frames(chip):
    """Frame propagation through CZ (labels) agrees with Stim's Clifford conjugation."""
    reg = _small_region(chip, 12)
    d = 5
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d)
    P = L.random_pauli_layer(reg, 1, d, chip.n_device)
    F = {q: L.P2BITS[P[q]] for q in reg}
    ps = stim.PauliString("".join(P[q] if P[q] != "I" else "_" for q in reg))
    circ = stim.Circuit()
    pos = {q: i for i, q in enumerate(reg)}
    for layer in reversed(cz):
        for a, b in layer:
            L.push_cz(F, a, b)
            circ.append("CZ", [pos[a], pos[b]])
    ref = ps.after(circ)
    assert all(L.BITS2P[F[q]] == (ref[pos[q]] and "_XYZ"[ref[pos[q]]] or "I").replace("_", "I") for q in reg)


# ----------------------------------------------------------------------------- B: patch factorisation
def test_patch_circuit_factorises(chip, sv):
    reg, m = chip.region_for_size(40)
    pid = chip.patch_of()
    E = chip.edges_in(reg)
    intra = {e for e in E if pid[e[0]] == pid[e[1]]}
    d = 4
    cz = L.cz_layers_for(reg, E, chip.colour, d, allowed=intra)
    assert all(pid[a] == pid[b] for layer in cz for a, b in layer)          # no CZ crosses a patch boundary
    full = L.cz_layers_for(reg, E, chip.colour, d)
    assert sum(map(len, full)) > sum(map(len, cz))                           # something was cut
    # the patch circuit restricted to patch j equals the patch circuit built for patch j alone, in every region
    j0 = chip.patches[0]
    bw40 = L.haar_brickwork(reg, cz, d, 0, chip.n_device, tag="patch")
    pcz = L.cz_layers_for(j0, E, chip.colour, d, allowed=intra)
    bwj = L.haar_brickwork(j0, pcz, d, 0, chip.n_device, tag="patch")
    i0 = [reg.index(q) for q in j0]
    assert np.allclose(bw40.oneq[:, i0, :], bwj.oneq)
    assert [sorted(l) for l in pcz] == [sorted(e for e in l if e[0] in j0 and e[1] in j0) for l in cz]
    # small explicit check: a 2-patch toy circuit's statevector is the tensor product of the two patch states
    a, b = chip.patches[0][:5], chip.patches[1][:4]
    toy = a + b
    Et = [e for e in chip.colour if e[0] in toy and e[1] in toy and ((e[0] in a) == (e[1] in a))]
    tcz = L.cz_layers_for(toy, Et, chip.colour, 3)
    bt = L.haar_brickwork(toy, tcz, 3, 2, chip.n_device, tag="patch")
    psi = sv.statevector(L.to_qcore(bt.forward_ops(), toy, measure=False))
    pa = sv.statevector(L.to_qcore(L.haar_brickwork(a, L.cz_layers_for(a, Et, chip.colour, 3), 3, 2, chip.n_device, tag="patch").forward_ops(), a, measure=False))
    pb = sv.statevector(L.to_qcore(L.haar_brickwork(b, L.cz_layers_for(b, Et, chip.colour, 3), 3, 2, chip.n_device, tag="patch").forward_ops(), b, measure=False))
    assert np.allclose(np.abs(psi) ** 2, np.kron(np.abs(pa) ** 2, np.abs(pb) ** 2), atol=1e-10)


# ----------------------------------------------------------------------------- C: Clifford + T
@pytest.mark.parametrize("d,k", [(2, 0), (3, 4), (4, 8), (6, 8)])
def test_clifford_t_distribution_vs_statevector(chip, sv, d, k):
    reg = _small_region(chip, 10)
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d)
    cb = L.clifford_brickwork(reg, cz, d, 5, chip.n_device)
    P = L.random_pauli_layer(reg, 5, d, chip.n_device, tag="cliff_pauli")
    tp = L.t_slots(cb, 5, 8)[:k]
    ops = L.clifford_t_mirror(cb, P, tp)
    dist = L.clifford_t_distribution(ops, reg)
    p = np.abs(sv.statevector(L.to_qcore(ops, reg, measure=False))) ** 2
    q = np.zeros_like(p)
    for s_, v in dist.items():
        q[int(s_, 2)] = v
    assert np.abs(p - q).max() < 1e-9
    assert len(dist) <= 2 ** k
    z, zz = L.distribution_marginals(dist, len(reg), [(0, 1)])
    Z = 1 - 2 * ((np.arange(2 ** len(reg))[:, None] >> (len(reg) - 1 - np.arange(len(reg)))[None, :]) & 1)
    assert np.allclose(z, p @ Z, atol=1e-9)
    if k == 0:                                                  # Stim: deterministic bitstring
        sim = stim.TableauSimulator()
        sim.do(L.to_stim(ops, reg))
        bits = "".join("1" if sim.peek_z(i) == -1 else "0" for i in range(len(reg)))
        assert dist == {bits: pytest.approx(1.0)}


def test_t_count_bookkeeping(chip):
    reg = chip.region_for_size(40)[0]
    d = 8
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d)
    cb = L.clifford_brickwork(reg, cz, d, 0, chip.n_device)
    P = L.random_pauli_layer(reg, 0, d, chip.n_device, tag="cliff_pauli")
    slots = L.t_slots(cb, 0, 8)
    assert len(set(slots)) == 8 and all(0 <= s < 2 * (d + 1) and q in reg for s, q in slots)
    for k in (0, 4, 8):
        ops = L.clifford_t_mirror(cb, P, slots[:k])
        assert L.count_ops(ops).get("t", 0) == k
        assert L.count_ops(ops)["cz"] == 2 * cb.n_cz()
    assert set(slots[:4]) <= set(slots[:8])                     # k = 4 is a subset of k = 8


def test_clifford_twin_is_a_mirror(chip, sv):
    reg = _small_region(chip, 9)
    d = 3
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, d)
    bw = L.haar_brickwork(reg, cz, d, 0, chip.n_device)
    P = L.random_pauli_layer(reg, 0, d, chip.n_device)
    ops, target = L.clifford_twin_ops(bw, P, 0)
    from qcore import Circuit
    c = Circuit(len(reg))
    pos = {q: i for i, q in enumerate(reg)}
    for op in ops:
        if op[0] == "barrier":
            continue
        if op[0] == "rz":
            c.rz(op[2], pos[op[1]])
        elif op[0] == "cz":
            c.cz(pos[op[1]], pos[op[2]])
        else:
            getattr(c, op[0])(pos[op[1]])
    p = np.abs(sv.statevector(c)) ** 2
    assert p[int(target, 2)] == pytest.approx(1.0, abs=1e-9)


def test_forward_clifford_marginals_are_uninformative(chip):
    """The reason C is mirrored: a forward random Clifford brickwork leaves almost every <Z_q> exactly 0."""
    reg = chip.region_for_size(40)[0]
    cz = L.cz_layers_for(reg, chip.edges_in(reg), chip.colour, 8)
    cb = L.clifford_brickwork(reg, cz, 8, 0, chip.n_device)
    r = L.forward_clifford_nonzero_fraction(cb, [(0, 1)])
    assert r["frac_nonzero_z"] < 0.15


# ----------------------------------------------------------------------------- estimators
def test_polarisation_and_success_estimators():
    n, S_ = 12, 20000
    rng = np.random.default_rng(0)
    t = "".join(map(str, rng.integers(0, 2, n)))
    tb = np.frombuffer(t.encode(), dtype=np.uint8) - 48
    for gamma in (1.0, 0.6, 0.2):                              # globally depolarised output
        ok = rng.random(S_) < gamma
        rand = rng.integers(0, 2, (S_, n))
        B = np.where(ok[:, None], tb[None, :], rand)
        counts = {}
        for row in B:
            k = "".join(map(str, row))
            counts[k] = counts.get(k, 0) + 1
        r = analyse_A(_It(counts, {"n": n, "depth": 2, "seed": 0}, {"target": t}))
        assert r["gamma"] == pytest.approx(gamma, abs=4 * r["gamma_se"] + 1e-3)
        assert r["p_success"] == pytest.approx(gamma + (1 - gamma) / 2 ** n, abs=0.02)
    lo, hi = S.wilson(0, 100)
    assert lo == pytest.approx(0, abs=1e-12) and 0.02 < hi < 0.05


def test_xeb_patch_estimator_ideal_and_uniform():
    rng = np.random.default_rng(3)
    m1, m2 = 6, 5
    p1 = rng.exponential(size=2 ** m1); p1 /= p1.sum()
    p2 = rng.exponential(size=2 ** m2); p2 /= p2.sum()
    S_ = 40000

    def draws(ideal):
        x1 = rng.choice(2 ** m1, size=S_, p=p1) if ideal else rng.integers(0, 2 ** m1, S_)
        x2 = rng.choice(2 ** m2, size=S_, p=p2) if ideal else rng.integers(0, 2 ** m2, S_)
        counts = {}
        for a, b in zip(x1, x2):
            k = format(a, f"0{m1}b") + format(b, f"0{m2}b")
            counts[k] = counts.get(k, 0) + 1
        return counts
    meta = {"n": m1 + m2, "depth": 1, "seed": 0, "patch_positions": [list(range(m1)), list(range(m1, m1 + m2))],
            "patch_ids": [0, 1]}
    r = analyse_B(_It(draws(True), meta, {}), [p1, p2], 4, 50, rng)
    for pr in r["patches"]:
        assert pr["ratio"] == pytest.approx(1.0, abs=4 * pr["ratio_se"])
    assert r["product_ratio"] == pytest.approx(1.0, abs=0.1)
    u = analyse_B(_It(draws(False), meta, {}), [p1, p2], 4, 50, rng)
    for pr in u["patches"]:
        assert pr["ratio"] == pytest.approx(0.0, abs=4 * pr["ratio_se"])


def test_c_metrics_floor_and_depolarised():
    rng = np.random.default_rng(5)
    n = 8
    dist = {"01100101": 0.5, "01100111": 0.25, "11100101": 0.25}
    z, zz = L.distribution_marginals(dist, n, [(0, 1), (6, 7)])
    ex = {"dist": dist, "z": list(z), "zz": list(zz), "edges_pos": [(0, 1), (6, 7)], "sum_p2": sum(v * v for v in dist.values()),
          "support": 3, "n_det": int(np.sum(np.abs(z) > 1 - 1e-9)), "n_nontrivial": int(np.sum(np.abs(z) < 1 - 1e-9))}
    keys = list(dist)
    S_ = 20000
    for F in (1.0, 0.5):
        ok = rng.random(S_) < F
        pick = rng.choice(len(keys), S_, p=[dist[k] for k in keys])
        rnd = rng.integers(0, 2, (S_, n))
        counts = {}
        for s_ in range(S_):
            k = keys[pick[s_]] if ok[s_] else "".join(map(str, rnd[s_]))
            counts[k] = counts.get(k, 0) + 1
        r = analyse_C(_It(counts, {"n": n, "depth": 1, "k": 2, "seed": 0}, ex), 20, rng)
        assert r["metrics"]["F_xeb"] == pytest.approx(F + (1 - F) / (2 ** n * ex["sum_p2"]), abs=0.03)
        assert r["metrics"]["lambda_det"] == pytest.approx(F, abs=0.03)
        assert r["metrics"]["lambda_T"] == pytest.approx(F, abs=0.05)


def test_fit_exp_recovers_rate():
    f, A = 0.93, 0.8
    x = np.array([8, 16, 32])
    y = A * f ** x
    r = S.fit_exp(x, y, 0.01 * y)
    assert r["f"] == pytest.approx(f, rel=1e-9) and r["A"] == pytest.approx(A, rel=1e-9)
    e = S.extrapolate_chip([{"n": 20, "eps": 4e-3, "eps_se": 2e-4}, {"n": 40, "eps": 4e-3, "eps_se": 2e-4}], 50, 150, 8)
    assert e["constant"]["F"] == pytest.approx((1 - 4e-3) ** 400)
    lo, hi = e["constant"]["F_ci95"]
    assert lo < e["constant"]["F"] < hi
