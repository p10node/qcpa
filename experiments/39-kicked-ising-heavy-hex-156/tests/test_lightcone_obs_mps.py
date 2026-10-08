import math

import numpy as np

from qcore import get_backend
from kicked_ising_156.circuits import ki_circuit, stim_circuit
from kicked_ising_156.device import heavy_hex_patch
from kicked_ising_156.lightcone import cone, exact_values, pack_cones
from kicked_ising_156.mps import run_mps
from kicked_ising_156.observables import from_counts, z_stabilisers, zne_linear


def _z(p, n, sup):
    idx = np.arange(p.size)
    par = np.zeros(p.size, dtype=np.int64)
    for q in sup:
        par ^= (idx >> (n - 1 - q)) & 1
    return float(p @ (1 - 2 * par))


def test_lightcone_exact_equals_full_statevector():
    cg = heavy_hex_patch(2, 2)                                   # 35 qubits: cones at k ≤ 3 are proper sub-graphs
    sv = get_backend("aer", seed=0)
    for k in (2, 3):
        r = exact_values(cg, 0.8, k, {"b": [cg.bulk], "s": cg.path10[:3]}, all_sites=False, max_qubits=20)
        assert r["cone_sizes"]["b"] < cg.n
        # full statevector of a 35-qubit circuit is too big; check on the cone + one extra ring instead
        nodes = cone(cg, [cg.bulk] + cg.path10[:3], k + 1)          # one ring wider than needed: same values
        from kicked_ising_156.lightcone import sub_circuit
        c, loc = sub_circuit(cg, nodes, 0.8, k)
        assert len(nodes) <= 22
        p = np.abs(sv.statevector(c)) ** 2
        assert abs(r["values"]["b"] - _z(p, len(nodes), [loc[cg.bulk]])) < 1e-9
        assert abs(r["values"]["s"] - _z(p, len(nodes), [loc[q] for q in cg.path10[:3]])) < 1e-9


def test_lightcone_on_full_21_qubit_patch():
    cg = heavy_hex_patch(1, 2)
    sv = get_backend("aer", seed=0)
    p = np.abs(sv.statevector(ki_circuit(cg, 1.1, 3))) ** 2
    r = exact_values(cg, 1.1, 3, {"b": [cg.bulk]}, all_sites=True, max_qubits=21)
    assert abs(r["values"]["b"] - _z(p, cg.n, [cg.bulk])) < 1e-9
    assert abs(r["m"] - np.mean([_z(p, cg.n, [q]) for q in range(cg.n)])) < 1e-9
    packs = pack_cones({"a": [1, 2], "b": [2, 3], "c": [9]}, 3)
    assert sorted(m for _, ms in packs for m in ms) == ["a", "b", "c"]


def test_mps_exact_at_large_chi():
    cg = heavy_hex_patch(1, 2)
    sv = get_backend("aer", seed=0)
    p = np.abs(sv.statevector(ki_circuit(cg, 0.8, 3))) ** 2
    r = run_mps(cg, 0.8, 1024, [3], {"s": cg.path10})
    v = r["per_step"]["3"]
    assert abs(v["z"][cg.bulk] - _z(p, cg.n, [cg.bulk])) < 1e-8
    assert abs(v["strings"]["s"] - _z(p, cg.n, cg.path10)) < 1e-8
    assert v["fidelity_estimate"] > 1 - 1e-8


def test_observables_from_counts_and_zne():
    cg = heavy_hex_patch(1, 2)
    n = cg.n
    s0 = "0" * n
    s1 = "".join("1" if q == cg.bulk else "0" for q in range(n))
    o = from_counts({s0: 300, s1: 100}, cg)
    assert abs(o["z_bulk"] - 0.5) < 1e-12 and abs(o["se_z_bulk"] - math.sqrt(0.75 / 400)) < 1e-12
    assert abs(o["m"] - (1 - 2 * 100 / (400 * n))) < 1e-12
    assert o["z10"] == (0.5 if cg.bulk in cg.path10 else 1.0)
    v, se = zne_linear(0.3, 0.01, 0.1, 0.01)
    assert abs(v - 0.4) < 1e-12 and abs(se - math.hypot(0.015, 0.005)) < 1e-12


def test_clifford_checks_are_stabilisers():
    cg = heavy_hex_patch(2, 2)
    zs = z_stabilisers(cg, math.pi / 2, 2)
    assert zs["dimension"] >= 1 and zs["checks"]
    B = stim_circuit(cg, math.pi / 2, 2).compile_sampler(seed=0).sample(500)
    for c in zs["checks"]:
        par = np.prod(1 - 2 * B[:, c["support"]].astype(int), axis=1) * c["sign"]
        assert np.all(par == 1)
