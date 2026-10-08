"""Encoding checks: light-cone energies vs full statevectors, ILP vs brute force, selection on the device graph,
edge colouring, and the fractional transpilation (rzz count = |E|, folded angles in range, pinned qubits)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from heavyhex_qaoa import classical as C
from heavyhex_qaoa import graphs as Gm
from heavyhex_qaoa import lightcone as L


@pytest.fixture(scope="module")
def fez():
    from qcore.hwjob import get_backend
    be = get_backend("fake:fez")
    cal = Gm.calibration(be)
    return be, cal, Gm.good_graph(be, cal)


def _sub(fez, n):
    be, cal, gg = fez
    return Gm.select(gg, n, cal)


@pytest.mark.parametrize("n", [8, 10, 12])
@pytest.mark.parametrize("family", ["pmJ", "wJ"])
def test_lightcone_equals_full_statevector(fez, n, family):
    sel = _sub(fez, n)
    J = Gm.instance(sel, family, 3)
    D = L.diag_energies(sel.n, sel.edges, J)
    rng = np.random.default_rng(n)
    for p in (1, 2, 3):
        g, b = rng.uniform(-1, 1, p), rng.uniform(-1, 1, p)
        psi = L.statevector(sel.n, sel.edges, J, g, b)
        Ef = float(np.dot(np.abs(psi) ** 2, D))
        El = L.LightCones(sel.n, sel.edges, J, p).energy(g, b)
        assert abs(Ef - El) < 1e-9
        if p == 1:
            assert abs(L.energy_p1(sel.n, sel.edges, J, g[0], b[0]) - Ef) < 1e-9


def test_statevector_matches_qcore_aer(fez):
    from qcore import get_backend
    from heavyhex_qaoa.circuits import qaoa_qcore
    sel = _sub(fez, 8)
    J = Gm.instance(sel, "wJ", 0)
    g, b = [0.4, 0.7], [0.3, 0.2]
    psi_aer = get_backend("aer", seed=0).statevector(qaoa_qcore(sel.n, sel.edges, J, g, b))
    psi = L.statevector(sel.n, sel.edges, J, g, b)
    assert abs(abs(np.vdot(psi_aer, psi)) - 1) < 1e-9


def test_gauge_invariance_of_tree_cones(fez):
    """At p ≤ 3 every heavy-hex cone is a tree, so ⟨H⟩ depends on |J| only (signs gauge away)."""
    sel = _sub(fez, 50)
    J = Gm.instance(sel, "pmJ", 1)
    for p in (1, 2):
        g, b = [0.6, 0.3][:p], [0.35, 0.2][:p]
        assert abs(L.LightCones(sel.n, sel.edges, J, p).energy(g, b)
                   - L.LightCones(sel.n, sel.edges, np.abs(J), p).energy(g, b)) < 1e-9


def test_known_maxcut_value():
    """p = 1 on a 3-regular tree-like cone: ⟨C_e⟩ = 1/2 + (1/4)·sin4β·sinγ·2cos²γ; at (0.616, 0.393) ratio ≈ 0.6924."""
    # star of two degree-3 vertices joined by an edge = the radius-1 cone of a 3-regular triangle-free graph
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]
    J = np.ones(5)
    zz = L.zz_p1(6, edges, J, 0.616, 0.393)[0]
    c = 0.5 * (1 - zz)
    assert abs(c - (0.5 + 0.25 * math.sin(4 * 0.393) * math.sin(0.616) * 2 * math.cos(0.616) ** 2)) < 1e-12
    assert abs(c - 0.6924) < 1e-3


@pytest.mark.parametrize("n", [10, 14, 16])
@pytest.mark.parametrize("family", ["pmJ", "wJ"])
def test_ilp_equals_bruteforce(fez, n, family):
    sel = _sub(fez, n)
    for seed in (0, 1):
        J = Gm.instance(sel, family, seed)
        a = C.ground_ilp(sel.n, sel.edges, J)
        b = C.ground_bruteforce(sel.n, sel.edges, J)
        assert a["optimal"]
        assert abs(a["energy"] - b["energy"]) < 1e-9
        assert abs(C.energies(a["bits"][None, :], sel.edges, J)[0] - a["energy"]) < 1e-9


def test_local_search_and_sa_reach_small_optima(fez):
    sel = _sub(fez, 16)
    J = Gm.instance(sel, "pmJ", 0)
    eg = C.ground_bruteforce(sel.n, sel.edges, J)["energy"]
    ls = C.local_search(C.uniform_bits(sel.n, 200, 0), sel.edges, J)
    sa = C.simulated_annealing(sel.n, sel.edges, J, reads=50, sweeps=50, seed=0)
    assert ls["best"] == pytest.approx(eg)
    assert sa["best"] == pytest.approx(eg)
    # a local minimum has no improving 1-flip
    z = 1 - 2 * ls["bits_best"].astype(float)
    E0 = C.energies(ls["bits_best"][None, :], sel.edges, J)[0]
    for q in range(sel.n):
        b2 = ls["bits_best"].copy()
        b2[q] ^= 1
        assert C.energies(b2[None, :], sel.edges, J)[0] >= E0 - 1e-12


def test_selection_is_induced_heavy_hex_subgraph(fez):
    be, cal, gg = fez
    G = Gm.coupling_graph(be)
    for n in (20, 50, 100):
        sel = Gm.select(gg, n, cal)
        assert sel.n == n and len(set(sel.phys)) == n
        assert sel.graph().number_of_nodes() == n
        import networkx as nx
        assert nx.is_connected(sel.graph())
        for a, b in sel.edges:                         # every logical edge is a device coupler
            assert G.has_edge(sel.phys[a], sel.phys[b])
        assert max(dict(sel.graph().degree()).values()) <= 3
        assert L.is_triangle_free(sel.n, sel.edges)
        bad = set(gg.dropped_readout) | set(gg.dropped_cz_cover)
        assert not (set(sel.phys) & bad)
        for a, b in sel.edges:                         # no outlier CZ coupler inside the selection
            assert cal["cz"][tuple(sorted((sel.phys[a], sel.phys[b])))] <= gg.thresholds["max_2q_error"]


def test_edge_colouring_uses_three_colours(fez):
    sel = _sub(fez, 100)
    cols = Gm.edge_colouring(sel.n, sel.edges)
    assert max(cols) + 1 == 3


def test_fractional_transpile_rzz_count_and_range(fez):
    from qcore.hwjob import get_backend, transpile_items
    from heavyhex_qaoa import hw
    cfg = hw.Config(sizes=[20], ps=[1, 2], instances=[("wJ", 0)], grid_n=None, transfer=[])
    be = get_backend("fake:fez", fractional=True)
    plan = hw.make_plan(be, cfg, log=None)
    items = hw.items_for(plan, fractional=True)
    hw.pin_layouts({it.label: it.meta["pinned_layout"] for it in items})
    transpile_items(items, be, 3, 0)
    for it in items:
        ne = it.meta["n_edges"] * it.meta["p"]
        assert it.ops.get("rzz", 0) == ne and it.ops.get("cz", 0) == 0
        assert it.swaps == 0 and it.depth_2q == 3 * it.meta["p"]
        angs = [float(i.operation.params[0]) for i in it.isa.data if i.operation.name == "rzz"]
        assert all(0 <= a <= math.pi / 2 + 1e-9 for a in angs)
        assert list(it.physical_qubits) == it.meta["pinned_layout"]
    beC = get_backend("fake:fez")
    itemsC = hw.items_for(plan, fractional=False)
    hw.pin_layouts({it.label: it.meta["pinned_layout"] for it in itemsC})
    transpile_items(itemsC, beC, 3, 0)
    for a, b in zip(items, itemsC):
        assert b.ops.get("cz", 0) == 2 * a.ops["rzz"] and b.physical_qubits == a.physical_qubits
