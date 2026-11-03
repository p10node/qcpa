"""Circuit-level checks: exact term sum = statevector, unbiased sampler, tree = deferred-measurement circuits."""
import math

import networkx as nx
import numpy as np
import pytest
from qcore import Circuit, get_backend

from circuit_cutting.circuits import (gate_cut, kicked_ising_chain, obs_cut_fraction, obs_magnetisation, obs_z, obs_zz,
                                      qaoa_p1, qaoa_p1_edge_expectations, two_block_graph, wire_cut_chain_k1)
from circuit_cutting.sampler import CutEstimator, full_circuit_moments, observable_exact

NP = get_backend("numpy")


def _exact(c, obs):
    p = NP.probabilities(c)
    mom = full_circuit_moments(p, c.n_qubits, sorted({tuple(sorted(m)) for o in obs for _, m in o.terms}))
    return {o.name: observable_exact(o, mom) for o in obs}


def _chain_obs(n):
    return [obs_z(0), obs_z(n // 2 - 1), obs_z(n // 2), obs_zz(n // 2 - 1, n // 2), obs_magnetisation(n)]


def test_full_circuit_moments_match_qcore_expval():
    from qcore import Hamiltonian
    c = kicked_ising_chain(5, 2, 0.6)
    p = NP.probabilities(c)
    mom = full_circuit_moments(p, 5, [(1,), (1, 3), (0, 2, 4)])
    assert mom[(1,)] == pytest.approx(NP.expval(c, Hamiltonian([(1.0, "IZIII")])), abs=1e-12)
    assert mom[(1, 3)] == pytest.approx(NP.expval(c, Hamiltonian([(1.0, "IZIZI")])), abs=1e-12)
    assert mom[(0, 2, 4)] == pytest.approx(NP.expval(c, Hamiltonian([(1.0, "ZIZIZ")])), abs=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_exact_term_sum_equals_statevector_4q(k):
    c = kicked_ising_chain(4, k, 0.8)
    obs = _chain_obs(4)
    ce = CutEstimator(gate_cut(c, [0, 1]), obs)
    ce.enumerate()
    ex = ce.exact()
    ref = _exact(c, obs)
    for o in obs:
        assert ex[o.name]["cut_exact"] == pytest.approx(ref[o.name], abs=1e-12)


def test_cz_and_mixed_circuit_cut_exact():
    """A 4-qubit circuit with crossing CZ and RZZ gates of different angles, not a chain."""
    c = Circuit(4).h(0).ry(0.4, 1).rx(1.1, 2).h(3).cz(1, 2).rzz(0.37, 0, 3).rx(0.5, 1).ry(-0.8, 2).rzz(-1.2, 1, 2) \
        .cx(0, 1).h(2).cz(0, 2).rx(0.3, 0).rx(0.2, 3)
    obs = [obs_z(0), obs_z(3), obs_zz(0, 2), obs_zz(1, 3), obs_magnetisation(4)]
    prob = gate_cut(c, [0, 1])
    assert prob.k == 4
    ce = CutEstimator(prob, obs)
    ce.enumerate()
    ex = ce.exact()
    ref = _exact(c, obs)
    for o in obs:
        assert ex[o.name]["cut_exact"] == pytest.approx(ref[o.name], abs=1e-12)


def test_sampler_unbiased_and_variance_matches_gamma_4q():
    c = kicked_ising_chain(4, 2, 0.8)
    obs = _chain_obs(4)
    ce = CutEstimator(gate_cut(c, [0, 1]), obs)
    ref = _exact(c, obs)
    N = 200_000
    d = ce.draw(N, np.random.default_rng(1))
    rq = ce.requests(d, 1, 2)
    ce.enumerate(rq)
    ex = ce.exact()
    pd = ce.per_draw(d, rq, np.random.default_rng(3))
    for o in obs:
        x = pd[o.name]["est"]
        se = x.std(ddof=1) / math.sqrt(N)
        assert abs(x.mean() - ref[o.name]) < 4.5 * se, o.name
        assert x.var() == pytest.approx(ex[o.name]["var_theory_S1"], rel=0.03), o.name
    assert np.allclose(np.abs(pd["Z1Z2"]["est"]), 9.0)                       # ±Γ per draw
    # the sign-free control is biased by far more than its standard error
    xs = pd["Z1Z2"]["control_no_sign"]
    assert abs(xs.mean() - ref["Z1Z2"]) > 10 * xs.std() / math.sqrt(N)


def test_tree_matches_deferred_measurement_circuits():
    """Every sub-experiment of a 3-qubit fragment: signed distribution of the branch tree = qcore numpy statevector
    of the deferred-measurement circuit (ancilla parity = measurement sign)."""
    c = kicked_ising_chain(6, 2, 0.7)
    obs = _chain_obs(6)
    ce = CutEstimator(gate_cut(c, [0, 1, 2]), obs)
    mom = ce.enumerate()
    for side in ("L", "R"):
        fr = ce.frag[side]
        for flat in range(fr.n_patterns):
            circ, n_anc = fr.deferred_circuit(flat)
            p = NP.probabilities(circ).reshape(2 ** fr.m, 2 ** n_anc)
            par = np.array([bin(j).count("1") % 2 for j in range(2 ** n_anc)])
            D = (p * np.where(par == 0, 1.0, -1.0)[None, :]).sum(1)
            assert np.allclose(fr.F @ D, mom[side]["mS"][flat], atol=1e-12)
            assert mom[side]["norm"][flat] == pytest.approx(1.0, abs=1e-12)


def test_aer_device_route_agrees_with_tree():
    c = kicked_ising_chain(6, 2, 0.8)
    obs = [obs_zz(2, 3), obs_magnetisation(6)]
    ce = CutEstimator(gate_cut(c, [0, 1, 2]), obs)
    ref = _exact(c, obs)
    d = ce.draw(60_000, np.random.default_rng(5))
    rq = ce.requests(d, 1, 6)
    for s in ("L", "R"):
        ce.frag[s].aer_samples(lambda flat, s=s: get_backend("aer", seed=hash((s, flat)) & 0xFFFF), rq[s])
    pd = ce.per_draw(d, rq)
    for o in obs:
        x = pd[o.name]["est"]
        assert abs(x.mean() - ref[o.name]) < 4.5 * x.std() / math.sqrt(len(x)), o.name


def test_shots_per_draw_theory():
    c = kicked_ising_chain(6, 2, 0.8)
    ce = CutEstimator(gate_cut(c, [0, 1, 2]), [obs_zz(2, 3)])
    ce.enumerate()
    v1 = ce.var_theory_product(0, 1)
    assert v1 == pytest.approx(81.0 - ce.exact()["Z2Z3"]["cut_exact"] ** 2, rel=1e-12)
    d = ce.draw(40_000, np.random.default_rng(8))
    rq = ce.requests(d, 4, 9)
    ce.enumerate(rq)
    x = ce.per_draw(d, rq)["Z2Z3"]["est"]
    assert x.var() == pytest.approx(ce.var_theory_product(0, 4), rel=0.05)


def test_wire_cut_exact_and_gamma():
    n = 6
    prob = wire_cut_chain_k1(n, 0.8)
    obs = _chain_obs(n)
    assert prob.gamma == pytest.approx(4.0) and prob.sizes == {"L": 4, "R": 3}
    ce = CutEstimator(prob, obs)
    ce.enumerate()
    ex = ce.exact()
    ref = _exact(prob.full, obs)
    for o in obs:
        assert ex[o.name]["cut_exact"] == pytest.approx(ref[o.name], abs=1e-12)
        assert ex[o.name].get("var_theory_S1", 16.0) <= 16.0 + 1e-9


def test_qaoa_analytic_and_two_block_cut():
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (1, 5), (0, 4)])     # has triangles
    c = qaoa_p1(G, 0.53, 0.31)
    an = qaoa_p1_edge_expectations(G, 0.53, 0.31)
    mom = full_circuit_moments(NP.probabilities(c), 6, list(an))
    assert max(abs(an[e] - mom[e]) for e in an) < 1e-12
    G2, left, sep = two_block_graph(4, 2, seed=1)
    c2 = qaoa_p1(G2, 0.5, 0.35)
    prob = gate_cut(c2, left)
    assert prob.k == 2 and prob.sizes == {"L": 4, "R": 4}
    obs = [obs_cut_fraction(G2), obs_zz(*sep[0])]
    ce = CutEstimator(prob, obs)
    ce.enumerate()
    ex = ce.exact()
    ref = _exact(c2, obs)
    for o in obs:
        assert ex[o.name]["cut_exact"] == pytest.approx(ref[o.name], abs=1e-12)


def test_exhaustive_allocation_variance_theory():
    c = kicked_ising_chain(6, 1, 0.8)
    ce = CutEstimator(gate_cut(c, [0, 1, 2]), [obs_zz(2, 3)])
    ce.enumerate()
    e = ce.exact()["Z2Z3"]["cut_exact"]
    x = ce.exhaustive(6000, 2, 4)["Z2Z3"]
    assert abs(x.mean() - e) < 4.5 * x.std() / math.sqrt(len(x))
    assert x.var(ddof=1) == pytest.approx(ce.var_theory_exhaustive(0, 2), rel=0.08)
