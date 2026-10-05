"""SQA kernel: reduction to classical SA at P = 1, the J_perp limits, brute-force minimum on a tiny QUBO,
dense/sparse field updates agree, neal wrapper agrees with qcore's QUBO.solve_sa."""
import itertools
import numpy as np
from qcore.qubo import QUBO
from sqa_qubo import sqa, solvers, data


def _ising_energy(h, J, s):
    return 0.5 * s @ J @ s + h @ s


def test_delta_h_is_classical_energy_change_at_p1():
    rng = np.random.default_rng(0)
    N = 6; J = rng.normal(size=(N, N)); J = (J + J.T) / 2; np.fill_diagonal(J, 0); h = rng.normal(size=N)
    s = rng.choice([-1.0, 1.0], size=N)
    f = h + J @ s
    for i in range(N):
        s2 = s.copy(); s2[i] *= -1
        dE = _ising_energy(h, J, s2) - _ising_energy(h, J, s)
        assert np.isclose(sqa.delta_h(s[i], f[i], 0.0, 123.0), dE)          # P = 1: no neighbour slices, J_perp irrelevant
    # the Metropolis threshold rule is min(1, exp(-dE/T))
    u = np.linspace(1e-6, 1, 1001)
    for dE, T in [(0.3, 0.1), (-0.2, 0.5), (0.0, 1.0)]:
        assert np.isclose(np.mean(sqa.metropolis_accept(dE, T, u)), min(1.0, np.exp(-dE / T)), atol=2e-3)


def test_jperp_limits():
    P, T = 8, 0.05
    g = np.array([3.0, 1.0, 0.1, 1e-3, 1e-9])
    jp = sqa.jperp(g, P, T)
    assert np.all(jp >= 0) and np.all(np.diff(jp) > 0)                     # grows as Gamma -> 0
    assert np.isclose(jp[-1], -0.5 * P * T * np.log(1e-9 / (P * T)))           # small Gamma: -(PT/2) ln(Gamma/PT) -> inf
    assert np.isclose(jp[0], -0.5 * P * T * np.log(np.tanh(3.0 / (P * T))))


def test_sqa_p1_equals_sa_at_same_temperature():
    """At P = 1 the transverse field drops out: SQA at fixed T (any Gamma schedule) is SA at constant T, trajectory
    for trajectory with the same seed."""
    q = QUBO(np.random.default_rng(1).normal(size=(10, 10)), 0.0)
    T = 0.3
    a = sqa.sqa_sample(q, R=8, P=1, T=T, steps=50, seed=7, gamma0=3.0, gamma1=1e-6)
    b = sqa.sa_numpy_sample(q, R=8, chains=1, sweeps=50, seed=7, T_hot=T, T_cold=T)
    assert np.array_equal(a["samples"], b["samples"])


def test_p1_samples_boltzmann():
    """P = 1 at fixed T: the kernel's stationary distribution is the classical Boltzmann distribution."""
    rng = np.random.default_rng(0); N = 4
    J = rng.normal(size=(N, N)); J = (J + J.T) / 2; np.fill_diagonal(J, 0); h = rng.normal(size=N); T = 0.7
    S = sqa.anneal_chains(h, J, 3000, 1, np.full(40, T), np.zeros(40), np.random.default_rng(1))[:, 0, :]
    states = list(itertools.product([1.0, -1.0], repeat=N))
    p = np.array([np.exp(-_ising_energy(h, J, np.array(s)) / T) for s in states]); p /= p.sum()
    idx = {s: k for k, s in enumerate(states)}
    emp = np.bincount([idx[tuple(s)] for s in S], minlength=len(states)) / len(S)
    assert 0.5 * np.abs(emp - p).sum() < 0.05


def test_frozen_slices_stay_aligned_at_tiny_gamma():
    """P > 1, Gamma -> 0: J_perp is huge, local moves cannot break slice alignment; only global moves change states."""
    rng = np.random.default_rng(2); N = 5
    J = rng.normal(size=(N, N)); J = (J + J.T) / 2; np.fill_diagonal(J, 0); h = rng.normal(size=N)
    init = np.repeat(rng.choice([-1.0, 1.0], size=(6, 1, N)), 8, axis=1)
    P, T = 8, 0.2
    jp = float(sqa.jperp(1e-12, P, T))
    S = sqa.anneal_chains(h, J, 6, P, np.full(30, P * T), np.full(30, jp), np.random.default_rng(3), global_moves=True, init=init)
    assert np.all(S == S[:, :1, :])


def test_sqa_finds_bruteforce_minimum_3var():
    rng = np.random.default_rng(4)
    for trial in range(3):
        Q = np.triu(rng.integers(-5, 6, size=(3, 3)).astype(float))
        q = QUBO(Q, 0.0)
        e_bf, _ = q.bruteforce()
        out = sqa.sqa_sample(q, R=8, P=8, T=0.05, steps=64, seed=trial)
        assert np.isclose(out["energies"].min(), e_bf)


def test_dense_and_sparse_field_updates_agree():
    inst = data.make("maxcut", 16, 0)
    h, J, c, _ = sqa._normalised_ising(inst.qubo)
    steps, P, T = 20, 8, 0.05
    jps = sqa.jperp(np.linspace(3, 1e-3, steps), P, T); temps = np.full(steps, P * T)
    a = sqa.anneal_chains(h, J, 4, P, temps, jps, np.random.default_rng(3), global_moves=True, sparse=True)
    b = sqa.anneal_chains(h, J, 4, P, temps, jps, np.random.default_rng(3), global_moves=True, sparse=False)
    assert np.array_equal(a, b)


def test_colour_classes_are_independent_sets():
    inst = data.make("setcover", (20, 15), 0)
    h, J, c, _ = sqa._normalised_ising(inst.qubo)
    members, valid = sqa.colour_classes(J)
    seen = np.concatenate([m[v] for m, v in zip(members, valid)])
    assert sorted(seen) == list(range(len(h)))
    for m, v in zip(members, valid):
        mm = m[v]
        assert not np.any(J[np.ix_(mm, mm)])


def test_neal_wrapper_matches_qcore_solve_sa():
    inst = data.make("assignment", 4, 0)
    e_q, _ = inst.qubo.solve_sa(num_reads=8, seed=5, num_sweeps=200)
    out = solvers.sa_neal_sample(inst.qubo, R=8, sweeps=200, seed=5)
    assert np.isclose(out["energies"].min(), e_q)
