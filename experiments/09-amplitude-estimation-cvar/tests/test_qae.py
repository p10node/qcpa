"""Correctness of the amplitude-estimation machinery: Grover rotation, IQAE, MLAE, payoff."""
from __future__ import annotations

import numpy as np
import pytest

from qcore import Circuit, get_backend

from qae_cvar.data import make_loss_grid, reweight_tail
from qae_cvar.iqae import iqae
from qae_cvar.mlae import mlae
from qae_cvar.montecarlo import mc_from_circuit, mc_from_pmf, mc_from_sampler
from qae_cvar.oracle import (apply_power, build_payoff_operator, build_tail_operator,
                             grover_operator, make_layout, payoff_angle)
from qae_cvar.sampling import ExactShotSampler

BE = get_backend("numpy")


def p_one(be, circuit: Circuit, q: int) -> float:
    p = be.probabilities(circuit)
    t = p.reshape([2] * circuit.n_qubits)
    return float(np.moveaxis(t, q, 0)[1].sum())


@pytest.mark.parametrize("threshold", [4, 6, 7])
def test_grover_operator_rotates_by_two_theta(threshold):
    m = 3
    grid = make_loss_grid("lognormal", m)
    lay = make_layout(m)
    a = float(grid.pmf[threshold:].sum())
    theta = float(np.arcsin(np.sqrt(a)))
    A = build_tail_operator(grid.pmf, threshold, lay)
    Q = grover_operator(A, lay.tail, lay)
    for k in range(4):
        c = A.copy()
        apply_power(c, Q, k)
        got = p_one(BE, c, lay.tail)
        want = float(np.sin((2 * k + 1) * theta) ** 2)
        assert got == pytest.approx(want, abs=1e-10), (k, got, want)


def test_payoff_operator_matches_analytic_expectation():
    m, threshold, c_scale = 3, 5, 0.25
    grid = make_loss_grid("student_t", m)
    lay = make_layout(m)
    A = build_payoff_operator(grid.pmf, threshold, lay, c_scale)
    got = p_one(BE, A, lay.payoff)
    top = 2 ** m - 1
    want = sum(grid.pmf[i] * np.sin(payoff_angle(i, threshold, top, c_scale)) ** 2
               for i in range(threshold, top + 1))
    assert got == pytest.approx(float(want), abs=1e-10)
    # tail ancilla is still the plain indicator
    assert p_one(BE, A, lay.tail) == pytest.approx(float(grid.pmf[threshold:].sum()), abs=1e-10)


def test_payoff_grover_operator_rotates():
    m, threshold, c_scale = 3, 5, 0.25
    grid = make_loss_grid("student_t", m)
    lay = make_layout(m)
    A = build_payoff_operator(grid.pmf, threshold, lay, c_scale)
    a = p_one(BE, A, lay.payoff)
    theta = float(np.arcsin(np.sqrt(a)))
    Q = grover_operator(A, lay.payoff, lay, reflect_qubits=lay.index + [lay.tail, lay.payoff])
    for k in range(3):
        c = A.copy()
        apply_power(c, Q, k)
        assert p_one(BE, c, lay.payoff) == pytest.approx(float(np.sin((2 * k + 1) * theta) ** 2), abs=1e-10)


def _fixed_amplitude_operator(a: float, m: int = 3, threshold: int = 5):
    grid = make_loss_grid("lognormal", m)
    pmf = reweight_tail(grid.pmf, threshold, a)
    lay = make_layout(m)
    A = build_tail_operator(pmf, threshold, lay)
    Q = grover_operator(A, lay.tail, lay)
    return A, Q, lay


def test_exact_sampler_agrees_with_backend_run():
    """The cached sampler must draw from the same distribution backend.run samples."""
    A, Q, lay = _fixed_amplitude_operator(0.3)
    s = ExactShotSampler(BE, A, Q, lay.tail)
    assert s.good_probability(0) == pytest.approx(0.3, abs=1e-10)
    assert s.good_probability(2) == pytest.approx(float(np.sin(5 * np.arcsin(np.sqrt(0.3))) ** 2), abs=1e-10)
    c = A.copy()
    apply_power(c, Q, 1)
    c.measure(lay.tail)
    n = 20000
    freq = sum(v for b, v in BE.run(c, shots=n).counts.items() if b[0] == "1") / n
    assert abs(freq - s.good_probability(1)) < 0.02


@pytest.mark.parametrize("eps", [0.05, 0.02])
def test_iqae_interval_covers_known_amplitude(eps):
    a = 0.3
    A, Q, lay = _fixed_amplitude_operator(a)
    sampler = ExactShotSampler(get_backend("numpy", seed=11), A, Q, lay.tail)
    covered = 0
    trials = 12
    for _ in range(trials):
        r = iqae(sampler, eps, alpha=0.05, shots_per_round=100)
        assert r.ci_hi - r.ci_lo <= 2 * eps + 1e-9
        assert r.ci_lo <= r.estimate <= r.ci_hi
        covered += int(r.ci_lo - 1e-9 <= a <= r.ci_hi + 1e-9)
    assert covered >= trials - 1      # nominal coverage 95 %; allow one miss in 12


def test_mlae_recovers_known_amplitude():
    a = 0.3
    A, Q, lay = _fixed_amplitude_operator(a)
    sampler = ExactShotSampler(get_backend("numpy", seed=3), A, Q, lay.tail)
    errs = [abs(mlae(sampler, schedule=(0, 1, 2, 4, 8), shots=100).estimate - a) for _ in range(8)]
    assert np.median(errs) < 0.01


def test_monte_carlo_baselines_agree():
    """The three ways of drawing the indicator (pmf, backend.run on A, cached sampler) agree."""
    a, m, threshold = 0.3, 3, 5
    A, Q, lay = _fixed_amplitude_operator(a, m, threshold)
    be = get_backend("numpy", seed=17)
    pmf = reweight_tail(make_loss_grid("lognormal", m).pmf, threshold, a)
    n = 40000
    got = [mc_from_pmf(pmf, threshold, n, np.random.default_rng(1)).estimate,
           mc_from_circuit(be, A, lay.tail, n).estimate,
           mc_from_sampler(ExactShotSampler(be, A, Q, lay.tail), n).estimate]
    for v in got:
        assert abs(v - a) < 0.01, got
