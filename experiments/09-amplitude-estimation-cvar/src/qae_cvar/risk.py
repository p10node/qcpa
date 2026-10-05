"""VaR / CVaR of the discretised loss distribution: exact (classical, from the pmf) and quantum
(bisection over comparator thresholds driven by IQAE tail probabilities + one payoff estimation).

Definitions (level beta, here 0.95), L discretised on bins i = 0 .. 2^m - 1 with value v_i:

    VaR_beta  = min{ v_t : P(L <= v_t) >= beta }                       (a grid point)
    CVaR_beta = E[ L | L >= VaR_beta ]
              = VaR_beta + E[(L - VaR_beta) 1{L >= VaR_beta}] / P(L >= VaR_beta)

With g(s) = P(index >= s) (what the comparator + QAE estimates), P(L <= v_t) >= beta is the same as
g(t+1) <= 1 - beta, so the VaR bin index is t* = s* - 1 with s* = min{ s : g(s) <= 1 - beta }.
g is monotone decreasing, so s* is found by bisection: m QAE calls for 2^m bins.

The conditional excess is obtained from the payoff operator (oracle.build_payoff_operator), which
rotates an ancilla by 2*theta(i), theta(i) = c (f(i) - 1/2) + pi/4, for the linear payoff
f(i) = (i - t)/(top - t) on the tail. Then

    P(payoff = 1) = sum_{i >= t} p_i sin^2(theta(i)) = g/2 + (1/2) sum_{i >= t} p_i sin(2c (f_i - 1/2)),

which is inverted for S = sum_{i >= t} p_i f_i either linearly (sin x ~ x, error O(c^2)) or by the
arcsin rescaling of Woerner & Egger (arXiv:1806.06893, exact if f were constant on the tail).
Finally E[(L - VaR) 1_tail] = delta * (top - t) * S, delta = bin width.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import LossGrid
from .iqae import iqae
from .oracle import build_payoff_operator, build_tail_operator, grover_operator, make_layout
from .sampling import ExactShotSampler


@dataclass(frozen=True)
class RiskFigures:
    var_index: int
    var: float
    cvar: float
    tail_prob: float


def exact_var_cvar(grid: LossGrid, level: float = 0.95) -> RiskFigures:
    """Ground truth straight from the pmf (no circuits)."""
    pmf = np.asarray(grid.pmf, dtype=float)
    cdf = np.cumsum(pmf)
    t = int(np.searchsorted(cdf, level, side="left"))
    t = min(t, len(pmf) - 1)
    tail = float(pmf[t:].sum())
    values = grid.value(np.arange(len(pmf)))
    cvar = float((pmf[t:] * values[t:]).sum() / tail) if tail > 0 else float(values[t])
    return RiskFigures(t, float(values[t]), cvar, tail)


def invert_payoff(p1: float, tail_prob: float, c: float, method: str = "arcsin") -> float:
    """S = sum_{i >= t} p_i f_i from P(payoff = 1) and the tail probability."""
    if tail_prob <= 0:
        return 0.0
    if method == "linear":
        return (p1 - tail_prob / 2) / c + tail_prob / 2
    if method == "arcsin":
        u = np.clip(2.0 * p1 / tail_prob - 1.0, -1.0, 1.0)
        return float(tail_prob * (0.5 + np.arcsin(u) / (2.0 * c)))
    raise ValueError(method)


def cvar_from_payoff(grid: LossGrid, t: int, tail_prob: float, p1: float, c: float,
                     method: str = "arcsin") -> float:
    """CVaR = VaR + delta * (top - t) * S / tail_prob."""
    top = grid.n_bins - 1
    var = float(grid.value(t))
    if tail_prob <= 0 or top <= t:
        return var
    S = invert_payoff(p1, tail_prob, c, method)
    return var + grid.delta * (top - t) * S / tail_prob


def exact_payoff_probability(grid: LossGrid, t: int, c: float) -> float:
    """P(payoff = 1) computed classically from the pmf (isolates the linearisation bias)."""
    from .oracle import payoff_angle
    top = grid.n_bins - 1
    return float(sum(grid.pmf[i] * np.sin(payoff_angle(i, t, top, c)) ** 2 for i in range(t, top + 1)))


def _tail_sampler(backend, grid: LossGrid, layout, s: int, k_max: int) -> ExactShotSampler:
    A = build_tail_operator(grid.pmf, s, layout)
    Q = grover_operator(A, layout.tail, layout)
    return ExactShotSampler(backend, A, Q, layout.tail, k_max=k_max)


def _estimate(backend, grid, layout, s, epsilon, alpha, shots, k_max):
    smp = _tail_sampler(backend, grid, layout, s, k_max)
    return iqae(smp, epsilon, alpha=alpha, shots_per_round=shots)


def _payoff_estimate(backend, grid, layout, t, c, epsilon, alpha, shots, k_max):
    Ap = build_payoff_operator(grid.pmf, t, layout, c)
    Qp = grover_operator(Ap, layout.payoff, layout,
                         reflect_qubits=layout.index + [layout.tail, layout.payoff])
    smp = ExactShotSampler(backend, Ap, Qp, layout.payoff, k_max=k_max)
    return iqae(smp, epsilon, alpha=alpha, shots_per_round=shots)


EPS_FLOOR = 1e-5


def quantum_var_cvar(backend, grid: LossGrid, level: float = 0.95, epsilon: float = 0.01,
                     epsilon_cvar: float = 0.01, alpha: float = 0.05, shots_per_round: int = 100,
                     c: float = 0.25, k_max: int = 64, method: str = "arcsin") -> dict:
    """Bisection for the VaR index over comparator thresholds, then a payoff estimation.

    Error propagation matters here and is done explicitly. With E = CVaR - VaR = delta (top-t) S / g,

        dE/dg  = -E / g,      dE/dS = delta (top - t) / g,      dS/dp1 = 1 / (c sqrt(1 - u^2)),

    so a *probability* precision epsilon on g or p1 turns into a much larger *loss-unit* error on
    CVaR (amplified by 1/g and by 1/c). A single fixed epsilon therefore gives a useless CVaR CI.
    We instead take a target absolute CVaR precision `epsilon_cvar` in loss units and run two
    passes: a coarse pass at `epsilon` to learn g and E, then a refined pass at the precisions the
    propagation formulas demand. All oracle queries of both passes are counted.
    """
    layout = make_layout(grid.m)
    target = 1.0 - level
    top = grid.n_bins - 1
    queries = 0
    trace = []

    # ---- 1. bisection for s* = min{s : g(s) <= 1 - level}; VaR bin is t = s* - 1
    lo, hi = 1, grid.n_bins
    while lo < hi:
        mid = (lo + hi) // 2
        r = _estimate(backend, grid, layout, mid, epsilon, alpha, shots_per_round, k_max)
        queries += r.n_oracle_queries
        trace.append({"s": mid, "g_hat": r.estimate, "g_exact": float(grid.pmf[mid:].sum()),
                      "ci": [r.ci_lo, r.ci_hi], "queries": r.n_oracle_queries})
        if r.estimate <= target:
            hi = mid
        else:
            lo = mid + 1
    t = max(lo - 1, 0)
    var_hat = float(grid.value(t))
    span = grid.delta * max(top - t, 0)

    # ---- 2. coarse pass: g and p1 at the nominal epsilon
    rg = _estimate(backend, grid, layout, t, epsilon, alpha, shots_per_round, k_max)
    rp = _payoff_estimate(backend, grid, layout, t, c, max(epsilon * c, EPS_FLOOR),
                          alpha, shots_per_round, k_max)
    queries += rg.n_oracle_queries + rp.n_oracle_queries
    g0 = max(rg.estimate, 1e-6)
    E0 = max(cvar_from_payoff(grid, t, g0, rp.estimate, c, method) - var_hat, 1e-6)
    coarse = {"epsilon_g": epsilon, "epsilon_p1": max(epsilon * c, EPS_FLOOR),
              "g": g0, "excess": E0, "cvar": var_hat + E0,
              "queries": rg.n_oracle_queries + rp.n_oracle_queries}

    # ---- 3. refined pass at the precisions error propagation demands (half the budget each)
    eps_g = max(0.5 * epsilon_cvar * g0 / E0, EPS_FLOOR)
    u0 = float(np.clip(2.0 * rp.estimate / g0 - 1.0, -0.999, 0.999))
    damp = np.sqrt(1.0 - u0 ** 2) if method == "arcsin" else 1.0
    eps_p1 = max(0.5 * epsilon_cvar * c * damp * g0 / max(span, 1e-9), EPS_FLOOR)
    eps_g, eps_p1 = min(eps_g, epsilon), min(eps_p1, epsilon)

    rg = _estimate(backend, grid, layout, t, eps_g, alpha, shots_per_round, k_max)
    rp = _payoff_estimate(backend, grid, layout, t, c, eps_p1, alpha, shots_per_round, k_max)
    queries += rg.n_oracle_queries + rp.n_oracle_queries
    g_hat, g_lo, g_hi = rg.estimate, rg.ci_lo, rg.ci_hi
    p1_hat, p1_lo, p1_hi = rp.estimate, rp.ci_lo, rp.ci_hi

    cvar_hat = cvar_from_payoff(grid, t, g_hat, p1_hat, c, method)
    corners = [cvar_from_payoff(grid, t, g, p, c, method)
               for g in (g_lo, g_hi) for p in (p1_lo, p1_hi) if g > 0]
    cvar_lo, cvar_hi = (min(corners), max(corners)) if corners else (var_hat, var_hat)

    # what this operator gives with infinite shots: isolates the payoff linearisation bias
    g_exact = float(grid.pmf[t:].sum())
    p1_exact = exact_payoff_probability(grid, t, c)
    cvar_operator_exact = cvar_from_payoff(grid, t, g_exact, p1_exact, c, method)

    return {"var_index": t, "var": var_hat, "tail_prob": g_hat, "tail_prob_ci": [g_lo, g_hi],
            "tail_prob_exact": g_exact, "p1": p1_hat, "p1_ci": [p1_lo, p1_hi], "p1_exact": p1_exact,
            "cvar": cvar_hat, "cvar_ci": [cvar_lo, cvar_hi], "cvar_operator_exact": cvar_operator_exact,
            "n_oracle_queries": queries, "n_bisection_steps": len(trace), "bisection": trace,
            "coarse": coarse, "epsilon_g": eps_g, "epsilon_p1": eps_p1,
            "c": c, "method": method, "max_k_payoff": rp.max_k, "max_k_tail": rg.max_k,
            "converged": bool(rg.converged and rp.converged), "n_qubits": layout.n_qubits}
