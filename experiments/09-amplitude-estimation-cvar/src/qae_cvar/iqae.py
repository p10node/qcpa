"""Iterative Quantum Amplitude Estimation (IQAE) on top of the qcore IR and the local Grover
operator (oracle.py), following Grinko, Gacon, Zoufal & Woerner, arXiv:1912.05559.

The algorithm keeps a confidence interval [theta_l, theta_u] for theta = arcsin(sqrt(a)). In each
round it picks the largest Grover power k such that the *scaled* interval
[(2k+1) theta_l, (2k+1) theta_u] still fits inside a single monotone branch [j pi/2, (j+1) pi/2] of
sin^2, measures 100 shots of A Q^k, turns the measured frequency into a Clopper-Pearson interval
for p = sin^2((2k+1) theta), and pulls it back through the (invertible on that branch) map. k grows
geometrically, so O(log 1/eps) rounds and O(1/eps) oracle queries suffice -- versus Monte Carlo's
O(1/eps^2).

Deviations from the paper (honest, also in the README):
  * Clopper-Pearson intervals per round instead of the paper's Chernoff-Hoeffding bound (tighter,
    exact coverage for a binomial; the union bound over rounds is unchanged).
  * a greedy largest-valid-k rule instead of the paper's optimality-proven K_i search. Both respect
    the same branch-containment invariant, which is what makes the interval pull-back exact.
  * a hard cap k <= k_max (64 here) so that simulated circuit depth stays bounded.

Two point estimates are returned from the *same* measurement record (so bias can be compared at
identical query cost):
  * ``estimate``          -- midpoint of [a_l, a_u], the estimator of the original paper. At small a
    the interval is truncated at 0, which biases the midpoint upwards (arXiv:2311.16560).
  * ``estimate_corrected`` -- the last round's Bernoulli parameter replaced by its Bayesian posterior
    mean under the Jeffreys prior Beta(1/2, 1/2), p_hat = (h + 1/2)/(n + 1), pulled back through the
    same branch map. Jeffreys is the reference non-informative prior for a Bernoulli parameter; its
    posterior mean never collapses onto the boundary when h = 0 or h = n, which is exactly the regime
    that produces the small-amplitude bias. (Equivalent in spirit to the "plus-four"/Agresti-Coull
    adjustment, and to the Bayesian IQAE variants of arXiv:2507.23074.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta as beta_dist

HALF_PI = np.pi / 2


def clopper_pearson(h: int, n: int, alpha: float) -> tuple[float, float]:
    """Exact (conservative) two-sided 1-alpha binomial confidence interval."""
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if h == 0 else float(beta_dist.ppf(alpha / 2, h, n - h + 1))
    hi = 1.0 if h == n else float(beta_dist.ppf(1 - alpha / 2, h + 1, n - h))
    return lo, hi


def jeffreys_mean(h: int, n: int) -> float:
    """Posterior mean of a Bernoulli parameter under the Jeffreys prior Beta(1/2, 1/2)."""
    return (h + 0.5) / (n + 1.0)


def branch_index(x: float) -> int:
    return int(np.floor(x / HALF_PI + 1e-12))


def _k_is_valid(k: int, theta_l: float, theta_u: float) -> bool:
    """True iff [(2k+1) theta_l, (2k+1) theta_u] lies inside one monotone branch of sin^2."""
    mult = 2 * k + 1
    j = branch_index(mult * theta_l)
    return mult * theta_u <= (j + 1) * HALF_PI + 1e-12


def find_next_k(k_prev: int, theta_l: float, theta_u: float, k_max: int) -> int:
    """Largest k in [k_prev, k_max] whose scaled interval stays on one branch (k_prev always is)."""
    width = theta_u - theta_l
    k_hi = k_max if width <= 0 else min(k_max, int(np.floor((HALF_PI / width - 1) / 2)))
    for k in range(max(k_hi, k_prev), k_prev, -1):
        if _k_is_valid(k, theta_l, theta_u):
            return k
    return k_prev


def _invert(p: float, branch: int, mult: int) -> float:
    """theta such that sin^2((2k+1) theta) = p, on the given branch."""
    principal = float(np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0))))
    x = branch * HALF_PI + (principal if branch % 2 == 0 else HALF_PI - principal)
    return x / mult


@dataclass
class IQAEResult:
    estimate: float                 # interval midpoint (uncorrected, arXiv:1912.05559)
    estimate_corrected: float       # Jeffreys posterior mean on the last round's Bernoulli
    ci_lo: float
    ci_hi: float
    theta_lo: float
    theta_hi: float
    n_oracle_queries: int
    n_shots_total: int
    n_rounds: int
    max_k: int
    converged: bool
    rounds: list[dict] = field(default_factory=list)

    @property
    def half_width(self) -> float:
        return (self.ci_hi - self.ci_lo) / 2


def round_budget(epsilon: float) -> int:
    """Union-bound budget: enough rounds for k to reach ~1/(4 eps), plus slack for capped k."""
    return int(np.ceil(np.log2(np.pi / (4 * max(epsilon, 1e-6))))) + 12


def iqae(sampler, epsilon: float, alpha: float = 0.05, shots_per_round: int = 100,
         max_rounds: int | None = None, k_max: int | None = None) -> IQAEResult:
    k_max = sampler.k_max if k_max is None else k_max
    max_rounds = round_budget(epsilon) if max_rounds is None else max_rounds
    alpha_i = alpha / max_rounds

    theta_l, theta_u = 0.0, HALF_PI
    k, n_acc, h_acc = 0, 0, 0
    rounds: list[dict] = []
    q0, s0 = sampler.ledger.queries, sampler.ledger.shots
    max_k_used = 0
    converged = False
    corrected = float("nan")

    for _ in range(max_rounds):
        k_new = find_next_k(k, theta_l, theta_u, k_max)
        if k_new != k:                     # new power -> restart the shot accumulator
            k, n_acc, h_acc = k_new, 0, 0
        mult = 2 * k + 1
        max_k_used = max(max_k_used, k)
        # shots at a fixed k accumulate (Algorithm 1 of arXiv:1912.05559): the interval at that k
        # then shrinks like 1/sqrt(N_acc), which is what eventually unlocks a larger k.
        h_acc += sampler.sample(k, shots_per_round)
        n_acc += shots_per_round

        branch = branch_index(mult * theta_l)
        p_lo, p_hi = clopper_pearson(h_acc, n_acc, alpha_i)
        t_a, t_b = _invert(p_lo, branch, mult), _invert(p_hi, branch, mult)
        lo_new, hi_new = (t_a, t_b) if t_a <= t_b else (t_b, t_a)

        new_l, new_u = max(theta_l, lo_new), min(theta_u, hi_new)
        if new_l > new_u:      # statistical miss (prob <= alpha by the union bound): trust the round
            new_l, new_u = lo_new, hi_new
        theta_l, theta_u = new_l, new_u
        corrected = _invert(jeffreys_mean(h_acc, n_acc), branch, mult)

        rounds.append({"k": k, "shots": n_acc, "hits": h_acc, "theta_l": theta_l, "theta_u": theta_u})
        a_l, a_u = float(np.sin(theta_l) ** 2), float(np.sin(theta_u) ** 2)
        if (a_u - a_l) / 2 <= epsilon:
            converged = True
            break

    a_l, a_u = float(np.sin(theta_l) ** 2), float(np.sin(theta_u) ** 2)
    return IQAEResult(
        estimate=(a_l + a_u) / 2,
        estimate_corrected=float(np.sin(corrected) ** 2),
        ci_lo=a_l, ci_hi=a_u, theta_lo=theta_l, theta_hi=theta_u,
        n_oracle_queries=sampler.ledger.queries - q0,
        n_shots_total=sampler.ledger.shots - s0,
        n_rounds=len(rounds), max_k=max_k_used, converged=converged, rounds=rounds,
    )
