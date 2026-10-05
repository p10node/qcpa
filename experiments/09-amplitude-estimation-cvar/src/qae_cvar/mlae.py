"""Maximum Likelihood Amplitude Estimation (MLAE), Suzuki, Uno, Raymond, Tanaka, Onodera & Yamamoto,
"Amplitude estimation without phase estimation", Quantum Inf. Process. 19, 75 (2020),
arXiv:1904.10246.

No phase estimation, no QFT, no ancilla register: run A Q^{k} and measure the objective qubit for a
*fixed* schedule of powers k, then fit theta by maximum likelihood over all rounds jointly.
With h_k successes out of n_k shots at power k,

    L(theta) = prod_k [sin^2((2k+1) theta)]^{h_k} [cos^2((2k+1) theta)]^{n_k - h_k},

and a_hat = sin^2(theta_hat) with theta_hat = argmax_{[0, pi/2]} log L. The exponentially increasing
(LIS) schedule k = 0, 1, 2, 4, 8, 16, ... with a constant number of shots per power gives the
Heisenberg-like 1/N_queries scaling of the estimation error.

The likelihood is strongly multimodal (period pi/(2(2k_max+1)) in theta), so the maximiser is found
by a dense grid scan followed by a bounded Brent refinement inside the winning grid cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar

HALF_PI = np.pi / 2
LIS_SCHEDULE: tuple[int, ...] = (0, 1, 2, 4, 8, 16)


@dataclass
class MLAEResult:
    estimate: float
    theta: float
    n_oracle_queries: int
    n_shots_total: int
    schedule: tuple[int, ...] = ()
    hits: tuple[int, ...] = ()
    shots: tuple[int, ...] = ()
    log_likelihood: float = 0.0
    fisher_sigma: float = float("nan")   # Cramer-Rao standard deviation of a_hat
    rounds: list[dict] = field(default_factory=list)


def neg_log_likelihood(theta, mults: np.ndarray, hits: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """Vectorised over `theta` (scalar or array). Clipped to keep log finite at the grid edges."""
    th = np.atleast_1d(np.asarray(theta, dtype=float))[:, None]
    s2 = np.clip(np.sin(mults[None, :] * th) ** 2, 1e-300, 1.0)
    c2 = np.clip(1.0 - s2, 1e-300, 1.0)
    out = -(hits[None, :] * np.log(s2) + (shots - hits)[None, :] * np.log(c2)).sum(axis=1)
    return out if np.ndim(theta) else float(out[0])


def fisher_sigma(theta: float, mults: np.ndarray, shots: np.ndarray) -> float:
    """Cramer-Rao bound on sd(a_hat): Fisher info for theta is sum_k 4 n_k m_k^2, then delta method."""
    fi = float(np.sum(4.0 * shots * mults ** 2))
    if fi <= 0:
        return float("nan")
    return float(abs(np.sin(2 * theta)) / np.sqrt(fi))


def mlae(sampler, schedule=LIS_SCHEDULE, shots: int | list[int] = 100,
         n_grid: int = 20001) -> MLAEResult:
    schedule = tuple(int(k) for k in schedule)
    shots_arr = np.full(len(schedule), int(shots)) if np.isscalar(shots) else np.asarray(shots, dtype=int)
    q0, s0 = sampler.ledger.queries, sampler.ledger.shots

    hits = np.array([sampler.sample(k, int(n)) for k, n in zip(schedule, shots_arr)], dtype=int)
    mults = np.array([2 * k + 1 for k in schedule], dtype=float)

    grid = np.linspace(0.0, HALF_PI, n_grid)
    nll = neg_log_likelihood(grid, mults, hits, shots_arr)
    i = int(np.argmin(nll))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(neg_log_likelihood, bounds=(lo, hi), method="bounded",
                          args=(mults, hits, shots_arr), options={"xatol": 1e-12})
    theta = float(res.x) if res.fun <= nll[i] else float(grid[i])

    return MLAEResult(
        estimate=float(np.sin(theta) ** 2), theta=theta,
        n_oracle_queries=sampler.ledger.queries - q0,
        n_shots_total=sampler.ledger.shots - s0,
        schedule=schedule, hits=tuple(int(h) for h in hits), shots=tuple(int(n) for n in shots_arr),
        log_likelihood=float(-min(res.fun, nll[i])),
        fisher_sigma=fisher_sigma(theta, mults, shots_arr),
        rounds=[{"k": int(k), "shots": int(n), "hits": int(h)} for k, n, h in zip(schedule, shots_arr, hits)],
    )
