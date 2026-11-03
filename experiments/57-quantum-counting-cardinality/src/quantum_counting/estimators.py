"""Count estimators at an exactly counted budget of predicate evaluations / oracle queries Q.

Quantum (the outcome distributions are the exact closed forms of grover.py, verified against the
qcore circuits; see README section 3):
  * ``qpe_mhat``        -- quantum counting: one QPE readout with t counting qubits,
                           M_hat = N sin^2(pi k / 2^t); Q = 2^t - 1 controlled-G per readout.
                           ``reps > 1`` takes the median of that many readouts (Q = reps (2^t - 1)).
  * ``mlae_batch``      -- maximum-likelihood AE (Suzuki et al. 2020) on Grover powers k with a
                           fixed schedule; each shot costs k + 1 queries (k Grover iterations plus
                           one predicate evaluation to classify the measured row).
  * ``iqae``            -- iterative AE (Grinko et al. 2021), adapted from
                           experiments/09-amplitude-estimation-cvar/src/qae_cvar/iqae.py (copied,
                           not imported) with a vectorised k search and the k + 1 query charge.
Classical:
  * ``sample_with_replacement``    -- Binomial(Q, M/N) * N / Q
  * ``sample_without_replacement`` -- Hypergeometric(N, M, Q) * N / Q (exact at Q = N)
Controls (structure removed, same post-processing):
  * ``random_phase_mhat`` -- k uniform on {0..2^t-1} through M_hat = N sin^2(pi k / 2^t)
  * ``random_mhat``       -- M_hat uniform on [0, N]
  * MLAE fed Binomial(shots, 1/2) hits at every power (``coin_hits``)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import betaincinv

from .grover import grover_theta, mhat_from_k, qpe_distribution

HALF_PI = math.pi / 2


# ----------------------------------------------------------------------------- QPE
def qpe_queries(t: int, reps: int = 1) -> int:
    return reps * (2 ** t - 1)


def qpe_mhat(rng: np.random.Generator, t: int, M: int, N: int, size: int, reps: int = 1) -> np.ndarray:
    p = qpe_distribution(t, M, N)
    k = rng.choice(2 ** t, size=(size, reps), p=p)
    est = mhat_from_k(k, t, N)
    return np.median(est, axis=1)


def random_phase_mhat(rng: np.random.Generator, t: int, N: int, size: int, reps: int = 1) -> np.ndarray:
    k = rng.integers(0, 2 ** t, size=(size, reps))
    return np.median(mhat_from_k(k, t, N), axis=1)


def random_mhat(rng: np.random.Generator, N: int, size: int) -> np.ndarray:
    return rng.uniform(0, N, size=size)


# ----------------------------------------------------------------------------- classical sampling
def sample_with_replacement(rng, Q: int, M: int, N: int, size: int) -> np.ndarray:
    return rng.binomial(Q, M / N, size=size) * (N / Q)


def sample_without_replacement(rng, Q: int, M: int, N: int, size: int) -> np.ndarray:
    Q = min(Q, N)
    if M == 0:
        return np.zeros(size)
    if M == N:
        return np.full(size, float(N))
    return rng.hypergeometric(M, N - M, Q, size=size) * (N / Q)


# ----------------------------------------------------------------------------- MLAE (vectorised)
def lis_schedule(j_max: int) -> tuple[int, ...]:
    """k = 0, 1, 2, 4, ..., 2^j_max (Suzuki et al.'s exponentially incremental schedule)."""
    return (0,) + tuple(2 ** j for j in range(j_max + 1))


def schedule_queries(schedule, shots: int) -> int:
    return int(sum(shots * (k + 1) for k in schedule))


def grover_hits(rng, schedule, shots: int, M: int, N: int, size: int) -> np.ndarray:
    th = grover_theta(M, N)
    p = np.sin((2 * np.asarray(schedule) + 1) * th) ** 2
    return rng.binomial(shots, p[None, :], size=(size, len(schedule)))


def coin_hits(rng, schedule, shots: int, size: int) -> np.ndarray:
    return rng.binomial(shots, 0.5, size=(size, len(schedule)))


def _nll(theta: np.ndarray, mults: np.ndarray, hits: np.ndarray, shots: int) -> np.ndarray:
    """theta (R, G); mults (L,); hits (R, L) -> (R, G) negative log-likelihood."""
    s2 = np.sin(theta[..., None] * mults[None, None, :]) ** 2
    s2 = np.clip(s2, 1e-300, 1.0)
    c2 = np.clip(1.0 - s2, 1e-300, 1.0)
    h = hits[:, None, :]
    return -(h * np.log(s2) + (shots - h) * np.log(c2)).sum(axis=2)


def _local_minima_topk(grid: np.ndarray, f: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the K lowest local minima of f over grid (edges count), parabolically refined
    positions. grid, f: (R, G). Returns (theta (R, K), fval (R, K)); rows with fewer minima repeat
    their best one."""
    R, G = f.shape
    left = np.concatenate([np.full((R, 1), np.inf), f[:, :-1]], axis=1)
    right = np.concatenate([f[:, 1:], np.full((R, 1), np.inf)], axis=1)
    is_min = (f <= left) & (f <= right)
    fm = np.where(is_min, f, np.inf)
    order = np.argsort(fm, axis=1)[:, :K]
    r = np.arange(R)[:, None]
    fv = fm[r, order]
    best = order[:, :1]
    order = np.where(np.isfinite(fv), order, best)
    fv = np.where(np.isfinite(fv), fv, fm[r, best])
    ii = np.clip(order, 1, G - 2)
    f_m, f_0, f_p = f[r, ii - 1], f[r, ii], f[r, ii + 1]
    g_m, g_0, g_p = grid[r, ii - 1], grid[r, ii], grid[r, ii + 1]
    den = f_m - 2 * f_0 + f_p
    h = (g_p - g_m) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den > 0, 0.5 * h * (f_m - f_p) / den, 0.0)
    th = np.where(order == ii, g_0 + np.clip(off, -h, h), grid[r, order])
    return th, fv


def mlae_batch(hits: np.ndarray, schedule, shots: int, n_grid0: int = 4096, n_zoom: int = 201,
               width_sigmas: float = 8.0, coarse_mult: int = 9, beam: int = 3) -> np.ndarray:
    """MLE of theta = arcsin sqrt(M/N) for R independent records at once.

    A single global grid would need ~10^5 points at k = 4096 (the likelihood has period
    pi/(2k+1)), so the maximum is tracked by a beam search: stage 0 scans [0, pi/2] with the powers
    2k + 1 <= coarse_mult and keeps the ``beam`` best local maxima; each further power re-searches a
    window of +-max(width_sigmas Fisher sigma, one period of the new term) around every candidate and
    keeps the ``beam`` best. Agreement with a 2 x 10^5-point global grid is checked in the tests."""
    schedule = np.asarray(schedule)
    mults = 2.0 * schedule + 1.0
    R, L = hits.shape
    L0 = max(1, int(np.sum(mults <= coarse_mult)))
    grid = np.broadcast_to(np.linspace(0.0, HALF_PI, n_grid0), (R, n_grid0))
    cand, _ = _local_minima_topk(grid, _nll(grid, mults[:L0], hits[:, :L0], shots), beam)
    offs = np.linspace(-1.0, 1.0, n_zoom)

    def stage(cand: np.ndarray, j_sigma: int, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
        sigma = 1.0 / (2.0 * math.sqrt(shots * float(np.sum(mults[:j_sigma] ** 2))))
        w = max(width_sigmas * sigma, math.pi / mults[n_terms - 1])
        K = cand.shape[1]
        g = np.clip(cand[:, :, None] + w * offs[None, None, :], 0.0, HALF_PI)       # (R, K, G)
        f = _nll(g.reshape(R, -1), mults[:n_terms], hits[:, :n_terms], shots).reshape(R, K, -1)
        th, fv = _local_minima_topk(g.reshape(R * K, -1), f.reshape(R * K, -1), 1)
        th, fv = th.reshape(R, K), fv.reshape(R, K)
        order = np.argsort(fv, axis=1)
        r = np.arange(R)[:, None]
        return th[r, order], fv[r, order]

    for j in range(L0, L):
        cand, _ = stage(cand, j, j + 1)
    cand, _ = stage(cand, L, L)
    return np.clip(cand[:, 0], 0.0, HALF_PI)


def mlae_fisher_sigma_a(theta: float, schedule, shots: int) -> float:
    mults = 2.0 * np.asarray(schedule) + 1.0
    return abs(math.sin(2 * theta)) / (2.0 * math.sqrt(shots * float(np.sum(mults ** 2))))


# ----------------------------------------------------------------------------- IQAE
def clopper_pearson(h: int, n: int, alpha: float) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if h == 0 else float(betaincinv(h, n - h + 1, alpha / 2))
    hi = 1.0 if h == n else float(betaincinv(h + 1, n - h, 1 - alpha / 2))
    return lo, hi


def _branch(x: float) -> int:
    return int(math.floor(x / HALF_PI + 1e-12))


def find_next_k(k_prev: int, theta_l: float, theta_u: float, k_max: int) -> int:
    """Largest k in [k_prev, k_max] with [(2k+1) theta_l, (2k+1) theta_u] inside one monotone
    branch of sin^2 (vectorised version of exp09's loop)."""
    width = theta_u - theta_l
    k_hi = k_max if width <= 0 else min(k_max, int(math.floor((HALF_PI / width - 1) / 2)))
    if k_hi <= k_prev:
        return k_prev
    ks = np.arange(k_prev + 1, k_hi + 1)
    m = 2 * ks + 1
    j = np.floor(m * theta_l / HALF_PI + 1e-12)
    ok = m * theta_u <= (j + 1) * HALF_PI + 1e-12
    return int(ks[ok][-1]) if ok.any() else k_prev


def _invert(p: float, branch: int, mult: int) -> float:
    principal = math.asin(math.sqrt(min(max(p, 0.0), 1.0)))
    x = branch * HALF_PI + (principal if branch % 2 == 0 else HALF_PI - principal)
    return x / mult


@dataclass
class IQAEResult:
    a_hat: float
    ci_lo: float
    ci_hi: float
    queries: int
    max_k: int
    n_rounds: int
    converged: bool


def iqae(rng: np.random.Generator, M: int, N: int, epsilon: float, alpha: float = 0.05,
         shots_per_round: int = 64, k_max: int = 2 ** 15, max_rounds: int | None = None) -> IQAEResult:
    """IQAE with Clopper-Pearson rounds (exp09's deviations from arXiv:1912.05559: CP instead of
    Chernoff-Hoeffding, greedy largest admissible k). Shots are drawn from the exact
    P(good | k) = sin^2((2k+1) theta); every shot costs k + 1 predicate queries."""
    th_true = grover_theta(M, N)
    if max_rounds is None:
        max_rounds = int(math.ceil(math.log2(math.pi / (4 * max(epsilon, 1e-9))))) + 12
    alpha_i = alpha / max_rounds
    theta_l, theta_u = 0.0, HALF_PI
    k, n_acc, h_acc, queries, max_k = 0, 0, 0, 0, 0
    converged = False
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        k_new = find_next_k(k, theta_l, theta_u, k_max)
        if k_new != k:
            k, n_acc, h_acc = k_new, 0, 0
        mult = 2 * k + 1
        max_k = max(max_k, k)
        h_acc += int(rng.binomial(shots_per_round, math.sin(mult * th_true) ** 2))
        n_acc += shots_per_round
        queries += shots_per_round * (k + 1)
        br = _branch(mult * theta_l)
        p_lo, p_hi = clopper_pearson(h_acc, n_acc, alpha_i)
        ta, tb = _invert(p_lo, br, mult), _invert(p_hi, br, mult)
        lo_new, hi_new = min(ta, tb), max(ta, tb)
        nl, nu = max(theta_l, lo_new), min(theta_u, hi_new)
        if nl > nu:
            nl, nu = lo_new, hi_new
        theta_l, theta_u = nl, nu
        if (math.sin(theta_u) ** 2 - math.sin(theta_l) ** 2) / 2 <= epsilon:
            converged = True
            break
    a_l, a_u = math.sin(theta_l) ** 2, math.sin(theta_u) ** 2
    return IQAEResult((a_l + a_u) / 2, a_l, a_u, queries, max_k, rounds, converged)


# ----------------------------------------------------------------------------- metrics
def rel_errors(mhat: np.ndarray, M: int) -> np.ndarray:
    return np.abs(np.asarray(mhat, dtype=float) - M) / M


def boot_stats(x: np.ndarray, rng: np.random.Generator, n_boot: int = 1000, alpha: float = 0.05) -> dict:
    """Median and RMS of x with vectorised percentile-bootstrap CIs (resampling repetitions)."""
    x = np.asarray(x, dtype=float)
    R = len(x)
    idx = rng.integers(0, R, size=(n_boot, R))
    xb = x[idx]
    med_b = np.median(xb, axis=1)
    rms_b = np.sqrt(np.mean(xb ** 2, axis=1))
    q = [alpha / 2, 1 - alpha / 2]
    return {
        "median": float(np.median(x)), "median_ci": [float(v) for v in np.quantile(med_b, q)],
        "rms": float(np.sqrt(np.mean(x ** 2))), "rms_ci": [float(v) for v in np.quantile(rms_b, q)],
        "p90": float(np.quantile(x, 0.9)),
    }


def fit_slope(Q, err) -> dict:
    Q = np.asarray(Q, dtype=float)
    err = np.asarray(err, dtype=float)
    ok = (Q > 0) & (err > 0)
    if ok.sum() < 3:
        return {"slope": float("nan"), "r2": float("nan"), "n_points": int(ok.sum())}
    x, y = np.log(Q[ok]), np.log(err[ok])
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - yhat) ** 2) / sst if sst > 0 else float("nan")
    return {"slope": float(coef[0]), "intercept": float(coef[1]), "r2": float(r2), "n_points": int(ok.sum())}
