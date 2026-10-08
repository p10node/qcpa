"""Small statistics toolbox: Wilson and exact Poisson intervals, vectorised weighted log-linear fits with a parametric
bootstrap, Spearman correlation with a bootstrap interval over units."""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats as st

Z95 = 1.959963984540054


def wilson(k, n, z: float = Z95):
    """Wilson score interval for k successes in n trials (vectorised); returns (lo, hi)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, k / n, np.nan)
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def poisson_ci(k, alpha: float = 0.05):
    """Exact (Garwood) interval for a Poisson mean given k events (vectorised)."""
    k = np.asarray(k, dtype=float)
    lo = np.where(k > 0, st.chi2.ppf(alpha / 2, 2 * k) / 2, 0.0)
    hi = st.chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo, hi


def ratio_ci(observed, expected, alpha: float = 0.05) -> dict:
    """Observed / expected event count with the exact Poisson interval on the observed count (expected treated as
    known) and the one-sided p-values of the independence null (observed ≥ / ≤ expected)."""
    o, e = float(observed), float(expected)
    lo, hi = poisson_ci(o, alpha)
    return {"observed": o, "expected": e, "ratio": o / e if e > 0 else None,
            "ci": [float(lo) / e, float(hi) / e] if e > 0 else None,
            "p_excess": float(st.poisson.sf(o - 1, e)) if e > 0 else None,
            "p_deficit": float(st.poisson.cdf(o, e)) if e > 0 else None}


def wls_loglin(x, y, sy, min_snr: float = 2.0):
    """Row-wise weighted least squares of ln y = a + b x (σ_ln = σ_y / y) over the points with y > min_snr σ_y.
    x: (L,), y, sy: (U, L). Returns a, b, se_b, n_used (U,), NaN where < 2 distinct points survive."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = np.asarray(sy, dtype=float)
    ok = np.isfinite(y) & (y > min_snr * np.maximum(sy, 1e-12)) & (y > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ly = np.where(ok, np.log(np.where(ok, y, 1.0)), 0.0)
        w = np.where(ok, (y / np.maximum(sy, 1e-12)) ** 2, 0.0)
    X = np.broadcast_to(x, y.shape)
    S, Sx, Sy = w.sum(1), (w * X).sum(1), (w * ly).sum(1)
    Sxx, Sxy = (w * X * X).sum(1), (w * X * ly).sum(1)
    den = S * Sxx - Sx ** 2
    n_used = ok.sum(1)
    distinct = np.array([len(set(X[i][ok[i]])) for i in range(len(X))]) if len(X) else np.zeros(0, int)
    good = (distinct >= 2) & (den > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(good, (S * Sxy - Sx * Sy) / den, np.nan)
        a = np.where(good, (Sy - b * Sx) / S, np.nan)
        se_b = np.where(good, np.sqrt(S / den), np.nan)
    return a, b, se_b, n_used


def boot_quantiles(samples: np.ndarray, axis: int = 0, q=(2.5, 97.5)):
    """Percentile interval ignoring NaN replicas. A unit whose replicas are all NaN (a fit that never resolves, e.g. a
    dead qubit) gets a NaN interval silently; the callers list such units (`unresolved_*`)."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        lo, hi = np.nanpercentile(samples, q, axis=axis)
    return lo, hi


def spearman_boot(a, b, n_boot: int = 500, seed: int = 0) -> dict | None:
    """Spearman ρ between two per-unit arrays (pairs with a NaN dropped) with a bootstrap interval over units."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return None
    rho = float(st.spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        i = rng.integers(len(a), size=len(a))
        if np.ptp(a[i]) > 0 and np.ptp(b[i]) > 0:
            reps.append(st.spearmanr(a[i], b[i]).statistic)
    lo, hi = np.percentile(reps, [2.5, 97.5]) if reps else (np.nan, np.nan)
    return {"rho": rho, "ci": [float(lo), float(hi)], "n": int(len(a))}


def median_ratio_boot(num, den, n_boot: int = 500, seed: int = 0) -> dict | None:
    """Median over units of num/den (positive finite pairs only) with a bootstrap interval over units."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(all="ignore"):
        r = num / den
    r = r[np.isfinite(r) & (den > 0)]
    if len(r) < 3:
        return None
    rng = np.random.default_rng(seed)
    reps = np.median(r[rng.integers(len(r), size=(n_boot, len(r)))], axis=1)
    return {"median": float(np.median(r)), "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
            "n": int(len(r)), "frac_above_1": float(np.mean(r > 1))}


def median_boot(v, n_boot: int = 500, seed: int = 0) -> dict | None:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return None
    rng = np.random.default_rng(seed)
    reps = np.median(v[rng.integers(len(v), size=(n_boot, len(v)))], axis=1)
    return {"median": float(np.median(v)), "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
            "n": int(len(v))}


def nan_to_none(x):
    """JSON-safe: NaN/inf -> None, numpy scalars -> python, recursively."""
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nan_to_none(v) for v in x]
    if isinstance(x, np.ndarray):
        return nan_to_none(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x
