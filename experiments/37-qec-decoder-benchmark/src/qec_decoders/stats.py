"""Wilson intervals and threshold-crossing estimates."""
from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 0.0, 1.0
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else min(ph, max(0.0, centre - half))
    hi = 1.0 if k == n else max(ph, min(1.0, centre + half))
    return ph, lo, hi


def crossing_point(p, ler_small, ler_large):
    """Crossing of the LER(p) curves of a smaller and a larger code, by linear interpolation in
    log-log space between the adjacent grid points where log(LER_large / LER_small) changes sign
    from < 0 (larger code better: below threshold) to >= 0. Points with a zero LER are dropped.

    Returns (p_cross or None, (p_lo, p_hi) bracket or None, note)."""
    p = np.asarray(p, float)
    a = np.asarray(ler_small, float)
    b = np.asarray(ler_large, float)
    ok = (a > 0) & (b > 0)
    p, a, b = p[ok], a[ok], b[ok]
    if p.size < 2:
        return None, None, "fewer than 2 grid points with non-zero LER for both codes"
    diff = np.log(b) - np.log(a)
    for i in range(p.size - 1):
        if diff[i] < 0 <= diff[i + 1]:
            lp0, lp1 = math.log(p[i]), math.log(p[i + 1])
            t = -diff[i] / (diff[i + 1] - diff[i])
            return float(math.exp(lp0 + t * (lp1 - lp0))), (float(p[i]), float(p[i + 1])), "crossing on grid"
    if np.all(diff < 0):
        return None, None, f"larger code better on the whole grid: threshold > {p[-1]:g} (or not reached)"
    if np.all(diff >= 0):
        return None, None, f"larger code worse on the whole grid: threshold < {p[0]:g} (or none)"
    return None, None, "no single below->above sign change (non-monotone curves)"


def crossing_bootstrap(p, k_small, n_small, k_large, n_large, reps: int = 2000, seed: int = 0):
    """Parametric bootstrap of the crossing: failures redrawn ~ Binomial(n, k/n) per grid point."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    ks, ns = np.asarray(k_small), np.asarray(n_small)
    kl, nl = np.asarray(k_large), np.asarray(n_large)
    vals = []
    for _ in range(reps):
        a = rng.binomial(ns, np.where(ns > 0, ks / np.maximum(ns, 1), 0)) / np.maximum(ns, 1)
        b = rng.binomial(nl, np.where(nl > 0, kl / np.maximum(nl, 1), 0)) / np.maximum(nl, 1)
        x, _, _ = crossing_point(p, a, b)
        if x is not None:
            vals.append(x)
    if not vals:
        return {"frac_with_crossing": 0.0, "ci_lo": None, "ci_hi": None}
    return {"frac_with_crossing": len(vals) / reps, "ci_lo": float(np.quantile(vals, 0.025)),
            "ci_hi": float(np.quantile(vals, 0.975))}
