"""Crossing points and bootstrap aggregation."""
from __future__ import annotations
import math
import numpy as np
from qcore.stats import bootstrap_ci


def crossing(p1_grid, arm, ref, rtol: float = 1e-9) -> dict:
    """Smallest noise level at which arm <= ref (equality within rtol counts: at p2 = 1 every circuit output is exactly
    uniform up to rounding). p1_grid ascending (may start at 0). Interpolates the sign change of (arm - ref):
    linearly in p1 on the [0, first>0] segment, linearly in log10(p1) otherwise."""
    p = np.asarray(p1_grid, float); ref = np.broadcast_to(np.asarray(ref, float), p.shape)
    d = np.asarray(arm, float) - ref
    d = np.where(np.abs(d) <= rtol * np.maximum(1.0, np.abs(ref)), 0.0, d)
    if d[0] <= 0:
        return {"status": "below_at_p1_min", "p1_lo": None, "p1_hi": float(p[0]), "p1_est": float(p[0])}
    for i in range(1, len(p)):
        if d[i] <= 0:
            lo, hi, d0, d1 = p[i - 1], p[i], d[i - 1], d[i]
            f = d0 / (d0 - d1)
            est = lo + f * (hi - lo) if lo == 0 else 10 ** (math.log10(lo) + f * (math.log10(hi) - math.log10(lo)))
            return {"status": "crosses", "p1_lo": float(lo), "p1_hi": float(hi), "p1_est": float(est)}
    return {"status": "never_in_sweep", "p1_lo": float(p[-1]), "p1_hi": None, "p1_est": None}


def ci(values, seed: int = 0) -> dict:
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    if len(v) == 1:
        return {"mean": v[0], "lo": v[0], "hi": v[0], "n": 1}
    m, lo, hi = bootstrap_ci(v, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(v)}


def geo_median(values):
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


def half_excess_crossing(p1_grid, arm, base) -> dict:
    """Noise level at which the excess over `base` (e.g. uniform P(opt)) has fallen to half its value at the first
    grid point: arm(p1) - base <= (arm(p1_0) - base) / 2. Only defined when the arm starts above `base`."""
    a = np.asarray(arm, float)
    if a[0] <= base:
        return {"status": "not_above_base_at_p1_min", "p1_lo": None, "p1_hi": None, "p1_est": None}
    return crossing(p1_grid, a - base, np.full(len(a), (a[0] - base) / 2))
