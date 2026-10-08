"""Statistics: Wilson intervals, logical error per round, Λ with profile-likelihood intervals.

Memory model per distance d (Google Quantum AI, Nature 614, 676 (2023) / Nature 638, 920 (2025) convention):
    1 − 2 LER(R) = A_d (1 − 2 ε_d)^R,    ε_d = logical error per round, A_d ∈ [A_MIN, 1] = state preparation + final
                                          readout fidelity (the boundary rounds)
fitted by binomial maximum likelihood over the rounds measured at that d. The profile log-likelihood P_d(ε) (A_d
maximised out) is tabulated on a log-ε grid; everything else is built from those curves:
  * ε_d and its 95 % interval: {ε : 2 (max P_d − P_d(ε)) ≤ 3.841}
  * Λ_{d→d+2} = ε_d / ε_{d+2}: profile over ε_{d+2} of P_d(Λ ε) + P_{d+2}(ε)
  * global Λ: log ε_d = a − (d − d_0) ln(Λ) / 2, profile over a.
Zero-failure points are handled (P_d is then monotone and the interval is one-sided); an interval that touches the
grid edge is reported as a bound.
"""
from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054
CHI95 = 3.841458820694124
A_MIN = 0.5
EPS_GRID = np.geomspace(1e-14, 0.4999, 2600)          # ≈ 1.2 % steps
A_GRID = np.linspace(A_MIN, 1.0, 401)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, 0.0 if k == 0 else max(0.0, c - h), 1.0 if k == n else min(1.0, c + h)


def rate(k: int, n: int) -> dict:
    p, lo, hi = wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": p, "ci": [lo, hi]}


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> dict:
    """p1 − p2 with Newcombe's hybrid score 95 % interval (method 10)."""
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {"diff": d, "ci": [lo, hi], "significant": bool(lo > 0 or hi < 0)}


def eps_from_ler(ler: float, rounds: int) -> float:
    """Per-round error that compounds to `ler` over `rounds` rounds: (1 − (1 − 2 LER)^{1/R}) / 2."""
    x = 1 - 2 * min(max(ler, 0.0), 0.5)
    return (1 - x ** (1 / rounds)) / 2 if x > 0 else 0.5


def eps_interval(k: int, n: int, rounds: int) -> dict:
    p, lo, hi = wilson(k, n)
    return {"eps": eps_from_ler(p, rounds), "ci": [eps_from_ler(lo, rounds), eps_from_ler(hi, rounds)]}


# ----------------------------------------------------------------------------------------------- per-d profile
def profile_eps(Rs, ks, ns, fit_A: bool = True) -> np.ndarray:
    """P_d(ε) on EPS_GRID: binomial log-likelihood of the (R, k, n) points maximised over A (or A = 1)."""
    Rs, ks, ns = (np.asarray(x, float) for x in (Rs, ks, ns))
    As = A_GRID if fit_A else np.array([1.0])
    base = (1 - 2 * EPS_GRID)[None, :, None] ** Rs[None, None, :]          # (1, E, J)
    q = 0.5 * (1 - As[:, None, None] * base)                               # (A, E, J)
    q = np.clip(q, 1e-15, 1 - 1e-15)
    ll = (ks * np.log(q) + (ns - ks) * np.log1p(-q)).sum(-1)               # (A, E)
    return ll.max(0)


def _interval(grid, prof):
    i = int(np.argmax(prof))
    inside = grid[2 * (prof[i] - prof) <= CHI95]
    lo, hi = float(inside.min()), float(inside.max())
    return float(grid[i]), lo, hi, bool(lo <= grid[0] * (1 + 1e-9)), bool(hi >= grid[-1] * (1 - 1e-9))


def fit_eps(Rs, ks, ns, fit_A: bool = True) -> dict:
    prof = profile_eps(Rs, ks, ns, fit_A)
    e, lo, hi, lo_edge, hi_edge = _interval(EPS_GRID, prof)
    out = {"eps": e, "ci": [lo, hi], "upper_bound_only": bool(sum(ks) == 0 or lo_edge), "fit_A": fit_A}
    if fit_A:      # A at the optimum
        Rs_, ks_, ns_ = (np.asarray(x, float) for x in (Rs, ks, ns))
        q = 0.5 * (1 - A_GRID[:, None] * (1 - 2 * e) ** Rs_[None, :])
        q = np.clip(q, 1e-15, 1 - 1e-15)
        ll = (ks_ * np.log(q) + (ns_ - ks_) * np.log1p(-q)).sum(-1)
        out["A"] = float(A_GRID[int(np.argmax(ll))])
    return out


def _interp_prof(prof, log_eps):
    """P_d at arbitrary log ε: below the grid the edge value (P is flat there for zero failures and already very low
    otherwise), above ε = ½ impossible."""
    lg = np.log(EPS_GRID)
    out = np.interp(log_eps, lg, prof)               # np.interp clamps to the edge values outside the grid
    return np.where(log_eps > lg[-1], -np.inf, out)


def lambda_pair(prof_d: np.ndarray, prof_d2: np.ndarray, gap: int = 2) -> dict:
    """Λ = (ε_d / ε_{d+gap})^{2/gap} (suppression per two units of distance) with its profile-likelihood 95 % interval
    (profile over ε_{d+gap} of P_d(r ε) + P_{d+gap}(ε), r = ε_d / ε_{d+gap}; the interval is mapped through r^{2/gap})."""
    r = np.geomspace(0.05 ** (gap / 2), 2000 ** (gap / 2), 1200)
    lg = np.log(EPS_GRID)
    P = np.array([np.max(_interp_prof(prof_d, lg + math.log(x)) + prof_d2) for x in r])
    v, lo, hi, lo_edge, hi_edge = _interval(r, P)
    e = 2 / gap
    return {"lambda": v ** e, "ci": [lo ** e, hi ** e], "ci_hits_grid_edge": [lo_edge, hi_edge], "gap": gap}


def lambda_global(ds, profs) -> dict | None:
    """log ε_d = a − (d − d0) ln Λ / 2 fitted over every d; profile-likelihood interval on Λ."""
    if len(ds) < 2:
        return None
    ds = np.asarray(ds, float)
    d0 = ds.min()
    lam = np.geomspace(0.05, 2000, 1400)
    a_grid = np.log(EPS_GRID[::2])
    P = []
    for L in lam:
        tot = np.zeros_like(a_grid)
        for d, pr in zip(ds, profs):
            tot = tot + _interp_prof(pr, a_grid - (d - d0) * math.log(L) / 2)
        P.append(np.max(tot))
    P = np.array(P)
    v, lo, hi, lo_edge, hi_edge = _interval(lam, P)
    # goodness of fit of "log ε linear in d" against a free ε per d (likelihood-ratio deviance, dof = n_d − 2)
    dev = float(2 * (sum(float(np.max(pr)) for pr in profs) - float(np.max(P))))
    dof = len(ds) - 2
    from scipy.stats import chi2 as _chi2
    gof = {"deviance": dev, "dof": dof, "p_value": float(_chi2.sf(dev, dof)) if dof > 0 else None}
    verdict = ("below threshold (Λ > 1 at 95 %)" if lo > 1 else "above threshold (Λ < 1 at 95 %)" if hi < 1
               else "inconclusive (Λ interval contains 1)")
    if gof["p_value"] is not None and gof["p_value"] < 0.01:
        verdict += "; log-linear model rejected (p < 0.01): Λ is not constant over d"
    text = (f"Λ ≥ {lo:.3g} (95 %; unbounded above: too few failures at large d)" if hi_edge
            else f"Λ = {v:.3g} [{lo:.3g}, {hi:.3g}]")
    return {"lambda": v, "ci": [lo, hi], "ci_hits_grid_edge": [lo_edge, hi_edge], "ds": [int(x) for x in ds],
            "verdict": verdict, "fit": gof, "text": text}


def ler_from_eps(eps: float, rounds: int, A: float = 1.0) -> float:
    return 0.5 * (1 - A * (1 - 2 * eps) ** rounds)
