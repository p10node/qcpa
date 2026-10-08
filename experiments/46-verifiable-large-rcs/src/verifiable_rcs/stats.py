"""Estimators, decay fits and the per-cycle -> chip-scale extrapolation.

`fit_exp` is experiment 36's fit (scripts/hardware_run_ibm.py there: weighted least squares of ln y = ln A + x ln f
on the points with y > 2 SE, covariance inflated by the reduced chi^2), copied so both experiments fit f the same way.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

Z95 = float(norm.ppf(0.975))


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def fit_exp(x, y, se, min_points: int = 2) -> dict | None:
    """Weighted LSQ of ln y = ln A + x ln f (σ_ln = se / y) on points with y > 2 se (experiment 36's fit_exp; here
    two points are allowed, then the covariance is the propagated SE only and chi2_red is None)."""
    x, y, se = (np.asarray(v, dtype=float) for v in (x, y, se))
    ok = (y > 0) & (y > 2 * se) & (se > 0)
    if ok.sum() < min_points or len(set(x[ok])) < 2:
        return None
    xx, yy, w = x[ok], np.log(y[ok]), (y[ok] / se[ok]) ** 2
    A_ = np.stack([np.ones_like(xx), xx], axis=1)
    M = A_.T @ (w[:, None] * A_)
    beta = np.linalg.solve(M, A_.T @ (w * yy))
    dof = len(xx) - 2
    chi2 = float(np.sum(w * (yy - A_ @ beta) ** 2))
    cov = np.linalg.inv(M) * (max(1.0, chi2 / dof) if dof > 0 else 1.0)
    A, f = math.exp(beta[0]), math.exp(beta[1])
    return {"A": A, "A_se": A * math.sqrt(cov[0, 0]), "f": f, "f_se": f * math.sqrt(cov[1, 1]),
            "error_per_cycle": 1 - f, "chi2_red": chi2 / dof if dof > 0 else None,
            "x_used": sorted({float(v) for v in xx}), "n_points": int(ok.sum()), "cov_lnA_lnf": cov.tolist()}


def eps_lumped(f: float, cz_per_cycle: float) -> float:
    """Error per CZ with the cycle's single-qubit gates lumped onto its CZs: 1 - f^(1/c) (experiment 36's 4.0e-3)."""
    return 1 - f ** (1 / cz_per_cycle)


def eps_net(f: float, cz_per_cycle: float, n_1q_per_cycle: float, e1q: float) -> float:
    """Error per CZ after dividing out the calibrated single-qubit error: 1 - (f / (1-e1q)^n1q)^(1/c)."""
    return 1 - (f / (1 - e1q) ** n_1q_per_cycle) ** (1 / cz_per_cycle)


def weighted_mean(v, se) -> tuple[float, float, float | None]:
    v, se = np.asarray(v, float), np.asarray(se, float)
    w = 1 / se ** 2
    m = float(np.sum(w * v) / np.sum(w))
    s = float(math.sqrt(1 / np.sum(w)))
    chi2 = float(np.sum(w * (v - m) ** 2))
    dof = len(v) - 1
    if dof > 0 and chi2 / dof > 1:
        s *= math.sqrt(chi2 / dof)
    return m, s, (chi2 / dof if dof > 0 else None)


def weighted_line(x, v, se) -> dict | None:
    x, v, se = (np.asarray(a, float) for a in (x, v, se))
    if len(set(x)) < 2:
        return None
    w = 1 / se ** 2
    A_ = np.stack([np.ones_like(x), x], axis=1)
    M = A_.T @ (w[:, None] * A_)
    beta = np.linalg.solve(M, A_.T @ (w * v))
    dof = len(x) - 2
    chi2 = float(np.sum(w * (v - A_ @ beta) ** 2))
    cov = np.linalg.inv(M) * (max(1.0, chi2 / dof) if dof > 0 else 1.0)
    return {"a": float(beta[0]), "b": float(beta[1]), "cov": cov.tolist(), "chi2_red": chi2 / dof if dof > 0 else None}


def extrapolate_chip(points: list[dict], c_chip: float, n_chip: int, depth: int = 8, rng_seed: int = 0,
                     n_mc: int = 20000) -> dict | None:
    """points: [{n, eps, eps_se}] (lumped error per CZ at measured sizes). Two models for ε(n):
    constant (weighted mean) and linear in n; F(chip, depth) = (1 - ε(n_chip))^(c_chip · depth) (gate-level circuit
    fidelity of the full chip-scale circuit, no readout), 95 % interval by Monte Carlo over the fit uncertainty."""
    pts = [p for p in points if p.get("eps") is not None and p.get("eps_se") and np.isfinite(p["eps"])]
    if not pts:
        return None
    rng = np.random.default_rng(rng_seed)
    n = np.array([p["n"] for p in pts], float)
    e = np.array([p["eps"] for p in pts], float)
    s = np.array([p["eps_se"] for p in pts], float)
    out = {"n_points": len(pts), "sizes": n.tolist(), "c_chip": c_chip, "n_chip": n_chip, "depth": depth}
    m, ms, chi = weighted_mean(e, s)
    draws = rng.normal(m, ms, n_mc)
    F = np.clip(1 - draws, 0, 1) ** (c_chip * depth)
    out["constant"] = {"eps": m, "eps_se": ms, "chi2_red": chi, "F": float(min(1.0, max(0.0, 1 - m)) ** (c_chip * depth)),
                       "F_ci95": [float(np.quantile(F, 0.025)), float(np.quantile(F, 0.975))],
                       "f_cycle": float((1 - m) ** c_chip)}
    lin = weighted_line(n, e, s) if len(set(n.tolist())) >= 3 else None      # a line through 2 points is not a test
    if lin is not None:
        cov = np.array(lin["cov"])
        mu = lin["a"] + lin["b"] * n_chip
        g = np.array([1.0, n_chip])
        sd = float(math.sqrt(max(0.0, g @ cov @ g)))
        d2 = rng.normal(mu, sd, n_mc)
        F2 = np.clip(1 - d2, 0, 1) ** (c_chip * depth)
        out["linear_in_n"] = {"eps_at_chip": float(mu), "eps_se": sd, "slope_per_qubit": lin["b"],
                              "chi2_red": lin["chi2_red"], "F": float(min(1.0, max(0.0, 1 - mu)) ** (c_chip * depth)),
                              "F_ci95": [float(np.quantile(F2, 0.025)), float(np.quantile(F2, 0.975))]}
    return out
