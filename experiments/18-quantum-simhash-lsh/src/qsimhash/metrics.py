"""Collision-curve fitting, ANN ground truth, bit balance / correlation diagnostics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from qcore.stats import bootstrap_ci


def collision_curve(theta_bins: np.ndarray, hits: list[np.ndarray]) -> dict:
    """hits[i]: 0/1 array of collision indicators for pairs at theta_bins[i]. Returns per-bin
    mean + 95% bootstrap CI (qcore.stats.bootstrap_ci)."""
    mean, lo, hi = [], [], []
    for h in hits:
        m, l, u = bootstrap_ci(h, seed=0)
        mean.append(m); lo.append(l); hi.append(u)
    return {"theta": list(map(float, theta_bins)), "p_mean": mean, "p_lo": lo, "p_hi": hi}


def local_slope(theta_bins: np.ndarray, p_mean: list[float], theta_max: float = np.pi / 3) -> float:
    """Least-squares slope of p(theta) vs theta/pi restricted to the small-angle bins
    (theta <= theta_max); Charikar's own curve has slope exactly -1 everywhere (it is linear)."""
    theta_bins = np.asarray(theta_bins); p_mean = np.asarray(p_mean)
    mask = theta_bins <= theta_max
    if mask.sum() < 2:
        mask = np.ones_like(theta_bins, dtype=bool)
    x = theta_bins[mask] / np.pi
    y = p_mean[mask]
    A = np.vstack([x, np.ones_like(x)]).T
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(slope)


def true_neighbor_sets(X: np.ndarray, query_idx: np.ndarray, k: int = 10) -> list[set[int]]:
    """Brute-force cosine top-k neighbours (excluding self) for each query row."""
    S = cosine_similarity(X[query_idx], X)
    out = []
    for row_i, qi in enumerate(query_idx):
        s = S[row_i].copy()
        s[qi] = -np.inf
        idx = np.argpartition(-s, k)[:k]
        out.append(set(int(i) for i in idx))
    return out


def bit_balance(bits: np.ndarray) -> np.ndarray:
    """Fraction of points with bit=1, per hash bit (ideal: 0.5)."""
    return bits.mean(axis=0)


def bit_correlation_matrix(bits: np.ndarray) -> np.ndarray:
    """Pearson correlation between hash bits across the dataset (ideal: identity)."""
    B = bits.astype(float)
    if B.shape[0] < 2:
        return np.eye(B.shape[1])
    C = np.corrcoef(B, rowvar=False)
    return np.nan_to_num(C, nan=0.0)
