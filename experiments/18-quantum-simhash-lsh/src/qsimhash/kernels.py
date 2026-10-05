"""Kernel implied by a hash family's collision probability, and kernel-structure diagnostics
(kernel-target alignment, geometric difference -- Huang et al. arXiv:2011.01938, eq. 4), used
in Q3 to ask whether the quantum hash is a different similarity measure or just a nonlinear
random projection (cf. experiment 07 `diagnostics.py` / README §5-6)."""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel


def implied_kernel_from_bits(bits: np.ndarray) -> np.ndarray:
    """k_H(i,j) = E_h[1[h(i)=h(j))] * 2 - 1 = mean over hash bits of (2*[b_ik==b_jk]-1).
    For Charikar's hash this is a piecewise-linear approximation of cos(theta), not cos(theta)
    itself: k_H = 1 - 2*P[collision] = 1 - 2*(1 - theta/pi) = 2*theta/pi - 1."""
    B = 2.0 * bits.astype(float) - 1.0  # +-1 per bit
    return (B @ B.T) / bits.shape[1]


def kernel_alignment(K1: np.ndarray, K2: np.ndarray) -> float:
    """Frobenius-normalised alignment <K1,K2>_F / (||K1||_F ||K2||_F) in [-1, 1]."""
    num = float(np.sum(K1 * K2))
    den = float(np.linalg.norm(K1) * np.linalg.norm(K2))
    return num / den if den > 0 else 0.0


def geometric_difference(Kc: np.ndarray, Kq: np.ndarray, lam: float = 1e-3) -> float:
    """g(Kc, Kq) = || sqrt(Kq) (Kc + lam I)^-1 sqrt(Kq) ||_inf ** 0.5 (Huang et al. eq. 4)."""
    sq = sla.sqrtm(Kq).real
    inv = np.linalg.inv(Kc + lam * np.eye(len(Kc)))
    M = sq @ inv @ sq
    eig_max = float(np.linalg.eigvalsh((M + M.T) / 2).max())
    return math_sqrt_nonneg(eig_max)


def math_sqrt_nonneg(x: float) -> float:
    return float(np.sqrt(max(x, 0.0)))


def target_kernels(X: np.ndarray, gamma: float | None = None) -> dict[str, np.ndarray]:
    if gamma is None:
        from sklearn.metrics.pairwise import euclidean_distances
        d2 = euclidean_distances(X, X, squared=True)
        iu = np.triu_indices_from(d2, k=1)
        med = np.median(d2[iu])
        gamma = 1.0 / med if med > 0 else 1.0
    return {"cosine": cosine_similarity(X), "rbf": rbf_kernel(X, gamma=gamma)}
