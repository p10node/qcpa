"""Classical referees: exact truncated SVD, randomized SVD (Halko–Martinsson–Tropp), popularity, uniform random."""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def exact_truncated_svd(A, k: int, seed: int = 0, method: str = "auto"):
    """Top-k right singular vectors of A, exact to working precision.

    method="auto": dense LAPACK SVD when m·n ≤ 4·10⁶, otherwise ARPACK (svds, tol = 0 → machine precision) with a
    seeded start vector; method="arpack" always uses ARPACK.  Returns (V_k (n × k), sigma_k (k,), seconds)."""
    t0 = time.perf_counter()
    m, n = A.shape
    if method == "auto" and m * n <= 4_000_000:
        D = A.toarray() if sp.issparse(A) else np.asarray(A)
        _, s, Vt = np.linalg.svd(D, full_matrices=False)
        V, s = Vt[:k].T, s[:k]
    else:
        v0 = np.random.default_rng(seed).standard_normal(min(m, n))
        _, s, Vt = svds(A, k=k, v0=v0, tol=0)
        o = np.argsort(s)[::-1]
        V, s = Vt[o].T, s[o]
    return V, s, time.perf_counter() - t0


def randomized_svd(A, k: int, rng: np.random.Generator, oversample: int = 10, n_iter: int | None = None):
    """Halko, Martinsson & Tropp (2011) Alg. 4.4 (randomized subspace iteration with re-orthonormalisation).

    n_iter=None follows scikit-learn's default: 7 power iterations if k < 0.1·min(m, n), else 4.
    Returns (V_k (n × k), sigma_k, seconds)."""
    t0 = time.perf_counter()
    m, n = A.shape
    if n_iter is None:
        n_iter = 7 if k < 0.1 * min(m, n) else 4
    ell = min(k + oversample, min(m, n))
    Q, _ = np.linalg.qr(A @ rng.standard_normal((n, ell)))
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    B = np.asarray((A.T @ Q).T)          # ell × n
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:k].T, s[:k], time.perf_counter() - t0


def popularity_scores(A_train) -> np.ndarray:
    """Item score = Σ_u A_ui over training users (interaction-weighted popularity)."""
    return np.asarray(A_train.sum(axis=0)).ravel()


def fold_in_scores(A_eval, V: np.ndarray) -> np.ndarray:
    """Preference rows a_u V Vᵀ for held-out users (V need not be orthonormal: Tang's V̂ is used as-is)."""
    return np.asarray((A_eval @ V) @ V.T)
