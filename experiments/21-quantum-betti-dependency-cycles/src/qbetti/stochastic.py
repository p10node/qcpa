"""NISQ-TDA-style stochastic rank estimation of beta_k, and its classical (dequantised) form.

    beta_k = n_k - rank(L_k) = Tr[ f(L_k) ],   f = indicator of the eigenvalue 0,

approximated by a Chebyshev (kernel-polynomial) step filter of degree ``d`` with Jackson damping,
whose trace is estimated by Hutchinson's estimator with ``S`` Rademacher vectors. This is exactly
the primitive NISQ-TDA (Akhalwaya et al., arXiv:2209.09371) evaluates with a quantum circuit and
that arXiv:2211.09618 points out is classically cheap when the operator admits fast matrix-vector
products --- here one matvec costs O(nnz(L_k)).

The filter threshold has to sit inside the spectral gap, so this estimator needs the same
``lambda_min`` promise as QPE does; the difference is the *degree*: resolving a step at
``lambda_t`` needs ``d ~ (pi/2) sqrt(Lambda / lambda_t)`` Chebyshev terms, against
``2^m ~ Lambda / lambda_min`` controlled-unitary applications for QPE.
"""
from __future__ import annotations

import numpy as np

__all__ = ["jackson_damping", "step_coefficients", "filter_on_eigenvalues",
           "degree_needed", "hutchinson_estimates"]


def jackson_damping(d: int) -> np.ndarray:
    """Jackson kernel g_0..g_d (kills the Gibbs oscillation of the truncated step)."""
    j = np.arange(d + 1, dtype=float)
    N = d + 2.0
    return ((N - j) * np.cos(np.pi * j / N) + np.sin(np.pi * j / N) / np.tan(np.pi / N)) / N


def step_coefficients(d: int, a: float) -> np.ndarray:
    """Chebyshev coefficients of the indicator of [-1, a] on [-1, 1] (Jackson-damped)."""
    a = float(np.clip(a, -1.0 + 1e-12, 1.0 - 1e-12))
    th = np.arccos(a)
    j = np.arange(1, d + 1, dtype=float)
    c = np.empty(d + 1)
    c[0] = (np.pi - th) / np.pi
    c[1:] = -2.0 * np.sin(j * th) / (j * np.pi)
    return c * jackson_damping(d)


def _scale(lmbda, Lambda: float):
    return 2.0 * np.asarray(lmbda) / Lambda - 1.0


def filter_on_eigenvalues(ev: np.ndarray, Lambda: float, lambda_t: float, d: int) -> float:
    """Deterministic Tr[f_d(L)] = sum_i p_d(x_i): the bias of the filter, without sampling noise."""
    c = step_coefficients(d, _scale(lambda_t, Lambda))
    x = np.clip(_scale(ev, Lambda), -1.0, 1.0)
    th = np.arccos(x)
    T = np.cos(np.outer(np.arange(d + 1), th))          # T_j(x_i)
    return float((c[:, None] * T).sum())


def degree_needed(ev: np.ndarray, Lambda: float, lambda_t: float, beta: int,
                  tol: float = 0.25, grid=(4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)) -> int | None:
    """Smallest degree on ``grid`` whose deterministic filter trace is within ``tol`` of beta."""
    for d in grid:
        if abs(filter_on_eigenvalues(ev, Lambda, lambda_t, d) - beta) <= tol:
            return int(d)
    return None


def hutchinson_estimates(L: np.ndarray, Lambda: float, lambda_t: float, d: int, S: int,
                         rng: np.random.Generator) -> np.ndarray:
    """S independent single-vector estimates of Tr[f_d(L)] (Rademacher probes, Chebyshev
    recurrence). Mean = the estimate, spread = the sampling error. S*d matvecs in total."""
    nk = L.shape[0]
    if nk == 0:
        return np.zeros(0)
    c = step_coefficients(d, _scale(lambda_t, Lambda))
    A = (2.0 / Lambda) * L - np.eye(nk)
    Z = rng.integers(0, 2, size=(nk, S)).astype(float) * 2.0 - 1.0
    Tm, T = Z, A @ Z
    est = c[0] * np.einsum("ij,ij->j", Z, Tm)
    if d >= 1:
        est = est + c[1] * np.einsum("ij,ij->j", Z, T)
    for j in range(2, d + 1):
        Tm, T = T, 2.0 * (A @ T) - Tm
        est = est + c[j] * np.einsum("ij,ij->j", Z, T)
    return est
