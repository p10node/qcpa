"""Explicit Fourier side: frequency sets, cos/sin feature maps, closed-form ridge with leave-one-out lambda,
FFT spectrum extraction, coefficient Jacobians and the reachable-set probe."""
from __future__ import annotations

import itertools

import numpy as np


# ---------------------------------------------------------------------------- frequency sets and features
def frequency_set(degrees) -> np.ndarray:
    """Non-zero integer vectors w with |w_q| <= D_q, one representative of each +-w pair (first non-zero
    component positive). Feature count with the constant: prod(2 D_q + 1)."""
    degrees = [int(d) for d in degrees]
    out = []
    for w in itertools.product(*[range(-d, d + 1) for d in degrees]):
        nz = [c for c in w if c != 0]
        if nz and nz[0] > 0:
            out.append(w)
    return np.array(out, dtype=int).reshape(-1, len(degrees))


def fourier_features(X, freqs: np.ndarray) -> np.ndarray:
    """[1, cos(w.x), sin(w.x)] for every w in freqs. X (B,) or (B, d)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    ph = X @ freqs.T if len(freqs) else np.zeros((len(X), 0))
    return np.hstack([np.ones((len(X), 1)), np.cos(ph), np.sin(ph)])


def n_fourier_params(degrees) -> int:
    return int(np.prod([2 * int(d) + 1 for d in degrees]))


# ---------------------------------------------------------------------------- ridge with closed-form LOO
LAMBDAS = np.logspace(-10, 2, 25)


def ridge_loo(Phi: np.ndarray, y: np.ndarray, lambdas=LAMBDAS):
    """Ridge w = (Phi^T Phi + lam I)^-1 Phi^T y with lam picked by exact leave-one-out error (SVD form).
    Returns (w, lam, loo_mse)."""
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    Uty = U.T @ y
    best = (None, None, np.inf)
    for lam in lambdas:
        d = s ** 2 / (s ** 2 + lam)
        yhat = U @ (d * Uty)
        h = np.einsum("ij,j,ij->i", U, d, U)
        loo = np.mean(((y - yhat) / np.maximum(1 - h, 1e-12)) ** 2)
        if loo < best[2]:
            w = Vt.T @ ((s / (s ** 2 + lam)) * Uty)
            best = (w, float(lam), float(loo))
    return best


def ols(Phi, y):
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    return w


def omp_select(Phi: np.ndarray, y: np.ndarray, k: int, always=(0,)) -> list[int]:
    """Orthogonal matching pursuit: greedily pick k columns (the constant column is always kept)."""
    sel = list(always)
    norms = np.linalg.norm(Phi, axis=0) + 1e-12
    while len(sel) < min(k, Phi.shape[1]):
        w = ols(Phi[:, sel], y); r = y - Phi[:, sel] @ w
        score = np.abs(Phi.T @ r) / norms
        score[sel] = -1
        sel.append(int(np.argmax(score)))
    return sel


# ---------------------------------------------------------------------------- spectrum extraction (1-D)
def fft_coeffs(F: np.ndarray) -> np.ndarray:
    """Samples of real 2pi-periodic f on the uniform grid 2pi j / N (last axis) -> complex c_k, k = 0..N/2."""
    return np.fft.rfft(F, axis=-1) / F.shape[-1]


def real_coeff_vector(c: np.ndarray, K: int) -> np.ndarray:
    """(a_0, a_1, b_1, ..., a_K, b_K) of f = a_0 + sum a_k cos kx + b_k sin kx from complex rfft coefficients."""
    c = np.asarray(c)
    out = [np.real(c[..., 0])]
    for k in range(1, K + 1):
        out.append(2 * np.real(c[..., k])); out.append(-2 * np.imag(c[..., k]))
    return np.stack(out, axis=-1)


def grid(N: int) -> np.ndarray:
    return 2 * np.pi * np.arange(N) / N


def projection_floor_1d(f_target, K: int, N: int = 4096) -> float:
    """Mean-square error of the best degree-K trigonometric approximation of f_target (L2 on [0, 2pi))."""
    xs = grid(N); c = fft_coeffs(f_target(xs))
    tot = np.mean(f_target(xs) ** 2); kept = np.abs(c[0]) ** 2 + 2 * np.sum(np.abs(c[1:K + 1]) ** 2)
    return float(tot - kept)


def coefficient_jacobian_1d(qnn, theta, K: int, N: int | None = None) -> np.ndarray:
    """d (a_0, a_1, b_1, ...) / d theta via the exact parameter-shift Jacobian on a uniform grid (N > 2K)."""
    N = N or max(8, 4 * K + 4)
    J = qnn.jacobian(theta, grid(N))                      # (N, P)
    c = np.fft.rfft(J.T, axis=-1) / N                     # (P, N/2+1)
    return real_coeff_vector(c, K).T                      # (2K+1, P)


def accessible_spectrum(qnn, M: int = 256, seed: int = 0, tol: float = 1e-9) -> dict:
    """Empirical accessible spectrum of a QNN: exact multi-dimensional DFT of f_theta on the minimal grid
    (2 G_q + 1 points per axis, G = light-cone degree bound, which upper-bounds the degree in every input), at M
    uniform random theta. A frequency vector w is accessible if max_theta |c_w| > tol. Also returns the random-theta
    power E|c_w|^2 (the QNN's prior covariance in its own Fourier basis)."""
    from .qnn import random_theta
    G = [int(qnn.lightcone_degrees().sum())] if qnn.one_d else [int(d) for d in qnn.lightcone_degrees()]
    Ns = [2 * g + 1 for g in G]; axes = [grid(N) for N in Ns]
    Xg = axes[0] if qnn.one_d else np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(Ns))
    rng = np.random.default_rng([seed, 50, qnn.n, qnn.L, int(qnn.one_d)])
    F = qnn.forward(random_theta(qnn, rng, M), Xg).reshape(M, *Ns)
    C = np.fft.fftn(F, axes=tuple(range(1, len(Ns) + 1))) / np.prod(Ns)
    mx = np.abs(C).max(axis=0); pw = np.mean(np.abs(C) ** 2, axis=0)
    W = frequency_set(G)
    idx = [tuple(int(w) % N for w, N in zip(om, Ns)) for om in W]
    keep = np.array([mx[i] > tol for i in idx], dtype=bool)
    z = (0,) * len(Ns)
    return {"bound_degrees": G, "freqs": W[keep], "power": np.array([pw[i] for i in idx])[keep], "power0": float(pw[z]),
            "product_set_size": int(len(W)), "n_accessible": int(keep.sum()), "max_abs": np.array([mx[i] for i in idx])}


def prior_feature_scales(spec: dict) -> np.ndarray:
    """Feature scales sqrt(E|c|^2) for [1, cos w.x, sin w.x] (x2 for the +-w pair) from accessible_spectrum."""
    return np.sqrt(np.concatenate([[spec["power0"]], 2 * spec["power"], 2 * spec["power"]]) + 1e-30)


def numerical_rank(M: np.ndarray, rtol: float = 1e-8) -> int:
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > rtol * max(s[0], 1e-300)))
