"""Exact pure-state Gaussian boson sampling (GBS) distributions for a graph, computed classically.

Encoding (Hamilton et al. 2017; Brádler et al. 2018; Arrazola & Bromley 2018): a pure, displacement-free
Gaussian state of n modes whose kernel is B = c * Adj.  Takagi-Autonne: Adj = U diag(s) U^T with s_j = |eig_j(Adj)|
(for real symmetric Adj take the eigenvectors and multiply columns with negative eigenvalue by i); the device is n
single-mode squeezers with tanh r_j = c s_j followed by the interferometer U.  Requires c * max s_j < 1.

Photon-number-resolving (PNR) detection, pattern n = (n_1..n_N):
    P(n) = |Haf(B_n)|^2 / (prod_i n_i!) / sqrt(det Q),     sqrt(det Q) = prod_j cosh r_j = prod_j (1 - c^2 s_j^2)^{-1/2}
For a collision-free pattern (a vertex set S, all n_i <= 1):
    P(S) = c^{|S|} Haf(Adj_S)^2 * prod_j sqrt(1 - c^2 s_j^2)
and Haf(Adj_S) is the number of perfect matchings of the induced subgraph G[S].  The k-photon collision-free
conditional distribution P(S | |S| = k, no collision) = Haf(Adj_S)^2 / sum_{|T|=k} Haf(Adj_T)^2 does not depend on c.

Threshold (click) detection: P(click set exactly S) = sum_{Z subset S} (-1)^{|S|-|Z|} P(vacuum on modes outside Z),
P(vacuum on T) = 1 / sqrt(det Q_T) of the reduced state (the Torontonian, Quesada et al. 2018), done for all
2^n sets at once by a fast Möbius transform.
"""
from __future__ import annotations

import numpy as np

from .hafnian import all_principal_hafnians, masks_by_popcount, popcount


def takagi_real_symmetric(Adj):
    """Return (s, U) with Adj = U diag(s) U^T, s >= 0, U unitary (Takagi-Autonne for a real symmetric matrix)."""
    lam, V = np.linalg.eigh(np.asarray(Adj, float))
    phase = np.where(lam < 0, 1j, 1.0)
    U = V * phase[None, :]
    return np.abs(lam), U


def mean_photon_number(c: float, s: np.ndarray) -> float:
    t2 = (c * s) ** 2
    return float(np.sum(t2 / (1.0 - t2)))


def scale_for_mean_photons(s: np.ndarray, target: float, tol: float = 1e-13) -> float:
    """Bisection for c in (0, 1/max s) with <N> = sum_j sinh^2 r_j = sum_j (c s_j)^2 / (1 - (c s_j)^2) = target."""
    smax = float(np.max(s))
    lo, hi = 0.0, (1.0 / smax) * (1 - 1e-15)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_photon_number(mid, s) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol / smax:
            break
    return 0.5 * (lo + hi)


def vacuum_probability(c: float, s: np.ndarray) -> float:
    return float(np.prod(np.sqrt(1.0 - (c * s) ** 2)))


def photon_number_distribution(c: float, s: np.ndarray, nmax: int) -> np.ndarray:
    """Exact total-photon-number distribution P(N), N = 0..nmax (independent of any hafnian).

    The interferometer conserves N, so P(N) is the convolution of n single-mode squeezed-vacuum laws:
    P_j(2l) = (2l)! / (2^l l!)^2 * t_j^{2l} * sqrt(1 - t_j^2),  t_j = c s_j.
    """
    out = np.zeros(nmax + 1)
    out[0] = 1.0
    for tj in c * s:
        pj = np.zeros(nmax + 1)
        coef = 1.0
        for l in range(nmax // 2 + 1):
            if l > 0:
                coef *= (2 * l - 1) / (2 * l)          # (2l)!/(2^l l!)^2 recursively
            pj[2 * l] = coef * tj ** (2 * l)
        pj *= np.sqrt(1.0 - tj ** 2)
        out = np.convolve(out, pj)[: nmax + 1]
    return out


def pnr_collision_free(Adj, c: float, levels=None, max_size: int | None = None):
    """Return (P, h, s): P[mask] = exact probability of the collision-free PNR pattern S (bit i <-> mode i),
    h[mask] = Haf(Adj_S) (perfect-matching count), s = Takagi values."""
    Adj = np.asarray(Adj, float)
    n = Adj.shape[0]
    s, _ = takagi_real_symmetric(Adj)
    h = all_principal_hafnians(Adj, levels=levels, max_size=max_size)
    sizes = popcount(np.arange(1 << n))
    P = (c ** sizes) * h ** 2 * vacuum_probability(c, s)
    return P, h, s


def q_matrix(Adj, c: float) -> np.ndarray:
    """Q = sigma + I/2 in the (a, a^dagger) basis of the pure state with kernel B = c Adj:  Q = (I - X A)^{-1},
    A = B (+) B*, X = [[0, I], [I, 0]].  Real here because B is real."""
    B = c * np.asarray(Adj, float)
    n = B.shape[0]
    Z = np.zeros_like(B)
    Abig = np.block([[B, Z], [Z, B.conj()]])
    X = np.block([[Z, np.eye(n)], [np.eye(n), Z]])
    return np.linalg.inv(np.eye(2 * n) - X @ Abig).real


def mobius_subset_inverse(g: np.ndarray, n: int) -> np.ndarray:
    """f[S] = sum_{Z subset S} (-1)^{|S|-|Z|} g[Z]  (fast Möbius transform, n passes)."""
    f = g.astype(float).copy()
    for i in range(n):
        v = f.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return f


def threshold_click_probs(Adj, c: float, levels=None) -> np.ndarray:
    """P[mask] = exact probability that exactly the modes of mask click (threshold detectors), all 2^n masks."""
    Adj = np.asarray(Adj, float)
    n = Adj.shape[0]
    Q = q_matrix(Adj, c)
    levels = levels if levels is not None else masks_by_popcount(n)
    full = (1 << n) - 1
    vac = np.zeros(1 << n)                     # vac[T] = P(no photon in any mode of T)
    vac[0] = 1.0
    bits = np.arange(n, dtype=np.int64)
    for m in range(1, n + 1):
        T = levels[m]
        modes = ((T[:, None] >> bits[None, :]) & 1).astype(bool)
        idx = np.nonzero(modes)[1].reshape(T.size, m)
        ii = np.concatenate([idx, idx + n], axis=1)
        QT = Q[ii[:, :, None], ii[:, None, :]]
        vac[T] = 1.0 / np.sqrt(np.linalg.det(QT))
    allm = np.arange(1 << n, dtype=np.int64)
    g = vac[full ^ allm]                       # g[Z] = P(vacuum outside Z)
    P = mobius_subset_inverse(g, n)
    return np.clip(P, 0.0, None)


def sector_report(Adj, c: float, k: int, P_cf: np.ndarray | None = None, sizes=None) -> dict:
    """Where the probability mass of the PNR device goes at scale c, relative to the k-photon collision-free sector."""
    Adj = np.asarray(Adj, float)
    n = Adj.shape[0]
    s, _ = takagi_real_symmetric(Adj)
    if P_cf is None:
        P_cf, _, _ = pnr_collision_free(Adj, c)
    sizes = popcount(np.arange(1 << n)) if sizes is None else sizes
    PN = photon_number_distribution(c, s, max(2 * n, k + 2))
    cf_k = float(P_cf[sizes == k].sum())
    cf_all = float(P_cf.sum())
    return {
        "c": float(c), "c_times_smax": float(c * s.max()), "mean_photons": mean_photon_number(c, s),
        "P_N_eq_k": float(PN[k]), "P_cf_k": cf_k,
        "collision_share_in_N_eq_k": float(1.0 - cf_k / PN[k]) if PN[k] > 0 else None,
        "P_wrong_photon_number": float(1.0 - PN[k]),
        "P_outside_cf_k_sector": float(1.0 - cf_k),
        "P_collision_free_any_N": cf_all,
        "shots_per_usable_sample": float(1.0 / cf_k) if cf_k > 0 else None,
    }
