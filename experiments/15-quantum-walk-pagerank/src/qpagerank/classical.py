"""Classical PageRank baseline: sparse power iteration on the Google matrix."""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .szegedy import ALPHA


def pagerank_power(A, alpha: float = ALPHA, dangling: str = "uniform",
                   tol: float = 1e-14, maxiter: int = 2000, lazy: bool | None = None) -> dict:
    """PageRank by power iteration, O(|E|) per sweep.

    `dangling` mirrors the walk's policy ("uniform" = classic Google fix, "selfloop" =
    the sparsity-preserving fix used by the sparse Szegedy regime).  For alpha = 1 the
    chain can be periodic (bipartite graphs), so we iterate the lazy chain (I+P)/2, which
    has the same stationary distribution; `lazy` defaults to (alpha == 1).
    """
    A = sp.csr_matrix(A, dtype=float)
    N = A.shape[0]
    d = np.asarray(A.sum(axis=1)).ravel()
    dead = np.flatnonzero(d == 0)
    inv = np.zeros(N)
    inv[d > 0] = 1.0 / d[d > 0]
    At = A.T.tocsr()
    if lazy is None:
        lazy = alpha == 1.0
    x = np.full(N, 1.0 / N)
    t0 = time.perf_counter()
    it = 0
    err = 0.0
    for it in range(1, maxiter + 1):
        y = At @ (x * inv)                      # mass moved along real edges
        m = x[dead].sum() if dead.size else 0.0  # dangling mass
        if dangling == "uniform":
            y += m / N
        elif dangling == "selfloop":
            if dead.size:
                y[dead] += x[dead]
        else:
            raise ValueError(f"unknown dangling policy {dangling!r}")
        y = alpha * y + (1.0 - alpha) / N
        if lazy:
            y = 0.5 * (x + y)
        y /= y.sum()
        err = float(np.abs(y - x).sum())
        x = y
        if err < tol:
            break
    return {"pr": x, "iters": it, "err": err, "time_s": time.perf_counter() - t0,
            "alpha": alpha, "dangling": dangling, "lazy": bool(lazy)}
