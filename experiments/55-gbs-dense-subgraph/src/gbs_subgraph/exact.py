"""Exact densest-k-subgraph: enumeration over all k-subsets and a HiGHS ILP (scipy.optimize.milp)."""
from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .samplers import edge_counts


def brute_force(A, k: int, kmasks: np.ndarray | None = None) -> dict:
    t0 = time.perf_counter()
    n = np.asarray(A).shape[0]
    if kmasks is None:
        kmasks = np.array([sum(1 << v for v in c) for c in itertools.combinations(range(n), k)], dtype=np.int64)
    e = edge_counts(A, kmasks)
    best = int(e.max())
    return {"edges": best, "n_optimal": int((e == best).sum()), "mask": int(kmasks[int(np.argmax(e))]),
            "time_s": time.perf_counter() - t0}


def ilp(A, k: int, time_limit: float = 60.0, strengthen: bool = True) -> dict:
    """max sum_e y_e  s.t.  y_uv <= x_u, y_uv <= x_v, sum_v x_v = k, x, y binary;
    ``strengthen`` adds the valid degree cuts sum_{e ni u} y_e <= (k - 1) x_u (much tighter LP relaxation)."""
    A = np.asarray(A) != 0
    n = A.shape[0]
    E = np.array([(u, v) for u in range(n) for v in range(u + 1, n) if A[u, v]], dtype=np.int64).reshape(-1, 2)
    m = len(E)
    t0 = time.perf_counter()
    if m == 0:
        return {"edges": 0, "time_s": 0.0, "status": "trivial", "mask": (1 << k) - 1}
    nv = n + m
    c = np.concatenate([np.zeros(n), -np.ones(m)])
    rows, cols, vals = [], [], []
    for i, (u, v) in enumerate(E):
        for r, x in ((2 * i, u), (2 * i + 1, v)):
            rows += [r, r]; cols += [n + i, x]; vals += [1.0, -1.0]
    Ayx = coo_matrix((vals, (rows, cols)), shape=(2 * m, nv))
    card = coo_matrix((np.ones(n), (np.zeros(n, int), np.arange(n))), shape=(1, nv))
    cons = [LinearConstraint(Ayx, -np.inf, 0.0), LinearConstraint(card, k, k)]
    if strengthen:
        r2, c2, v2 = [], [], []
        for i, (u, v) in enumerate(E):
            r2 += [u, v]; c2 += [n + i, n + i]; v2 += [1.0, 1.0]
        r2 += list(range(n)); c2 += list(range(n)); v2 += [-(k - 1.0)] * n
        cons.append(LinearConstraint(coo_matrix((v2, (r2, c2)), shape=(n, nv)), -np.inf, 0.0))
    res = milp(c, constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    dt = time.perf_counter() - t0
    if res.x is None:
        return {"edges": None, "time_s": dt, "status": res.message, "optimal": False}
    x = np.round(res.x[:n]).astype(bool)
    mask = sum(1 << int(v) for v in np.flatnonzero(x))
    edges = int(A[np.ix_(x, x)].sum() // 2)
    return {"edges": edges, "time_s": dt, "status": res.message, "optimal": bool(res.status == 0),
            "mip_gap": float(getattr(res, "mip_gap", np.nan) or 0.0), "mask": mask,
            "dual_bound": float(-res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else None}
