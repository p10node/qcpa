"""Greedy (DSATUR-style), local search, exact ILP and random assignment for the interference objective."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from .model import Instance


def random_assign(inst: Instance, rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.choice(inst.options(i)) for i in range(inst.n)])


def first_fit(inst: Instance) -> tuple[np.ndarray, dict]:
    """Every AP takes its lowest allowed block (what an unmanaged deployment with default settings does)."""
    t0 = time.perf_counter()
    return np.array([inst.options(i)[0] for i in range(inst.n)]), {"time_s": time.perf_counter() - t0}


def dsatur_greedy(inst: Instance) -> tuple[np.ndarray, dict]:
    """DSATUR-like: pick the unassigned AP with the most distinct blocks already used by neighbours (ties: weighted
    degree), give it the block that adds the least interference with already-assigned neighbours."""
    t0 = time.perf_counter()
    n = inst.n; assign = np.full(n, -1); wdeg = inst.G.sum(axis=1)
    while (assign < 0).any():
        def sat(i):
            return len({int(assign[j]) for j in range(n) if inst.G[i, j] > 0 and assign[j] >= 0})
        i = max([k for k in range(n) if assign[k] < 0], key=lambda k: (sat(k), wdeg[k], -k))
        best, bs = np.inf, None
        for s in inst.options(i):
            c = sum(inst.G[i, j] * inst.overlap(i, s, j, int(assign[j])) for j in range(n) if inst.G[i, j] > 0 and assign[j] >= 0)
            if c < best - 1e-12:
                best, bs = c, s
        assign[i] = bs
    return assign, {"time_s": time.perf_counter() - t0}


def local_search(inst: Instance, start: np.ndarray, rng: np.random.Generator, iters: int = 2000, T0: float = 1.0, T1: float = 0.01) -> tuple[np.ndarray, dict]:
    """SA over assignments (one-AP block moves) on the real objective, from a greedy start."""
    t0 = time.perf_counter()
    cur = start.copy(); cval = inst.interference(cur); best, bval = cur.copy(), cval
    n = inst.n
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / max(iters - 1, 1))
        i = int(rng.integers(n)); opts = inst.options(i)
        if len(opts) == 1:
            continue
        s = int(rng.choice([o for o in opts if o != cur[i]]))
        old = cur[i]
        delta = sum(inst.G[i, j] * (inst.overlap(i, s, j, int(cur[j])) - inst.overlap(i, old, j, int(cur[j]))) for j in range(n) if inst.G[i, j] > 0)
        if delta <= 0 or rng.random() < np.exp(-delta / T):
            cur[i] = s; cval += delta
            if cval < bval - 1e-12:
                best, bval = cur.copy(), cval
    return best, {"time_s": time.perf_counter() - t0, "iters": iters}


def exact_ilp(inst: Instance, time_limit: float = 60.0) -> tuple[np.ndarray | None, dict]:
    """x_{i,a} one-hot; y_{i,a,j,b} >= x_{i,a} + x_{j,b} - 1 for overlapping option pairs on edges; minimise sum g*overlap*y."""
    t0 = time.perf_counter()
    n = inst.n
    xi = {}; k = 0
    for i in range(n):
        for a in inst.options(i):
            xi[(i, a)] = k; k += 1
    yi = {}; c = []
    for i in range(n):
        for j in range(i + 1, n):
            if inst.G[i, j] <= 0:
                continue
            for a in inst.options(i):
                for b in inst.options(j):
                    ov = inst.overlap(i, a, j, b)
                    if ov > 0:
                        yi[(i, a, j, b)] = k; c.append(inst.G[i, j] * ov); k += 1
    cost = np.zeros(k)
    for key, idx in yi.items():
        cost[idx] = inst.G[key[0], key[2]] * inst.overlap(*key)
    rows, lo, hi = [], [], []
    for i in range(n):
        rows.append({xi[(i, a)]: 1.0 for a in inst.options(i)}); lo.append(1.0); hi.append(1.0)
    for (i, a, j, b), idx in yi.items():
        rows.append({idx: 1.0, xi[(i, a)]: -1.0, xi[(j, b)]: -1.0}); lo.append(-1.0); hi.append(np.inf)
    A = lil_matrix((len(rows), k))
    for r, coefs in enumerate(rows):
        for v, cf in coefs.items():
            A[r, v] = cf
    integ = np.zeros(k); integ[list(xi.values())] = 1
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(np.zeros(k), np.ones(k)), options={"time_limit": time_limit, "disp": False})
    info = {"time_s": time.perf_counter() - t0, "optimal": res.status == 0, "n_binary": len(xi), "n_y": len(yi)}
    if res.x is None:
        return None, info
    assign = np.zeros(n, dtype=int)
    for (i, a), idx in xi.items():
        if res.x[idx] > 0.5:
            assign[i] = a
    return assign, info
