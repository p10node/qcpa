"""Exact distributions over k-vertex subsets for every sampler, best-of-S expectations, and the classical heuristics.

Subsets are n-bit integer masks (bit v <-> vertex v).  Every sampler below is enumerated exactly over the C(n, k)
k-subsets, so "expected best density after S draws" is computed in closed form,
    E[max_{s <= S} d(X_s)] = sum_levels d_l (F(d_l)^S - F(d_{l-1})^S),   F = CDF of d(X) under the sampler,
and Monte-Carlo draws (seeded per instance) are only used to emulate a device and to cross-check.
"""
from __future__ import annotations

import numpy as np

from .hafnian import popcount


# --------------------------------------------------------------------------- subsets and densities
def adjacency_masks(A) -> np.ndarray:
    A = np.asarray(A) != 0
    n = A.shape[0]
    w = (np.int64(1) << np.arange(n, dtype=np.int64))
    return (A.astype(np.int64) * w[None, :]).sum(axis=1)


def edge_counts(A, masks: np.ndarray) -> np.ndarray:
    """|E(G[S])| for every mask in ``masks``."""
    adjm = adjacency_masks(A)
    n = len(adjm)
    tot = np.zeros(masks.shape, dtype=np.int64)
    for v in range(n):
        inS = (masks >> v) & 1
        tot += inS * popcount(adjm[v] & masks)
    return tot // 2


def mask_to_bits(masks: np.ndarray, n: int) -> np.ndarray:
    return ((masks[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1).astype(bool)


def density(e, k: int):
    return np.asarray(e, float) / (k * (k - 1) / 2)


# --------------------------------------------------------------------------- exact metrics of a distribution over k-subsets
def best_of_S(p: np.ndarray, e: np.ndarray, S_grid, q: float = 1.0) -> np.ndarray:
    """Exact E[max edge count over S i.i.d. draws from p] for each S in S_grid.

    With q < 1 each of the S trials yields a usable sample only with probability q (device shots with
    post-selection): P(best <= l) = (1 - q + q F(l))^S, and a run with no usable sample scores 0."""
    levels = np.unique(e)
    F = np.array([p[e <= l].sum() for l in levels])
    F = np.clip(F / max(F[-1], 1e-300), 0, 1)
    F = (1.0 - q) + q * F
    out = []
    for S in S_grid:
        FS = F ** S
        prev = np.concatenate([[(1.0 - q) ** S], FS[:-1]])
        out.append(float(np.sum(levels * (FS - prev))))
    return np.array(out)


def p_opt(p: np.ndarray, e: np.ndarray) -> float:
    return float(p[e == e.max()].sum())


def inclusion_marginals(p: np.ndarray, bits: np.ndarray) -> np.ndarray:
    return p @ bits


def fit_beta(p: np.ndarray, e: np.ndarray, k: int) -> dict:
    """Effective density-weighting exponent of a sampler.

    Main estimate ("beta"): maximum-likelihood fit of the model p_beta(S) ~ density(S)^beta (uniform base measure over
    the k-subsets with at least one edge) to the sampler's exact law p -- i.e. the beta that minimises KL(p || p_beta),
    which is the beta whose E[log density] equals the sampler's.  Mass the sampler puts on edgeless sets (which the
    model cannot represent for beta > 0) is reported, not fitted.  Secondary ("beta_ols", "r2_ols"): ordinary least
    squares of log(mean probability per edge-count level) on log density over the levels with non-zero mass; it is
    dominated by the sparse tail and is kept only for reference."""
    out = {"beta": None, "mass_on_edgeless": float(p[e == 0].sum())}
    pos = e > 0
    if pos.sum() >= 2 and np.ptp(e[pos]) > 0 and p[pos].sum() > 0:
        le = np.log(e[pos].astype(float))
        q = p[pos] / p[pos].sum()
        target = float(q @ le)

        def mean_log(b):
            lw = b * le
            w = np.exp(lw - lw.max())
            return float(w @ le / w.sum())

        lo, hi = -20.0, 200.0
        if mean_log(hi) < target:
            out["beta"] = hi
        else:
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if mean_log(mid) < target:
                    lo = mid
                else:
                    hi = mid
            out["beta"] = 0.5 * (lo + hi)
        b = out["beta"]
        w = np.exp(b * le - (b * le).max())
        w /= w.sum()
        out["model_mean_edges"] = float(w @ e[pos])
        out["sampler_mean_edges_given_edge"] = float(q @ e[pos])
    out.update(_fit_beta_ols(p, e, k))
    return out


def _fit_beta_ols(p: np.ndarray, e: np.ndarray, k: int) -> dict:
    pairs = k * (k - 1) / 2
    xs, ys, cnt = [], [], []
    for l in np.unique(e):
        if l <= 0:
            continue
        sel = e == l
        pm = p[sel].mean()
        if pm > 0:
            xs.append(np.log(l / pairs)); ys.append(np.log(pm)); cnt.append(sel.sum())
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 3:
        return {"beta_ols": None, "r2_ols": None, "levels_ols": int(len(xs))}
    X = np.vstack([xs, np.ones_like(xs)]).T
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ coef
    r2 = 1 - resid.var() / ys.var() if ys.var() > 0 else 1.0
    return {"beta_ols": float(coef[0]), "r2_ols": float(r2), "levels_ols": int(len(xs))}


# --------------------------------------------------------------------------- classical samplers as exact distributions
def cps_fit(bits: np.ndarray, target: np.ndarray, iters: int = 20000, tol: float = 1e-11):
    """Conditional-Poisson (maximum-entropy fixed-size) sampler P(S) ~ prod_{v in S} w_v matching the inclusion
    probabilities ``target`` exactly (iterative proportional fitting).  Returns (p over k-subsets, w, max error)."""
    n = bits.shape[1]
    target = np.clip(np.asarray(target, float), 0, 1)
    pos = target > 1e-15
    logw = np.where(pos, np.log(np.where(pos, target, 1.0)), -np.inf)
    Bf = bits.astype(float)
    allowed = ~(bits[:, ~pos].any(axis=1)) if (~pos).any() else np.ones(bits.shape[0], bool)
    err = np.inf
    for _ in range(iters):
        lw = np.where(pos, logw, 0.0)
        lp = Bf @ lw
        lp = np.where(allowed, lp, -np.inf)
        lp -= lp.max()
        p = np.exp(lp)
        p /= p.sum()
        pi = p @ Bf
        err = float(np.max(np.abs(pi - target)))
        if err < tol:
            break
        logw = np.where(pos, logw + np.log(np.where(pos, target, 1.0) / np.maximum(pi, 1e-300)), -np.inf)
    return p, np.exp(np.where(pos, logw, -np.inf)), err


def successive_sampling_dist(w: np.ndarray, k: int, levels: list[np.ndarray], kmasks: np.ndarray) -> np.ndarray:
    """Exact law of drawing k vertices one at a time without replacement with P(next = v) ~ w_v (subset DP)."""
    w = np.asarray(w, float)
    n = len(w)
    W = w.sum()
    P = np.zeros(1 << n)
    wsum = np.zeros(1 << n)
    allm = np.arange(1 << n, dtype=np.int64)
    for v in range(n):
        wsum += ((allm >> v) & 1) * w[v]
    P[0] = 1.0
    for m in range(1, k + 1):
        T = levels[m]
        acc = np.zeros(T.size)
        for v in range(n):
            bit = np.int64(1) << v
            sel = (T & bit) != 0
            prev = T[sel] ^ bit
            rem = W - wsum[prev]
            ok = rem > 1e-300
            contrib = np.zeros(prev.size)
            contrib[ok] = P[prev[ok]] * w[v] / rem[ok]
            acc[sel] += contrib
        P[T] = acc
    p = P[kmasks]
    return p / p.sum()


def successive_sample(w: np.ndarray, k: int, rng, size: int) -> np.ndarray:
    """Monte-Carlo successive sampling (the cheap classical sampler as one would run it); returns masks."""
    w = np.asarray(w, float)
    n = len(w)
    out = np.empty(size, dtype=np.int64)
    for s in range(size):
        ww = w.copy()
        m = 0
        for _ in range(k):
            v = rng.choice(n, p=ww / ww.sum())
            m |= 1 << int(v)
            ww[v] = 0.0
        out[s] = m
    return out


def device_mean_photons(Adj, c: float) -> np.ndarray:
    """<n_i> = sum_j |U_ij|^2 sinh^2 r_j of the GBS state (O(n^3), the device's own first moments)."""
    from .gbs import takagi_real_symmetric
    s, U = takagi_real_symmetric(Adj)
    t2 = (c * s) ** 2
    return (np.abs(U) ** 2) @ (t2 / (1 - t2))


# --------------------------------------------------------------------------- heuristics
def greedy_peel(A, k: int) -> int:
    """Asahiro et al. (2000) greedy peeling: repeatedly delete a minimum-degree vertex (lowest index on ties)."""
    A = np.asarray(A) != 0
    alive = np.ones(A.shape[0], bool)
    deg = A.sum(axis=1).astype(float)
    while alive.sum() > k:
        d = np.where(alive, deg, np.inf)
        v = int(np.argmin(d))
        alive[v] = False
        deg -= A[v]
    return mask_from_bool(alive)


def shrink_masks(A, masks: np.ndarray, k: int) -> np.ndarray:
    """Deterministic greedy shrink of every mask with |S| >= k to k vertices (delete min induced degree, lowest index
    first) -- the resize step used to post-process GBS samples (Arrazola & Bromley 2018; Bromley et al. 2020)."""
    adjm = adjacency_masks(A)
    n = len(adjm)
    cur = masks.copy()
    while True:
        pc = popcount(cur)
        todo = pc > k
        if not todo.any():
            return cur
        sub = cur[todo]
        deg = np.stack([popcount(adjm[v] & sub) for v in range(n)], axis=1).astype(float)
        inS = mask_to_bits(sub, n)
        deg[~inS] = np.inf
        v = np.argmin(deg, axis=1).astype(np.int64)
        cur[todo] = sub ^ (np.int64(1) << v)


def local_search(A, k: int, budget: int, rng, start=None, first: np.ndarray | None = None) -> np.ndarray:
    """First-improvement vertex-swap hill climbing with random restarts, counted in density evaluations.

    Every candidate swap examined (u in S out, v not in S in) is one evaluation of a k-subset's edge count; a start
    is one evaluation.  Candidates are scanned in a fresh random order; a full scan without improvement is a local
    optimum and triggers a restart from ``start(rng)`` (default: a uniform k-subset); ``first`` (a boolean vertex
    mask, e.g. the greedy-peeling answer) replaces the first start.  Returns the best-so-far edge count after each
    of the ``budget`` evaluations (anytime curve)."""
    A = (np.asarray(A) != 0).astype(np.int64)
    n = A.shape[0]
    curve = np.empty(budget, dtype=np.int64)
    best = -1
    t = 0
    while t < budget:
        if first is not None and t == 0:
            S = np.asarray(first, bool).copy()
        elif start is None:
            S = np.zeros(n, bool)
            S[rng.choice(n, size=k, replace=False)] = True
        else:
            S = start(rng)
        e = int(A[np.ix_(S, S)].sum() // 2)
        best = max(best, e)
        curve[t] = best
        t += 1
        while t < budget:
            ins, outs = np.flatnonzero(S), np.flatnonzero(~S)
            degS = A[:, S].sum(axis=1)
            delta = degS[outs][None, :] - degS[ins][:, None] - A[np.ix_(ins, outs)]
            order = rng.permutation(delta.size)
            flat = delta.ravel()[order]
            pos = np.flatnonzero(flat > 0)
            n_eval = int(pos[0]) + 1 if pos.size else flat.size
            take = min(n_eval, budget - t)
            vals = e + flat[:take]
            curve[t:t + take] = np.maximum(best, np.maximum.accumulate(vals))
            best = int(curve[t + take - 1])
            t += take
            if pos.size and take == n_eval:
                a, b = np.unravel_index(order[pos[0]], delta.shape)
                S[ins[a]] = False
                S[outs[b]] = True
                e += int(flat[pos[0]])
            else:
                break
    return curve


def mask_from_bool(S: np.ndarray) -> int:
    """Python int mask (arbitrary n; the int64 arrays elsewhere are only used for n <= 30)."""
    return sum(1 << int(v) for v in np.flatnonzero(S))


def bool_from_mask(m: int, n: int) -> np.ndarray:
    m = int(m)
    return np.array([(m >> v) & 1 for v in range(n)], dtype=bool)
