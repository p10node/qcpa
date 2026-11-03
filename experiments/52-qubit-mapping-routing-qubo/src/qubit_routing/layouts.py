"""Classical layout generators: uniform random, greedy, simulated annealing over permutations on the layout cost
(the 'local search on the same objective' control for the QUBO sampler), and hill climbing on the REAL routed SWAP
count (equal router-evaluation budget control)."""
from __future__ import annotations

import time

import numpy as np

from .qubo_layout import layout_cost


def random_layout(n: int, P: int, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(P)[:n]


def greedy_layout(W: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Heaviest logical on the most central physical qubit, then repeatedly the logical with the largest weight to
    the placed set on the free physical qubit minimising its added cost (ties: higher device degree, lower index)."""
    n, P = W.shape[0], D.shape[0]
    deg_dev = (D == 1).sum(axis=1)
    ecc = D.max(axis=1)
    lay = -np.ones(n, dtype=np.int64)
    free = set(range(P))
    first = int(np.argmax(W.sum(axis=1)))
    p0 = min(range(P), key=lambda p: (ecc[p], -deg_dev[p], p))
    lay[first] = p0
    free.discard(p0)
    placed = [first]
    while len(placed) < n:
        unplaced = [i for i in range(n) if lay[i] < 0]
        i = max(unplaced, key=lambda u: (W[u, placed].sum(), W[u].sum(), -u))
        p = min(free, key=lambda f: (sum(W[i, j] * D[f, lay[j]] for j in placed), -deg_dev[f], f))
        lay[i] = p
        free.discard(p)
        placed.append(i)
    return lay


def _ext(W: np.ndarray, P: int) -> np.ndarray:
    Wx = np.zeros((P, P))
    Wx[:W.shape[0], :W.shape[0]] = W
    return Wx


def qap_anneal(W: np.ndarray, D: np.ndarray, rng: np.random.Generator, restarts: int = 8,
               steps: int | None = None, init=None) -> dict:
    """Simulated annealing over injective layouts on sum_{i<j} W_ij D[pi_i, pi_j]. A layout is the first n entries
    of a permutation of the P physical qubits; a move swaps a logical's entry with any other entry (another logical
    or a free physical). O(P) delta evaluation. Returns the best layout of all restarts and the per-restart bests."""
    n, P = W.shape[0], D.shape[0]
    Wx = _ext(W, P)
    Df = D.astype(float)
    steps = steps or 400 * P
    t0 = time.perf_counter()
    bests = []
    for r in range(restarts):
        perm = rng.permutation(P) if init is None else np.concatenate([init, [p for p in range(P) if p not in set(init)]])
        cost = layout_cost(perm[:n], W, D)
        # temperature from random-move deltas
        dl = []
        for _ in range(100):
            a = int(rng.integers(n)); b = int(rng.integers(P - 1)); b += b >= a
            pa, pb = perm[a], perm[b]
            dl.append(abs((Wx[a] - Wx[b]) @ (Df[pb, perm] - Df[pa, perm]) + 2 * Wx[a, b] * Df[pa, pb]))
        T0 = max(np.mean(dl), 1e-6)
        T1 = T0 * 0.01
        best_c, best_p = cost, perm[:n].copy()
        A = rng.integers(n, size=steps)
        Bm = rng.integers(P - 1, size=steps)
        U = rng.random(steps)
        for s in range(steps):
            a = int(A[s]); b = int(Bm[s]); b += b >= a
            pa, pb = perm[a], perm[b]
            d = (Wx[a] - Wx[b]) @ (Df[pb, perm] - Df[pa, perm]) + 2 * Wx[a, b] * Df[pa, pb]
            T = T0 * (T1 / T0) ** (s / steps)
            if d <= 0 or U[s] < np.exp(-d / T):
                perm[a], perm[b] = pb, pa
                cost += d
                if cost < best_c - 1e-9:
                    best_c, best_p = cost, perm[:n].copy()
        bests.append((float(layout_cost(best_p, W, D)), best_p))
    k = int(np.argmin([b[0] for b in bests]))
    return {"layout": bests[k][1], "cost": bests[k][0], "restart_bests": bests, "time_s": time.perf_counter() - t0}


def hill_climb_real(evaluate, n: int, P: int, rng: np.random.Generator, budget: int, start=None) -> dict:
    """First-improvement hill climbing on the routed SWAP count (sideways moves accepted). `evaluate(layout)` must
    call the common router; exactly `budget` evaluations are spent (the start counts as one)."""
    perm = rng.permutation(P) if start is None else np.concatenate([start, [p for p in range(P) if p not in set(start)]])
    t0 = time.perf_counter()
    cur = evaluate(perm[:n])
    best, best_lay = cur, perm[:n].copy()
    trace = [(perm[:n].copy(), cur)]
    for _ in range(budget - 1):
        a = int(rng.integers(n)); b = int(rng.integers(P - 1)); b += b >= a
        cand = perm.copy()
        cand[a], cand[b] = cand[b], cand[a]
        v = evaluate(cand[:n])
        trace.append((cand[:n].copy(), v))
        if v <= cur:
            perm, cur = cand, v
            if v < best:
                best, best_lay = v, cand[:n].copy()
    return {"layout": best_lay, "swaps": best, "trace": trace, "time_s": time.perf_counter() - t0}
