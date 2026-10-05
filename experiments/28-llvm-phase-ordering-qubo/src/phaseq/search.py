"""Budgeted black-box baselines over pass orders: random search, a genetic algorithm (order crossover +
swap mutation), first-improvement hill climbing over adjacent swaps; all count real evaluations."""
from __future__ import annotations
import math
import numpy as np


def random_search(cost, k: int, budget: int, rng: np.random.Generator) -> tuple[tuple, float, int]:
    """Distinct random orders (without replacement while fewer than k! have been seen)."""
    best, bp, n = np.inf, None, 0
    seen = set()
    while n < budget:
        p = tuple(int(v) for v in rng.permutation(k))
        if p in seen and len(seen) < math.factorial(k):
            continue
        seen.add(p); n += 1
        c = cost(p)
        if c < best:
            best, bp = c, p
    return bp, best, n


def _ox(p1, p2, rng):
    k = len(p1); a, b = sorted(rng.integers(0, k, 2))
    child = [None] * k; child[a:b + 1] = p1[a:b + 1]
    fill = [g for g in p2 if g not in child]
    j = 0
    for i in range(k):
        if child[i] is None:
            child[i] = fill[j]; j += 1
    return tuple(child)


def genetic(cost, k: int, budget: int, rng: np.random.Generator, pop: int = 8, init: tuple | None = None) -> tuple[tuple, float, int]:
    P = [tuple(int(v) for v in rng.permutation(k)) for _ in range(pop)]
    if init is not None:
        P[0] = tuple(init)
    cache = {}
    def f(p):
        if p not in cache:
            cache[p] = cost(p)
        return cache[p]
    n_eval = lambda: len(cache)
    fit = [f(p) for p in P]
    while n_eval() < budget:
        order = np.argsort(fit); P = [P[i] for i in order]; fit = [fit[i] for i in order]
        elite = P[:2]
        children = list(elite)
        while len(children) < pop and n_eval() < budget:
            i, j = rng.integers(0, max(2, pop // 2), 2)
            c = _ox(P[i], P[j], rng)
            if rng.random() < 0.5:
                a, b = rng.integers(0, k, 2); c = list(c); c[a], c[b] = c[b], c[a]; c = tuple(c)
            children.append(c); f(c)
        P = children; fit = [f(p) for p in P]
    best = min(cache, key=cache.get)
    return best, cache[best], n_eval()


def hill_climb(cost, k: int, start: tuple, budget: int) -> tuple[tuple, float, int]:
    cur = tuple(start); cval = cost(cur); n = 1
    improved = True
    while improved and n < budget:
        improved = False
        for i in range(k - 1):
            if n >= budget:
                break
            cand = list(cur); cand[i], cand[i + 1] = cand[i + 1], cand[i]; cand = tuple(cand)
            v = cost(cand); n += 1
            if v < cval:
                cur, cval, improved = cand, v, True
                break
    return cur, cval, n
