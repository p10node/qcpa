"""Classical join-ordering algorithms: Selinger-style left-deep DP (exact), brute force, greedy, GEQO-like GA."""
from __future__ import annotations
import itertools
import numpy as np
from .data import Query, c_out, intermediate_size


def dp_left_deep(q: Query) -> tuple[float, list[int]]:
    """Exact optimum over all left-deep orders. size(S) depends only on the set S, so
    dp[S] = min_{r in S} dp[S \\ r] + size(S), O(2^n n)."""
    n = q.n
    size = {}
    dp: dict[int, float] = {}
    parent: dict[int, int] = {}
    for mask in range(1, 1 << n):
        members = tuple(i for i in range(n) if mask >> i & 1)
        size[mask] = intermediate_size(q, members) if len(members) >= 2 else 0.0
    for mask in range(1, 1 << n):
        if mask & (mask - 1) == 0:
            dp[mask] = 0.0; parent[mask] = -1; continue
        best, arg = float("inf"), -1
        for r in range(n):
            if mask >> r & 1:
                v = dp[mask ^ (1 << r)] + size[mask]
                if v < best:
                    best, arg = v, r
        dp[mask], parent[mask] = best, arg
    full = (1 << n) - 1
    order = []
    mask = full
    while mask:
        r = parent[mask]
        if r < 0:
            r = int(np.log2(mask))
        order.append(r); mask ^= (1 << r)
    order = order[::-1]
    return dp[full], order


def brute_force(q: Query) -> tuple[float, tuple[int, ...]]:
    best = min(((c_out(q, p), p) for p in itertools.permutations(range(q.n))), key=lambda t: t[0])
    return best


def greedy(q: Query) -> list[int]:
    """Smallest-intermediate-first: start with the smallest relation, then repeatedly append the
    relation that minimises the next intermediate size (the classic greedy of many optimisers)."""
    n = q.n
    order = [int(np.argmin(q.card))]
    remaining = set(range(n)) - set(order)
    while remaining:
        r = min(remaining, key=lambda s: intermediate_size(q, order + [s]))
        order.append(r); remaining.discard(r)
    return order


def genetic(q: Query, seed: int = 0, pop: int = 50, gens: int = 30, p_mut: float = 0.2) -> list[int]:
    """GEQO-style genetic algorithm (PostgreSQL's fallback for large joins): order crossover + swap mutation."""
    rng = np.random.default_rng(seed)
    n = q.n
    P = [list(rng.permutation(n)) for _ in range(pop)]
    fit = np.array([c_out(q, p) for p in P])

    def ox(a, b):
        i, j = sorted(rng.choice(n, 2, replace=False))
        child = [-1] * n
        child[i:j + 1] = a[i:j + 1]
        fill = [x for x in b if x not in child]
        k = 0
        for t in range(n):
            if child[t] == -1:
                child[t] = fill[k]; k += 1
        return child

    for _ in range(gens):
        idx = np.argsort(fit)
        elite = [P[i] for i in idx[: max(2, pop // 5)]]
        children = []
        while len(children) < pop - len(elite):
            a, b = elite[rng.integers(len(elite))], elite[rng.integers(len(elite))]
            c = ox(a, b)
            if rng.random() < p_mut:
                i, j = rng.choice(n, 2, replace=False); c[i], c[j] = c[j], c[i]
            children.append(c)
        P = elite + children
        fit = np.array([c_out(q, p) for p in P])
    return [int(x) for x in P[int(np.argmin(fit))]]
