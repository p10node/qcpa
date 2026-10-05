"""One-hot permutation QUBO for left-deep join ordering, decoding and repair.

x_{r,p} = 1 iff relation r sits at position p.  Variable index v = r*n + p.
  E(x) = A * sum_r (1 - sum_p x_{r,p})^2 + A * sum_p (1 - sum_r x_{r,p})^2        (genuine equality constraints)
       + sum_{p} sum_{r != s} w(r, s) x_{r,p} x_{s,p+1}                              (pairwise adjacency proxy)
The adjacency proxy w(r, s) = log(1 + |R_r ⋈ R_s|) is the standard "join ordering as TSP" approximation
(cf. Schönberger et al. SIGMOD 2023; Nayak et al. 2024): the true C_out depends on whole prefixes and is not
quadratic in x. The approximation gap is measured in run.py by ranking all n! permutations under both.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from qcore.qubo import QUBO
from .data import Query, intermediate_size


def adjacency_weight(q: Query, r: int, s: int) -> float:
    return math.log1p(intermediate_size(q, (r, s)))


def prefix_log_cost(q: Query, order) -> float:
    """sum_{k=2..n} log|prefix_k join| — the quadratic-expressible surrogate of C_out (geometric-mean proxy)."""
    total = 0.0
    for k in range(2, q.n + 1):
        total += math.log(intermediate_size(q, order[:k]))
    return total


def build_qubo(q: Query, variant: str = "prefix_log", penalty: float | None = None) -> QUBO:
    """variant='adjacency': TSP-like pairwise proxy sum_p w(r_p, r_{p+1}).
    variant='prefix_log': exact quadratic encoding of sum_k log|prefix_k| using y_{r,k} = sum_{p<=k} x_{r,p}
    (Schoenberger et al. SIGMOD 2023 / Nayak et al. 2024 use prefix-membership variables of this kind):
        log|prefix_k| = sum_r log|R_r| y_{r,k} + sum_{(i,j) in E} log f_ij y_{i,k} y_{j,k}
    which is quadratic in x since y is linear in x."""
    n = q.n
    N = n * n
    Q = np.zeros((N, N))
    if variant == "adjacency":
        W = np.array([[adjacency_weight(q, r, s) if r != s else 0.0 for s in range(n)] for r in range(n)])
        if penalty is None:
            penalty = 2.0 * W.max()
        for p in range(n - 1):
            for r in range(n):
                for s in range(n):
                    if r != s:
                        a, b = r * n + p, s * n + p + 1
                        Q[min(a, b), max(a, b)] += W[r, s]
    elif variant == "prefix_log":
        logc = np.log(q.card)
        for k in range(1, n):                      # prefix index k (0-based) covers positions 0..k, i.e. size k+1 >= 2
            for r in range(n):
                for p in range(k + 1):
                    Q[r * n + p, r * n + p] += logc[r]
            for (i, j), f in q.sel.items():
                lf = math.log(f)
                for pi in range(k + 1):
                    for pj in range(k + 1):
                        a, b = i * n + pi, j * n + pj
                        Q[min(a, b), max(a, b)] += lf
        if penalty is None:
            # violating a constraint must cost more than any achievable cost swing
            swing = float(sum(abs(logc)) * (n - 1) + sum(abs(math.log(f)) for f in q.sel.values()) * (n - 1))
            penalty = 1.5 * swing
    else:
        raise ValueError(variant)
    base = QUBO(Q, 0.0, labels=[f"x[{v // n},{v % n}]" for v in range(N)])
    # exactly-one per relation (rows of A) and per position
    A = np.zeros((2 * n, N))
    for r in range(n):
        for p in range(n):
            A[r, r * n + p] = 1.0
            A[n + p, r * n + p] = 1.0
    return base.add_penalty(A, np.ones(2 * n), penalty)


def order_to_x(order, n: int) -> np.ndarray:
    x = np.zeros(n * n, dtype=int)
    for p, r in enumerate(order):
        x[r * n + p] = 1
    return x


def x_to_order(x, n: int) -> list[int] | None:
    """Decode a one-hot matrix to a permutation; None if x is not a valid permutation."""
    M = np.asarray(x).reshape(n, n)
    if not (M.sum(axis=0) == 1).all() or not (M.sum(axis=1) == 1).all():
        return None
    return [int(np.argmax(M[:, p])) for p in range(n)]


def repair(x, n: int, rng: np.random.Generator | None = None) -> list[int]:
    """Nearest valid permutation: maximum-weight assignment on the one-hot matrix (Hungarian),
    with a tiny random tie-break so all-zero rows do not always map to the same position."""
    M = np.asarray(x, dtype=float).reshape(n, n)
    if rng is not None:
        M = M + 1e-3 * rng.random((n, n))
    rows, cols = linear_sum_assignment(-M)   # rows = relations, cols = positions
    order = [0] * n
    for r, p in zip(rows, cols):
        order[p] = int(r)
    return order


def penalty_value(qubo_obj: QUBO, q: Query) -> float:
    return 2.0 * max(adjacency_weight(q, r, s) for r in range(q.n) for s in range(q.n) if r != s)
