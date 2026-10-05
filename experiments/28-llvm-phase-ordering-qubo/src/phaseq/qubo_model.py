"""One-hot permutation QUBO for a fitted surrogate: x_{p,s} = 1 iff pass p is in slot s (k^2 qubits).
precedence surrogate -> sum_{a<b} theta_ab sum_{s<s'} x_{a,s} x_{b,s'}   (quadratic)
position surrogate   -> sum_{p,s} theta_ps x_{p,s}                        (linear)
+ A * [sum_p (1 - sum_s x_ps)^2 + sum_s (1 - sum_p x_ps)^2],  A = (range of the surrogate over the training set) + 1."""
from __future__ import annotations
import itertools
import numpy as np
from qcore.qubo import QUBO


def var(p: int, s: int, k: int) -> int:
    return p * k + s


def build_qubo(theta: np.ndarray, k: int, model: str, A: float | None = None) -> tuple[QUBO, dict]:
    n = k * k
    Q = np.zeros((n, n))
    if model == "precedence":
        idx = 1
        for a in range(k):
            for b in range(a + 1, k):
                th = theta[idx]; idx += 1
                for s in range(k):
                    for s2 in range(k):
                        if s < s2:
                            i, j = var(a, s, k), var(b, s2, k)
                        elif s2 < s:
                            continue
                        else:
                            continue
                        Q[min(i, j), max(i, j)] += th
                # "b before a" contributes 0 (indicator complement is absorbed into the constant)
    else:
        for p in range(k):
            for s in range(k):
                Q[var(p, s, k), var(p, s, k)] += theta[1 + p * k + s]
    if A is None:
        rng_ = np.abs(theta[1:]).sum()
        A = float(rng_ + 1.0)
    M = np.zeros((2 * k, n))
    for p in range(k):
        for s in range(k):
            M[p, var(p, s, k)] = 1.0; M[k + s, var(p, s, k)] = 1.0
    q = QUBO(Q, float(theta[0]), [f"x[p{p},s{s}]" for p in range(k) for s in range(k)]).add_penalty(M, np.ones(2 * k), A)
    return q, {"n_vars": n, "A": A, "n_quadratic": int(np.count_nonzero(np.triu(Q, 1)))}


def decode(x, k: int) -> tuple[tuple | None, bool]:
    """Returns (permutation, is_valid_one_hot). Invalid -> greedy repair: assign passes to slots by
    descending x value, resolving conflicts by the next free slot."""
    X = np.asarray(x).reshape(k, k)
    valid = bool(np.all(X.sum(axis=1) == 1) and np.all(X.sum(axis=0) == 1))
    if valid:
        perm = [0] * k
        for p in range(k):
            perm[int(np.argmax(X[p]))] = p
        return tuple(perm), True
    perm = [None] * k; used = set()
    for p in range(k):
        for s in np.argsort(-X[p], kind="stable"):
            if s not in used and perm[s] is None:
                perm[int(s)] = p; used.add(int(s)); break
    for s in range(k):
        if perm[s] is None:
            perm[s] = next(p for p in range(k) if p not in perm)
    return tuple(perm), False


def perm_to_x(perm: tuple, k: int) -> np.ndarray:
    x = np.zeros(k * k)
    for s, p in enumerate(perm):
        x[var(p, s, k)] = 1.0
    return x
