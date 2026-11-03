"""Initial-layout QUBO: one-hot quadratic assignment of n logical onto P physical qubits.

x_{i,p} = 1 iff logical i sits on physical p; variable index i * P + p.

    E(x) = sum_{i<j} W_ij sum_{p != q} D_pq x_{ip} x_{jq}                (layout cost: weighted hop distance)
         + A sum_i (1 - sum_p x_{ip})^2                                  (each logical exactly once)
         + B sum_p sum_{i<j} x_{ip} x_{jp}                               (each physical at most once)

Penalty bound (`safe_penalty`): with A = B > max_i (sum_j W_ij) * diam(D), every infeasible x can be improved by a
feasible move (drop a duplicate assignment, move a colliding logical to a free physical, or place an unplaced one),
so the global minimum is a feasible layout and equals the quadratic-assignment optimum. Tests check this by brute
force at <= 24 variables.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from qcore.qubo import QUBO


def safe_penalty(W: np.ndarray, D: np.ndarray) -> float:
    return float(W.sum(axis=1).max() * D.max() + 1.0)


def build_layout_qubo(W: np.ndarray, D: np.ndarray, lam: float | None = None, lam_collision: float | None = None) -> QUBO:
    n, P = W.shape[0], D.shape[0]
    if n > P:
        raise ValueError("more logical than physical qubits")
    A = safe_penalty(W, D) if lam is None else float(lam)
    B = A if lam_collision is None else float(lam_collision)
    D0 = D.astype(float).copy()
    np.fill_diagonal(D0, 0.0)
    Q = np.kron(np.triu(W, 1), D0)                                     # i < j blocks: W_ij D_pq
    onehot = 2.0 * np.triu(np.ones((P, P)), 1) - np.eye(P)             # (1 - s)^2 = 1 - s + 2 sum_{p<p'}
    Q += np.kron(np.eye(n), A * onehot)
    Q += np.kron(np.triu(np.ones((n, n)), 1), B * np.eye(P))           # collisions
    labels = [f"x[{i},{p}]" for i in range(n) for p in range(P)]
    return QUBO(Q, A * n, labels)


def layout_to_x(layout, P: int) -> np.ndarray:
    n = len(layout)
    x = np.zeros(n * P, dtype=np.int8)
    for i, p in enumerate(layout):
        x[i * P + int(p)] = 1
    return x


def is_feasible(x: np.ndarray, n: int, P: int) -> bool:
    X = np.asarray(x).reshape(n, P)
    return bool((X.sum(axis=1) == 1).all() and (X.sum(axis=0) <= 1).all())


def decode_feasible(x: np.ndarray, n: int, P: int) -> np.ndarray | None:
    if not is_feasible(x, n, P):
        return None
    return np.asarray(x).reshape(n, P).argmax(axis=1)


def repair(x: np.ndarray, n: int, P: int) -> np.ndarray:
    """Maximum-overlap repair: the injective layout that keeps as many set bits as possible (Hungarian on -x).
    Feasible samples are returned unchanged. Deliberately objective-blind (ties broken by index), so the repaired
    quality is the sampler's, not a hidden layout heuristic's."""
    X = np.asarray(x, float).reshape(n, P)
    r, c = linear_sum_assignment(-X)
    lay = np.empty(n, dtype=np.int64)
    lay[r] = c
    return lay


def layout_cost(layout, W: np.ndarray, D: np.ndarray) -> float:
    lay = np.asarray(layout)
    return float(0.5 * (W * D[np.ix_(lay, lay)]).sum())


def sa_reads(qubo: QUBO, num_reads: int, seed: int, num_sweeps: int = 1000) -> tuple[np.ndarray, np.ndarray, float]:
    """All reads of dwave-neal SA on the QUBO (qcore's `QUBO.solve_sa` uses the same sampler and BQM but returns
    only the best read; the audit needs every read). Returns (samples [R, N], energies [R], seconds)."""
    import dimod
    import neal
    Qs = np.triu(qubo.Q) + np.tril(qubo.Q, -1).T
    t0 = time.perf_counter()
    bqm = dimod.BinaryQuadraticModel(Qs, "BINARY")
    bqm.offset = qubo.offset
    ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=num_reads, seed=seed, num_sweeps=num_sweeps)
    dt = time.perf_counter() - t0
    X = np.asarray(ss.record.sample, dtype=np.int8)
    order = [ss.variables.index(i) for i in range(qubo.n)]
    X = X[:, order]
    E = np.asarray(ss.record.energy, float)
    return X, E, dt
