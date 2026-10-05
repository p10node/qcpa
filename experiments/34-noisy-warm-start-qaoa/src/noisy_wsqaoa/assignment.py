"""3x3 assignment problem as a one-hot QUBO (9 qubits), its feasibility decoder, and classical baselines.

qcore's `QUBO.one_hot_assignment(cost, lam)` encodes only the row constraints (each item in exactly one slot); on its
own the problem separates into independent items and its minimiser need not be a permutation. The assignment
problem also needs every slot used exactly once, so the column constraints are added with `QUBO.add_penalty`
(same weight lam). Feasible = valid permutation matrix. Pattern follows exp26 (`regalloc_q/qubo_model.py`):
build the penalised QUBO, audit its exact minimiser by brute force, warm-start from a greedy one-hot vector."""
from __future__ import annotations
import itertools
import numpy as np
from qcore.qubo import QUBO


def random_costs(rng: np.random.Generator, m: int = 3, low: int = 1, high: int = 9) -> np.ndarray:
    return rng.integers(low, high + 1, size=(m, m)).astype(float)


def build_qubo(cost: np.ndarray, lam: float | None = None) -> tuple[QUBO, float]:
    """E(x) = sum_{i,s} cost[i,s] x_{i,s} + lam sum_i (1 - sum_s x_{i,s})^2 + lam sum_s (1 - sum_i x_{i,s})^2,
    variable index i*k + s. Default lam = max(cost) (audited: the brute-force minimiser is the optimal permutation)."""
    m, k = cost.shape
    lam = float(cost.max()) if lam is None else float(lam)
    q = QUBO.one_hot_assignment(cost, lam)
    A = np.zeros((k, m * k))
    for s in range(k):
        for i in range(m):
            A[s, i * k + s] = 1.0
    return q.add_penalty(A, np.ones(k), lam), lam


def bits_matrix(n: int) -> np.ndarray:
    """B[basis, q] = value of qubit q in basis state `basis` (big-endian, qubit 0 = most significant)."""
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int8)


def is_permutation(x, m: int = 3) -> bool:
    X = np.asarray(x).reshape(m, -1)
    return bool(np.all(X.sum(axis=1) == 1) and np.all(X.sum(axis=0) == 1))


def feasible_mask(m: int = 3) -> np.ndarray:
    """Boolean over all 2^(m*m) basis states: True iff the bitstring is a permutation matrix."""
    B = bits_matrix(m * m).reshape(-1, m, m)
    return np.all(B.sum(axis=2) == 1, axis=1) & np.all(B.sum(axis=1) == 1, axis=1)


def perm_to_x(perm, m: int = 3) -> np.ndarray:
    x = np.zeros(m * m, dtype=int)
    for i, s in enumerate(perm):
        x[i * m + s] = 1
    return x


def exact_assignment(cost: np.ndarray) -> tuple[float, list[tuple[int, ...]]]:
    """Optimal permutation(s) by enumeration of all m! assignments (m = 3: 6)."""
    m = cost.shape[0]
    vals = {perm: float(sum(cost[i, perm[i]] for i in range(m))) for perm in itertools.permutations(range(m))}
    best = min(vals.values())
    return best, [p for p, v in vals.items() if abs(v - best) < 1e-9]


def greedy_assignment(cost: np.ndarray) -> tuple[float, tuple[int, ...]]:
    """Items in index order, each takes its cheapest free slot."""
    m = cost.shape[0]; free = set(range(m)); perm = []
    for i in range(m):
        s = min(free, key=lambda j: (cost[i, j], j)); perm.append(s); free.remove(s)
    return float(sum(cost[i, perm[i]] for i in range(m))), tuple(perm)


def audit(qubo: QUBO, cost: np.ndarray) -> dict:
    """Brute force all 2^9 bitstrings: is the QUBO's exact minimiser a feasible, cost-optimal permutation?"""
    m = cost.shape[0]
    E = qubo.to_hamiltonian().diagonal()
    feas = feasible_mask(m)
    opt_cost, opt_perms = exact_assignment(cost)
    argmins = np.flatnonzero(E <= E.min() + 1e-9)
    B = bits_matrix(m * m)
    ok = all(feas[a] for a in argmins)
    costs = [float((B[a].reshape(m, m) * cost).sum()) for a in argmins]
    return {"n_argmin": int(len(argmins)), "argmin_feasible": bool(ok),
            "argmin_cost_optimal": bool(ok and all(abs(c - opt_cost) < 1e-9 for c in costs)),
            "min_energy": float(E.min()), "min_feasible_energy": float(E[feas].min()),
            "min_infeasible_energy": float(E[~feas].min()), "penalty_gap": float(E[~feas].min() - E[feas].min()),
            "n_feasible": int(feas.sum()), "optimal_cost": opt_cost, "n_optimal_perms": len(opt_perms)}
