"""Classical baselines: greedy set-cover heuristic + 1-flip local-search repair."""
from __future__ import annotations

import numpy as np

from qcore.qubo import QUBO

from .data import Instance, coverage_matrix


def exact_solve(qubo: QUBO) -> tuple[float, np.ndarray]:
    """Exact ground state via the Hamiltonian diagonal (vectorised, feasible up to ~24 qubits;
    much faster than QUBO.bruteforce()'s Python loop). Cross-checked against QUBO.bruteforce()
    in tests/test_encoding.py."""
    H = qubo.to_hamiltonian()
    E = H.diagonal()
    k = int(np.argmin(E))
    bits = format(k, f"0{qubo.n}b")
    x = np.array([int(c) for c in bits])
    return float(E[k]), x


def greedy_select(instance: Instance, lam_f: float) -> np.ndarray:
    """Greedy TCS baseline: repeatedly pick the unselected test that maximises
    (newly covered requirements) / (cost + lam_f * flakiness) until every requirement is
    covered. This is the classical "weighted greedy set cover" heuristic applied with the
    same per-test weight the QUBO penalises tests by, so it is a fair baseline for the
    coverage+cost+flakiness objective (it does not, however, account for the redundancy
    term mu -- see README S6 for the consequence)."""
    n, r = instance.n_tests, instance.n_requirements
    A = coverage_matrix(instance).astype(bool)  # (R, N)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])

    covered = np.zeros(r, dtype=bool)
    selected = np.zeros(n, dtype=int)
    remaining = set(range(n))
    while not covered.all() and remaining:
        best_i, best_score = None, -1.0
        for i in remaining:
            new_cov = int(A[~covered, i].sum())
            if new_cov <= 0:
                continue
            score = new_cov / weights[i]
            if score > best_score:
                best_score, best_i = score, i
        if best_i is None:
            break  # cannot happen: generate_instance() guarantees every requirement is coverable
        selected[best_i] = 1
        covered |= A[:, best_i]
        remaining.discard(best_i)
    return selected


def local_search_repair(qubo: QUBO, x0, max_sweeps: int = 10) -> np.ndarray:
    """1-flip local search on the QUBO energy landscape: each sweep flips whichever single
    bit improves the energy the most, repeated until a sweep makes no improving flip (or
    max_sweeps is hit). Used to repair the best sampled QAOA bitstring into a realistic
    hybrid quantum+classical result."""
    x = np.asarray(x0, dtype=int).copy()
    n = qubo.n
    e = qubo.energy(x)
    for _ in range(max_sweeps):
        best_i, best_e = None, e
        for i in range(n):
            x2 = x.copy()
            x2[i] ^= 1
            e2 = qubo.energy(x2)
            if e2 < best_e - 1e-12:
                best_e, best_i = e2, i
        if best_i is None:
            break
        x[best_i] ^= 1
        e = best_e
    return x


# ----------------------------------------------------------------------------- real-objective tools
# The QUBO's squared coverage penalty is a proxy. The quantity a practitioner minimises is
#     real_objective(x) = sum_i x_i (c_i + lam_f f_i)   subject to   A x >= 1  (every requirement covered)
# Everything below is evaluated on that objective so that all methods are compared on equal terms.

def real_objective(instance: Instance, x, lam_f: float) -> float:
    x = np.asarray(x, dtype=float)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    return float(weights @ x)


def coverage_repair(instance: Instance, x0, lam_f: float) -> tuple[np.ndarray, int]:
    """Make a selection feasible with the greedy rule, then prune redundant tests.
    Returns (x_repaired, number_of_tests_added). x_repaired is feasible by construction."""
    A = coverage_matrix(instance).astype(bool)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    x = np.asarray(x0, dtype=int).copy()
    covered = A[:, x.astype(bool)].any(axis=1) if x.any() else np.zeros(A.shape[0], dtype=bool)
    added = 0
    while not covered.all():
        gain = A[~covered].sum(axis=0) / weights
        gain[x.astype(bool)] = -1.0
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        x[i] = 1; covered |= A[:, i]; added += 1
    # prune: drop the heaviest test whose removal keeps feasibility, repeat
    improved = True
    while improved:
        improved = False
        cov_count = A[:, x.astype(bool)].sum(axis=1)
        for i in np.argsort(-weights):
            if x[i] and np.all(cov_count - A[:, i] >= 1):
                x[i] = 0; cov_count = cov_count - A[:, i]; improved = True
                break
    return x, added


def true_optimum(instance: Instance, lam_f: float, chunk: int = 1 << 16) -> tuple[float, np.ndarray]:
    """Exact minimum of the real objective over all feasible selections (brute force, N <= 22)."""
    n, r = instance.n_tests, instance.n_requirements
    if n > 22:
        raise ValueError("true_optimum limited to 22 tests")
    A = coverage_matrix(instance).astype(np.uint8)          # (R, N)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    best, bx = np.inf, None
    for start in range(0, 1 << n, chunk):
        idx = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        X = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)   # (chunk, N), bit j = test j
        feas = (X @ A.T >= 1).all(axis=1)
        if not feas.any():
            continue
        obj = X[feas].astype(float) @ weights
        k = int(np.argmin(obj))
        if obj[k] < best:
            best, bx = float(obj[k]), X[feas][k].astype(int)
    return best, bx
