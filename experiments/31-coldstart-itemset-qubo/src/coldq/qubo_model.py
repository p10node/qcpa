"""Surrogate QUBO (second-order inclusion-exclusion of coverage) with a cardinality penalty; decode + repair; audit."""
from __future__ import annotations
import itertools
import numpy as np
from qcore.qubo import QUBO
from .model import Instance


def build_qubo(inst: Instance, A: float | None = None) -> tuple[QUBO, dict]:
    a, o = inst.audiences(); I = inst.I
    Q = -np.diag(a) + np.triu(o, 1)
    if A is None:
        A = float(a.max() + 1.0)                       # adding/removing an item changes the surrogate by < a_max + overlaps <= 1
    q = QUBO(Q, 0.0, [f"x{i}" for i in range(I)]).add_penalty(np.ones((1, I)), np.array([float(inst.k)]), A)
    return q, {"n_vars": I, "A": A}


def raw_set(x) -> list[int]:
    return [int(i) for i in np.flatnonzero(np.asarray(x) > 0.5)]


def decode(x, inst: Instance) -> tuple[list[int], bool]:
    """Cardinality repair: drop the item whose removal costs the least coverage / add the item with the largest
    coverage gain until |S| = k (a greedy step, reported separately from the raw sample)."""
    S = raw_set(x); ok = len(S) == inst.k
    while len(S) > inst.k:
        S.remove(min(S, key=lambda i: inst.coverage(S) - inst.coverage([j for j in S if j != i])))
    while len(S) < inst.k:
        best = max((i for i in range(inst.I) if i not in S), key=lambda i: inst.coverage(S + [i]))
        S.append(int(best))
    return sorted(S), ok


def audit(inst: Instance, q: QUBO, opt: float, n_random: int = 2000, rng: np.random.Generator | None = None, max_subsets: int = 300_000) -> dict:
    """Over all (or many random) k-subsets: Spearman(surrogate, coverage); surrogate argmin's true coverage vs OPT;
    for I <= 22 also the global QUBO argmin (2^I diagonal)."""
    from math import comb
    from scipy.stats import spearmanr
    rng = rng or np.random.default_rng(0)
    if comb(inst.I, inst.k) <= max_subsets:
        subsets = list(itertools.combinations(range(inst.I), inst.k)); exhaustive = True
    else:
        subsets = [tuple(sorted(rng.choice(inst.I, inst.k, replace=False))) for _ in range(n_random)]; exhaustive = False
    sur = np.array([inst.surrogate(S) for S in subsets]); cov = np.array([inst.coverage(S) for S in subsets])
    best_sur = int(np.argmax(sur))
    # neighbourhood of the optimum: subsets at 1-2 swaps from the best subset seen (where the surrogate must be right)
    S0 = list(subsets[int(np.argmax(cov))]); nb = set()
    for _ in range(4 * n_random):                      # bounded attempts: small instances have few distinct neighbours
        if len(nb) >= n_random:
            break
        T = S0.copy()
        for _ in range(int(rng.integers(1, 3))):
            i = int(rng.integers(len(T))); j = int(rng.integers(inst.I))
            if j not in T:
                T[i] = j
        nb.add(tuple(sorted(T)))
    nb = list(nb); sur_nb = np.array([inst.surrogate(S) for S in nb]); cov_nb = np.array([inst.coverage(S) for S in nb])
    out = {"n_subsets": len(subsets), "exhaustive": exhaustive, "spearman": float(spearmanr(sur, cov).statistic) if len(set(cov)) > 1 else 1.0,
           "spearman_neighbourhood": float(spearmanr(sur_nb, cov_nb).statistic) if len(set(cov_nb)) > 1 else 1.0,
           "neighbourhood_argmax_ratio": float(cov_nb[int(np.argmax(sur_nb))] / opt) if opt > 0 else 1.0,
           "surrogate_argmax_coverage": float(cov[best_sur]), "surrogate_argmax_ratio": float(cov[best_sur] / opt) if opt > 0 else 1.0,
           "surrogate_argmax_is_optimal": bool(abs(cov[best_sur] - opt) < 1e-9), "frac_subsets_optimal": float(np.mean(np.abs(cov - opt) < 1e-9))}
    if q.n <= 22:
        E = q.to_hamiltonian().diagonal(); kmin = int(np.argmin(E)); bits = np.array([int(c) for c in format(kmin, f"0{q.n}b")])
        S = [i for i in range(q.n) if bits[i]]
        out.update({"global_argmin_cardinality_ok": len(S) == inst.k, "global_argmin_coverage": inst.coverage(S) if len(S) == inst.k else None,
                    "global_argmin_is_optimal": bool(len(S) == inst.k and abs(inst.coverage(S) - opt) < 1e-9), "global_min_energy": float(E[kmin])})
    return out
