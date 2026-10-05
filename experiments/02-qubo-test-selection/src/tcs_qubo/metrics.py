"""Per-selection metrics shared by every method (exact, SA, greedy, QAOA, QAOA+repair)."""
from __future__ import annotations

import numpy as np

from .data import Instance, coverage_matrix, FLAKY_THRESHOLD


def coverage_fraction(instance: Instance, x) -> float:
    A = coverage_matrix(instance)
    x = np.asarray(x, dtype=float)
    return float(((A @ x) > 0).mean())


def is_feasible(instance: Instance, x) -> bool:
    A = coverage_matrix(instance)
    x = np.asarray(x, dtype=float)
    return bool(np.all(A @ x >= 1))


def n_flaky_selected(instance: Instance, x, threshold: float = FLAKY_THRESHOLD) -> int:
    x = np.asarray(x, dtype=int)
    return int(sum(1 for t, xi in zip(instance.tests, x) if xi and t.flakiness > threshold))


def n_selected(x) -> int:
    return int(np.asarray(x, dtype=int).sum())


def raw_cost(instance: Instance, x) -> float:
    x = np.asarray(x, dtype=int)
    return float(sum(t.cost for t, xi in zip(instance.tests, x) if xi))


def bitstring_to_x(b: str) -> np.ndarray:
    return np.array([int(c) for c in b])


def p_feasible_from_counts(instance: Instance, counts: dict[str, int]) -> float:
    """Fraction of sampled shots (weighted by count) whose bitstring achieves full coverage."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    good = 0
    for b, c in counts.items():
        if is_feasible(instance, bitstring_to_x(b)):
            good += c
    return good / total


def obj_ratio(e_exact: float, e_method: float) -> float:
    """Minimisation approximation ratio OPT/ALG in (0, 1]; 1.0 = optimal. Both energies include
    the QUBO offset, so this is well-defined whenever e_exact > 0 (always true here: costs > 0)."""
    if e_method <= 0:
        return 1.0
    return float(min(1.0, e_exact / e_method))
