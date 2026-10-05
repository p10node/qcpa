"""Small statistics helpers for reproducible experiment reporting."""
from __future__ import annotations
import numpy as np


def bootstrap_ci(x, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def approx_ratio(energy: float, e_min: float, e_max: float) -> float:
    """(E_max - E)/(E_max - E_min) for minimisation; 1 = optimal."""
    return float((e_max - energy) / (e_max - e_min)) if e_max != e_min else 1.0


def success_probability(counts: dict[str, int], optimal: set[str]) -> float:
    tot = sum(counts.values())
    return sum(c for b, c in counts.items() if b in optimal) / tot
