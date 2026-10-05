"""Quadratic surrogates of the phase-ordering cost f(pi) over permutations pi of k passes.

precedence model:  f_hat(pi) = c + sum_{a<b} theta_ab * [pi puts a before b]      (1 + k(k-1)/2 parameters)
position model:    f_hat(pi) = c + sum_{p,s} theta_ps * [pass p in slot s]         (1 + k^2 parameters, rank-deficient)
Both are least-squares fits on a training set of evaluated orders; both are exactly representable as a QUBO over
one-hot slot variables (qubo_model.py), which is the point: a QUBO can only see pairwise order features."""
from __future__ import annotations
import itertools
import numpy as np


def perm_features(perm: tuple, k: int, model: str) -> np.ndarray:
    pos = {p: s for s, p in enumerate(perm)}
    if model == "precedence":
        return np.array([1.0] + [1.0 if pos[a] < pos[b] else 0.0 for a in range(k) for b in range(a + 1, k)])
    if model == "position":
        x = np.zeros(1 + k * k); x[0] = 1.0
        for s, p in enumerate(perm):
            x[1 + p * k + s] = 1.0
        return x
    raise ValueError(model)


def fit(train: dict[tuple, float], k: int, model: str) -> np.ndarray:
    X = np.array([perm_features(p, k, model) for p in train]); y = np.array(list(train.values()), float)
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return theta


def predict(theta: np.ndarray, perm: tuple, k: int, model: str) -> float:
    return float(perm_features(perm, k, model) @ theta)


def r2(theta, table: dict[tuple, float], k: int, model: str) -> float:
    y = np.array(list(table.values()), float)
    yh = np.array([predict(theta, p, k, model) for p in table])
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - yh) ** 2).sum()) / ss if ss > 0 else 1.0


def argmin_surrogate(theta, k: int, model: str) -> tuple:
    """Exact minimiser of the surrogate by enumeration (k! <= 5040 here)."""
    best, bp = np.inf, None
    for p in itertools.permutations(range(k)):
        v = predict(theta, p, k, model)
        if v < best - 1e-12:
            best, bp = v, p
    return bp


def spearman(theta, table: dict[tuple, float], k: int, model: str) -> float:
    from scipy.stats import spearmanr
    y = np.array(list(table.values()), float); yh = np.array([predict(theta, p, k, model) for p in table])
    if len(set(y)) < 2 or len(set(np.round(yh, 9))) < 2:
        return 1.0
    return float(spearmanr(y, yh).statistic)
