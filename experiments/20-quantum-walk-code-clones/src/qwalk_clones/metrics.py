"""Evaluation metrics with bootstrap CIs, plus the kernel-matrix diagnostics of experiment 07."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from qcore.stats import bootstrap_ci


def auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising F1 on the given (training) data."""
    cand = np.unique(s)
    if len(cand) > 400:
        cand = np.quantile(s, np.linspace(0, 1, 400))
    best, best_f1 = float(cand[0]), -1.0
    for t in cand:
        f = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f > best_f1:
            best, best_f1 = float(t), f
    return best


def f1_at(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    return float(f1_score(y, (s >= thr).astype(int), zero_division=0))


def ci(y: np.ndarray, s: np.ndarray, fn, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(point, lo, hi) 95 % bootstrap CI over *pairs*, via ``qcore.stats.bootstrap_ci``.

    The bootstrap resamples the index set, so both the labels and the scores move together.
    """
    y, s = np.asarray(y), np.asarray(s)
    point = float(fn(y, s))

    def stat(sample):
        i = np.asarray(sample, int)
        yy = y[i]
        if len(np.unique(yy)) < 2:
            return point
        return float(fn(yy, s[i]))

    _, lo, hi = bootstrap_ci(np.arange(len(y), dtype=float), stat=stat, n_boot=n_boot, seed=seed)
    return point, lo, hi


def roc_points(y: np.ndarray, s: np.ndarray, n: int = 200) -> tuple[list[float], list[float]]:
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int))
    return [float(v) for v in fpr[idx]], [float(v) for v in tpr[idx]]


# --------------------------------------------------------------------------- Gram diagnostics
def gram_spectrum(K: np.ndarray) -> np.ndarray:
    eigs = np.linalg.eigvalsh((K + K.T) / 2.0)
    eigs = np.clip(eigs[::-1], 0.0, None)
    tot = eigs.sum()
    return eigs / tot if tot > 0 else eigs


def effective_dimension(eigs_normalized: np.ndarray) -> float:
    denom = float(np.sum(eigs_normalized ** 2))
    return float(1.0 / denom) if denom > 0 else 0.0


def target_alignment(K: np.ndarray, T: np.ndarray) -> float:
    """Generalised kernel alignment <K, T>_F / (||K||_F ||T||_F) (Cristianini et al., NIPS 2001).

    ``T`` has +1 on known clone pairs, -1 on known non-clone pairs and 0 where the pair carries
    no label -- the pair-level analogue of ``y y^T`` when only a subset of pairs is labelled.
    """
    num = float(np.sum(K * T))
    den = float(np.linalg.norm(K, "fro") * np.linalg.norm(T, "fro"))
    return num / den if den > 0 else 0.0
