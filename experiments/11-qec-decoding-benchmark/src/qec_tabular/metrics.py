"""Scoring for syndrome-decoding classifiers.

LER (logical error rate) = P(pred != true observable flip) is the QEC-native metric: by
definition, it *is* the code's logical failure rate per memory experiment. We also report
balanced accuracy and MCC because the label is heavily imbalanced (mostly 0 at low p — see
`class_balance_*` in results.json): LER alone rewards a trivial "always predict 0" decoder
whenever p is small, since the physical error rate mostly determines how often y=1 occurs
regardless of decoder quality.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


def logical_error_rate(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) != np.asarray(y_pred)))


def bootstrap_ler_ci(y_true, y_pred, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05):
    """95% (or 1-alpha) percentile bootstrap CI on the logical error rate.

    Nonparametric resampling-with-replacement of a binary correctness vector of length n is
    *exactly* equivalent in distribution to Binomial(n, ler)/n (each resampled draw
    independently lands on a "wrong" example with probability `ler`), so we can sample the
    bootstrap distribution directly with `rng.binomial` instead of materialising an
    (n_boot, n) index matrix — exact, and O(n_boot) instead of O(n_boot * n).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0
    ler = float(np.mean(y_true != y_pred))
    rng = np.random.default_rng(seed)
    boot = rng.binomial(n, ler, size=n_boot) / n
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return ler, float(lo), float(hi)


def safe_mcc(y_true, y_pred) -> float:
    """Matthews correlation coefficient; 0.0 (undefined) when one side is constant."""
    try:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if len(set(y_true.tolist())) < 2 or len(set(y_pred.tolist())) < 2:
            return 0.0
        return float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        return 0.0


def score_decoder(y_true, y_pred, n_boot: int = 5000, seed: int = 0) -> dict:
    ler, lo, hi = bootstrap_ler_ci(y_true, y_pred, n_boot=n_boot, seed=seed)
    return {
        "ler": ler,
        "ler_ci_lo": lo,
        "ler_ci_hi": hi,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": safe_mcc(y_true, y_pred),
    }
