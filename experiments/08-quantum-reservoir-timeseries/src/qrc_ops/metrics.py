"""Metrics: NRMSE, Jaeger memory capacity, event-level and point-adjusted anomaly F1,
and the simulability audit quantities (effective rank)."""
from __future__ import annotations

import numpy as np


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE normalised by the standard deviation of the target (1.0 = predicting the mean)."""
    y_true = np.asarray(y_true, float).reshape(-1)
    y_pred = np.asarray(y_pred, float).reshape(-1)
    var = np.var(y_true)
    if var <= 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2) / var))


def r2_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Squared Pearson correlation (the r^2 used in Jaeger's memory capacity)."""
    y_true = np.asarray(y_true, float).reshape(-1)
    y_pred = np.asarray(y_pred, float).reshape(-1)
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    return float(np.clip(r * r, 0.0, 1.0))


def effective_rank(X: np.ndarray, tol: float = 1e-12) -> float:
    """exp(Shannon entropy of the normalised singular-value spectrum) (Roy & Vetterli 2007)."""
    X = np.asarray(X, float)
    X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > tol]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


# ------------------------------------------------------------------ anomaly detection
def residual_zscores(residual_train: np.ndarray, residual_test: np.ndarray) -> np.ndarray:
    """Robust z-scores of test residuals against the train residual distribution.

    Uses median / MAD (scaled by 1.4826) so that the incidents present in the training
    window cannot inflate the threshold.
    """
    r_tr = np.asarray(residual_train, float)
    med = float(np.median(r_tr))
    mad = float(np.median(np.abs(r_tr - med))) * 1.4826
    if mad < 1e-12:
        mad = float(np.std(r_tr)) or 1.0
    return (np.asarray(residual_test, float) - med) / mad


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) intervals of True runs."""
    mask = np.asarray(mask, bool)
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i)); start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def event_scores(flags: np.ndarray, windows: list[tuple[int, int]],
                 tolerance: int = 0) -> dict:
    """Event-level precision / recall / F1.

    A ground-truth window counts as detected (TP) if at least one flag falls inside it
    (optionally widened by ``tolerance`` on each side). A predicted run counts as a
    false positive if it overlaps no ground-truth window. Precision is over predicted
    runs, recall over ground-truth windows -- the convention used in the time-series
    anomaly-detection literature to avoid rewarding long contiguous alarms.
    """
    flags = np.asarray(flags, bool)
    runs = contiguous_runs(flags)
    wins = [(max(0, a - tolerance), b + tolerance) for a, b in windows]

    def overlaps(r, w):
        return r[0] < w[1] and w[0] < r[1]

    tp_events = sum(1 for w in wins if any(overlaps(r, w) for r in runs))
    matched_runs = sum(1 for r in runs if any(overlaps(r, w) for w in wins))
    fp_runs = len(runs) - matched_runs
    precision = matched_runs / len(runs) if runs else 0.0
    recall = tp_events / len(wins) if wins else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "n_predicted_runs": len(runs), "n_true_events": len(wins),
            "n_detected_events": int(tp_events), "n_false_alarm_runs": int(fp_runs),
            "n_flagged_points": int(flags.sum())}


def point_adjusted_scores(flags: np.ndarray, labels: np.ndarray) -> dict:
    """Point-adjusted precision/recall/F1 (Xu et al. WWW'18 protocol).

    If any point inside a ground-truth segment is flagged, the whole segment is counted
    as correctly detected; point-wise scores are then computed. Widely reported, widely
    criticised as optimistic -- given here next to the event-level numbers so the two
    can be compared.
    """
    flags = np.asarray(flags, bool).copy()
    labels = np.asarray(labels, bool)
    for a, b in contiguous_runs(labels):
        if flags[a:b].any():
            flags[a:b] = True
    tp = int(np.sum(flags & labels))
    fp = int(np.sum(flags & ~labels))
    fn = int(np.sum(~flags & labels))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"pa_precision": float(precision), "pa_recall": float(recall), "pa_f1": float(f1),
            "tp": tp, "fp": fp, "fn": fn}
