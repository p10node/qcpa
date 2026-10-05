"""One-class models (precomputed-kernel OneClassSVM + IsolationForest baseline) and evaluation
with bootstrap 95% CIs via qcore.stats.bootstrap_ci."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.svm import OneClassSVM

from qcore.stats import bootstrap_ci

NU = 0.1
N_BOOT = 500


@dataclass
class Metrics:
    auc_roc: float
    auc_roc_lo: float
    auc_roc_hi: float
    auc_pr: float
    auc_pr_lo: float
    auc_pr_hi: float
    f1: float
    f1_lo: float
    f1_hi: float
    n_test: int
    n_anomaly: int

    def to_dict(self) -> dict:
        return asdict(self)


def fit_ocsvm_precomputed(K_train: np.ndarray, nu: float = NU) -> OneClassSVM:
    model = OneClassSVM(kernel="precomputed", nu=nu)
    model.fit(K_train)
    return model


def fit_isolation_forest(X_train: np.ndarray, seed: int, nu: float = NU) -> IsolationForest:
    model = IsolationForest(random_state=seed, contamination=nu, n_estimators=200)
    model.fit(X_train)
    return model


def _bootstrap(y_true: np.ndarray, values: np.ndarray, stat, seed: int) -> tuple[float, float, float]:
    idx = np.arange(len(y_true), dtype=float)
    return bootstrap_ci(idx, stat=lambda ii: stat(y_true[ii.astype(int)], values[ii.astype(int)]), n_boot=N_BOOT, seed=seed)


def evaluate(y_true: np.ndarray, anomaly_score: np.ndarray, anomaly_pred: np.ndarray, seed: int = 0) -> Metrics:
    """y_true: 1 = anomaly, 0 = benign. anomaly_score: higher = more anomalous (continuous, for
    ROC/PR). anomaly_pred: 0/1 hard label at the model's own (nu-implied) decision boundary, for F1."""
    auc, auc_lo, auc_hi = _bootstrap(y_true, anomaly_score, lambda y, s: roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan"), seed)
    pr, pr_lo, pr_hi = _bootstrap(y_true, anomaly_score, lambda y, s: average_precision_score(y, s) if len(np.unique(y)) > 1 else float("nan"), seed)
    f1, f1_lo, f1_hi = _bootstrap(y_true, anomaly_pred, lambda y, p: f1_score(y, p, zero_division=0), seed)
    return Metrics(
        auc_roc=auc, auc_roc_lo=auc_lo, auc_roc_hi=auc_hi,
        auc_pr=pr, auc_pr_lo=pr_lo, auc_pr_hi=pr_hi,
        f1=f1, f1_lo=f1_lo, f1_hi=f1_hi,
        n_test=int(len(y_true)), n_anomaly=int(y_true.sum()),
    )


def ocsvm_scores(model: OneClassSVM, K_test_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (anomaly_score, anomaly_pred) where higher score = more anomalous."""
    score = -model.decision_function(K_test_train)
    pred = (model.predict(K_test_train) == -1).astype(int)
    return score, pred


def iforest_scores(model: IsolationForest, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    score = -model.score_samples(X_test)
    pred = (model.predict(X_test) == -1).astype(int)
    return score, pred
