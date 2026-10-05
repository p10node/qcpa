"""Classical one-class baselines and the metric helpers (bootstrap CIs via ``qcore.stats``)."""
from __future__ import annotations

import time

import numpy as np
from qcore.stats import bootstrap_ci
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

__all__ = ["fit_baselines", "median_gamma", "metric_block", "auc_ci", "per_type_auc", "f1_at"]

#: bandwidth multipliers around the median heuristic -- four orders of magnitude
#: (lesson from experiments/07: the median default can score *below* chance).
RBF_MULTIPLIERS = (0.01, 0.1, 1.0, 10.0, 100.0)


def median_gamma(X: np.ndarray, n_max: int = 800, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_max, len(X)), replace=False)
    Z = X[idx]
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    med = np.median(d2[np.triu_indices(len(Z), 1)])
    return float(1.0 / med) if med > 0 else 1.0


# ---------------------------------------------------------------------------------------
def fit_baselines(X_tr: np.ndarray, X_te: np.ndarray, seed: int = 0, tag: str = "") -> dict:
    """Fit every classical detector on benign ``X_tr``; return ``{name: dict}``.

    Each entry has ``train`` / ``test`` score arrays (larger = more anomalous), ``fit_s`` and
    ``score_s`` (wall-clock of scoring the whole test set).
    """
    out: dict[str, dict] = {}

    def add(name, fit_s, t0_score, s_tr, s_te, **extra):
        out[tag + name] = {"train": np.asarray(s_tr, float), "test": np.asarray(s_te, float),
                           "fit_s": float(fit_s), "score_s": float(time.perf_counter() - t0_score),
                           **extra}

    # Isolation Forest
    t = time.perf_counter()
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(X_tr)
    ft = time.perf_counter() - t; t = time.perf_counter()
    add("iforest", ft, t, -iso.score_samples(X_tr), -iso.score_samples(X_te))

    # one-class SVM, RBF, bandwidth swept over 4 orders of magnitude
    g0 = median_gamma(X_tr, seed=seed)
    for m in RBF_MULTIPLIERS:
        t = time.perf_counter()
        oc = OneClassSVM(kernel="rbf", gamma=g0 * m, nu=0.1).fit(X_tr)
        ft = time.perf_counter() - t; t = time.perf_counter()
        add(f"ocsvm_m{m:g}", ft, t, -oc.decision_function(X_tr), -oc.decision_function(X_te),
            gamma=float(g0 * m))

    # Gaussian mixture, 2..8 components, covariance type and k selected by BIC on the train set
    best, best_bic = None, np.inf
    t = time.perf_counter()
    for cov in ("full", "diag"):
        for k in range(2, 9):
            try:
                gm = GaussianMixture(n_components=k, covariance_type=cov, random_state=seed,
                                     reg_covar=1e-4, max_iter=200).fit(X_tr)
            except Exception:
                continue
            b = gm.bic(X_tr)
            if b < best_bic:
                best, best_bic = (gm, k, cov), b
    ft = time.perf_counter() - t; t = time.perf_counter()
    gm, k, cov = best
    add("gmm", ft, t, -gm.score_samples(X_tr), -gm.score_samples(X_te),
        n_components=int(k), covariance_type=cov, bic=float(best_bic))

    # kNN distance, k = 5
    t = time.perf_counter()
    nn = NearestNeighbors(n_neighbors=5).fit(X_tr)
    ft = time.perf_counter() - t; t = time.perf_counter()
    d_tr = nn.kneighbors(X_tr, n_neighbors=6)[0][:, 1:].mean(axis=1)
    add("knn5", ft, t, d_tr, nn.kneighbors(X_te)[0].mean(axis=1))

    # PCA reconstruction error (components explaining 95 % of benign variance)
    t = time.perf_counter()
    pca = PCA(n_components=0.95, svd_solver="full").fit(X_tr)
    ft = time.perf_counter() - t; t = time.perf_counter()
    rec = lambda Z: np.sum((Z - pca.inverse_transform(pca.transform(Z))) ** 2, axis=1)
    add("pca_recon", ft, t, rec(X_tr), rec(X_te), n_components=int(pca.n_components_))
    return out


# ---------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------
def _roc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def _pr_auc(y, s):
    from sklearn.metrics import average_precision_score
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, s))


def _boot(y, s, fn, n_boot, seed):
    """95 % bootstrap CI over test points, using ``qcore.stats.bootstrap_ci``."""
    idx = np.arange(len(y), dtype=float)

    def stat(sample):
        i = sample.astype(int)
        return fn(y[i], s[i])

    v, lo, hi = bootstrap_ci(idx, stat=stat, n_boot=n_boot, seed=seed)
    return float(v), float(lo), float(hi)


def f1_at(y, s, thr) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, (s > thr).astype(int), zero_division=0))


def metric_block(y, s_test, s_train, n_boot: int = 500, seed: int = 0, q: float = 95.0) -> dict:
    """ROC-AUC / PR-AUC / F1 with 95 % bootstrap CIs.

    The F1 threshold is unsupervised: the ``q``-th percentile of the *training* scores
    (a nominal 5 % false-positive rate), never tuned on the labels.
    """
    thr = float(np.percentile(s_train, q))
    a, alo, ahi = _boot(y, s_test, _roc_auc, n_boot, seed)
    p, plo, phi = _boot(y, s_test, _pr_auc, n_boot, seed)
    f, flo, fhi = _boot(y, s_test, lambda yy, ss: f1_at(yy, ss, thr), n_boot, seed)
    return {"roc_auc": a, "roc_auc_ci": [alo, ahi], "pr_auc": p, "pr_auc_ci": [plo, phi],
            "f1": f, "f1_ci": [flo, fhi], "threshold": thr}


def per_type_auc(types, y, s) -> dict:
    """ROC-AUC of each anomaly type against the benign test points only."""
    ben = types == "benign"
    out = {}
    for t in sorted(set(types[~ben])):
        m = ben | (types == t)
        out[t] = _roc_auc(y[m], s[m])
    return out
