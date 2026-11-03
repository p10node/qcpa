"""Classical controls. Every hyper-parameter is chosen on the training set only (closed-form leave-one-out for
the ridge models, 5-fold CV for kernel ridge and logistic regression)."""
from __future__ import annotations

import time
import warnings

import numpy as np

from .fourier import fourier_features, ridge_loo, omp_select, ols

RFF_SCALES = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])


def _as2d(X):
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def mse(a, b) -> float:
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def acc(score, y) -> float:
    return float(np.mean(np.where(np.asarray(score) >= 0, 1.0, -1.0) == y))


# ------------------------------------------------------------------------------- equal-spectrum Fourier models
def fourier_ridge(Xtr, ytr, Xte, F):
    """Ridge on [1, cos w.x, sin w.x] for every w in the QNN's accessible spectrum F (closed form, LOO lambda)."""
    t0 = time.perf_counter()
    Ptr, Pte = fourier_features(Xtr, F), fourier_features(Xte, F)
    w, lam, _ = ridge_loo(Ptr, ytr)
    return {"pred_te": Pte @ w, "pred_tr": Ptr @ w, "n_params": Ptr.shape[1], "lambda": lam, "train_s": time.perf_counter() - t0,
            "train_mse_ols": mse(Ptr @ ols(Ptr, ytr), ytr), "w": w}


def fourier_sparse(Xtr, ytr, Xte, F, k: int):
    """At most k features of the same spectrum, picked by orthogonal matching pursuit, then ridge (LOO lambda)."""
    t0 = time.perf_counter()
    Ptr, Pte = fourier_features(Xtr, F), fourier_features(Xte, F)
    sel = omp_select(Ptr, ytr, k)
    w, lam, _ = ridge_loo(Ptr[:, sel], ytr)
    return {"pred_te": Pte[:, sel] @ w, "pred_tr": Ptr[:, sel] @ w, "n_params": len(sel), "lambda": lam,
            "train_s": time.perf_counter() - t0, "selected": sel}


def rff_ridge(Xtr, ytr, Xte, D: int, rng):
    """D Gaussian random Fourier features + constant (D + 1 parameters); scale and lambda by LOO."""
    t0 = time.perf_counter(); Xtr, Xte = _as2d(Xtr), _as2d(Xte); d = Xtr.shape[1]
    Om = rng.standard_normal((d, D)); b = rng.uniform(0, 2 * np.pi, D)
    best = None
    for s in RFF_SCALES:
        Ptr = np.hstack([np.ones((len(Xtr), 1)), np.sqrt(2 / D) * np.cos(Xtr @ (Om / s) + b)])
        w, lam, loo = ridge_loo(Ptr, ytr)
        if best is None or loo < best[0]:
            best = (loo, s, w, lam)
    _, s, w, lam = best
    feat = lambda X: np.hstack([np.ones((len(X), 1)), np.sqrt(2 / D) * np.cos(X @ (Om / s) + b)])
    return {"pred_te": feat(Xte) @ w, "pred_tr": feat(Xtr) @ w, "n_params": D + 1, "scale": float(s), "lambda": lam,
            "train_s": time.perf_counter() - t0, "_feat": feat, "_w": w}


def rbf_krr(Xtr, ytr, Xte):
    """RBF kernel ridge, gamma over 5 decades x alpha over 6 decades, 5-fold CV on the training set."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold
    t0 = time.perf_counter(); Xtr, Xte = _as2d(Xtr), _as2d(Xte)
    gs = GridSearchCV(KernelRidge(kernel="rbf"), {"gamma": np.logspace(-3, 2, 11), "alpha": np.logspace(-6, 0, 7)},
                      cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error")
    gs.fit(Xtr, ytr)
    return {"pred_te": gs.predict(Xte), "pred_tr": gs.predict(Xtr), "n_params": len(Xtr), "gamma": float(gs.best_params_["gamma"]),
            "alpha": float(gs.best_params_["alpha"]), "train_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- classification
def logistic(Ptr, ytr, Pte):
    """L2 logistic regression, C over 10 values by 5-fold CV. Features include the constant column."""
    from sklearn.linear_model import LogisticRegressionCV
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegressionCV(Cs=np.logspace(-3, 3, 10), cv=5, max_iter=3000, fit_intercept=False).fit(Ptr, ytr)
    return {"score_te": m.decision_function(Pte), "score_tr": m.decision_function(Ptr), "n_params": Ptr.shape[1],
            "C": float(m.C_[0]), "train_s": time.perf_counter() - t0}


def logistic_fourier(Xtr, ytr, Xte, F, select: list[int] | None = None):
    Ptr, Pte = fourier_features(Xtr, F), fourier_features(Xte, F)
    if select is not None:
        Ptr, Pte = Ptr[:, select], Pte[:, select]
    return logistic(Ptr, ytr, Pte)


def logistic_rff(Xtr, ytr, Xte, D: int, rng):
    """Logistic regression on D Gaussian random Fourier features (scale chosen by the ridge LOO on +-1 labels)."""
    r = rff_ridge(Xtr, ytr, Xte, D, rng)
    return logistic(r["_feat"](_as2d(Xtr)), ytr, r["_feat"](_as2d(Xte))) | {"scale": r["scale"]}


def logistic_raw(Xtr, ytr, Xte):
    Xtr, Xte = _as2d(Xtr), _as2d(Xte)
    return logistic(np.hstack([np.ones((len(Xtr), 1)), Xtr]), ytr, np.hstack([np.ones((len(Xte), 1)), Xte]))
