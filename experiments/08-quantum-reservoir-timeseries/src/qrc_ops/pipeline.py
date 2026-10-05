"""Train/test protocol shared by the QRC and every baseline.

Single linear readout everywhere: StandardScaler -> Ridge, alpha selected by
``RidgeCV`` (efficient leave-one-out generalised cross-validation) on the *training*
window only. Washout steps are discarded from fitting AND from scoring so that the
transient of a stateful reservoir never enters the numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import effective_rank, nrmse, r2_corr

ALPHAS = np.logspace(-8, 3, 23)


@dataclass(frozen=True)
class Splits:
    washout: int
    n_train: int
    n_test: int

    @property
    def total(self) -> int:
        return self.washout + self.n_train + self.n_test

    @property
    def train_idx(self) -> np.ndarray:
        return np.arange(self.washout, self.washout + self.n_train)

    @property
    def test_idx(self) -> np.ndarray:
        return np.arange(self.washout + self.n_train, self.total)

    def as_dict(self) -> dict:
        return {"washout": self.washout, "n_train": self.n_train, "n_test": self.n_test}


def shifted_target(y: np.ndarray, horizon: int) -> np.ndarray:
    """Target at t is y[t + horizon]; the last ``horizon`` entries become NaN."""
    y = np.asarray(y, float).reshape(-1)
    out = np.full(len(y), np.nan)
    if horizon > 0:
        out[:len(y) - horizon] = y[horizon:]
    else:
        out[:] = y
    return out


def fit_readout(X: np.ndarray, y: np.ndarray, sp: Splits, alphas=ALPHAS) -> dict:
    """Fit the ridge readout on the train window, score on the test window."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    tr = sp.train_idx[~np.isnan(y[sp.train_idx])]
    te = sp.test_idx[~np.isnan(y[sp.test_idx])]
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    model.fit(X[tr], y[tr])
    pred_tr = model.predict(X[tr])
    pred_te = model.predict(X[te])
    return {
        "nrmse_test": nrmse(y[te], pred_te),
        "nrmse_train": nrmse(y[tr], pred_tr),
        "r2_test": r2_corr(y[te], pred_te),
        "alpha": float(model[-1].alpha_),
        "n_features": int(X.shape[1]),
        "effective_rank_train": effective_rank(X[tr]),
        "_y_true": y[te], "_y_pred": pred_te, "_idx": te,
        "_resid_train": y[tr] - pred_tr, "_resid_test": y[te] - pred_te,
    }


def public(d: dict) -> dict:
    """Strip the arrays (leading underscore) before JSON serialisation."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def memory_capacity(X: np.ndarray, u: np.ndarray, sp: Splits, k_max: int = 20,
                    alphas=ALPHAS) -> dict:
    """Jaeger's linear short-term memory capacity MC = sum_k r^2(u_{t-k}, yhat_k(t)).

    One ridge readout per delay k, trained on the train window, r^2 measured on the
    held-out test window (Jaeger 2001, GMD Report 152). Upper-bounded by the number of
    linearly independent reservoir observables.
    """
    u = np.asarray(u, float).reshape(-1)
    curve, alpha_used = [], []
    for k in range(1, k_max + 1):
        target = np.full(len(u), np.nan)
        target[k:] = u[:len(u) - k]
        res = fit_readout(X, target, sp, alphas)
        curve.append(r2_corr(res["_y_true"], res["_y_pred"]))
        alpha_used.append(res["alpha"])
    return {"mc": float(np.sum(curve)), "curve": [float(c) for c in curve],
            "k_max": k_max, "alphas": alpha_used}


def validation_split(sp: Splits, frac: float = 0.25) -> Splits:
    """Inner split: the last ``frac`` of the training window becomes a validation set.

    Used to choose hyper-parameters (reservoir seed, ESN spectral radius, ...) without
    ever touching the test window. Identical protocol for every model.
    """
    n_val = max(1, int(round(frac * sp.n_train)))
    return Splits(washout=sp.washout, n_train=sp.n_train - n_val, n_test=n_val)


def select_features(build, grid: list[dict], y: np.ndarray, sp: Splits) -> dict:
    """Pick the hyper-parameters with the lowest validation NRMSE; return their features.

    ``build(**params)`` must return a full-length feature matrix (or any object with a
    ``.features`` attribute, e.g. a QRCTrace).
    """
    inner = validation_split(sp)
    best = None
    for params in grid:
        obj = build(**params)
        X = getattr(obj, "features", obj)
        v = fit_readout(X, y, inner)["nrmse_test"]
        if best is None or v < best["val_nrmse"]:
            best = {"val_nrmse": float(v), "params": dict(params), "obj": obj, "X": X}
    best["grid_size"] = len(grid)
    return best
