"""Decoders under comparison.

(a) MWPM via PyMatching (Higgott & Gidney, "Sparse Blossom", arXiv:2303.15933) built from the
    circuit's detector error model — the QEC reference decoder, structure-aware (it uses the
    decoding graph derived from the noise model), not a generic tabular classifier.
(b)-(e) generic off-the-shelf scikit-learn tabular classifiers with zero QEC-specific structure:
    logistic regression, gradient-boosted trees, k-NN, and a small MLP.
(f) two trivial baselines: majority-class, and "parity of all detectors" (a single hand-built
    feature, to check whether the naive linear-over-GF(2) signal is informative at all).
(g) a hybrid: gradient boosting on [detector bits, MWPM prediction] — does a generic model add
    anything on top of the reference decoder's own output?
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pymatching
import stim
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

KNN_TRAIN_CAP = 20_000
MLP_HIDDEN = (128, 128)
HGB_MAX_ITER = 200


def _fit_predict(clf, X_train, y_train, X_test) -> dict:
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    t1 = time.perf_counter()
    pred = clf.predict(X_test)
    t2 = time.perf_counter()
    n_test = max(len(X_test), 1)
    return {
        "pred": np.asarray(pred).astype(np.uint8),
        "train_time_s": t1 - t0,
        "decode_time_per_sample_s": (t2 - t1) / n_test,
        "model": clf,
    }


def _majority(obs_train, n_test: int) -> dict:
    t0 = time.perf_counter()
    majority = int(round(float(obs_train.mean()))) if len(obs_train) else 0
    t1 = time.perf_counter()
    pred = np.full(n_test, majority, dtype=np.uint8)
    t2 = time.perf_counter()
    return {
        "pred": pred,
        "train_time_s": t1 - t0,
        "decode_time_per_sample_s": (t2 - t1) / max(n_test, 1),
    }


def _parity(det_test) -> dict:
    t0 = time.perf_counter()
    pred = (det_test.sum(axis=1) % 2).astype(np.uint8)
    t1 = time.perf_counter()
    return {
        "pred": pred,
        "train_time_s": 0.0,
        "decode_time_per_sample_s": (t1 - t0) / max(len(det_test), 1),
    }


def _knn(det_train, obs_train, det_test, seed: int, cap: int = KNN_TRAIN_CAP) -> dict:
    rng = np.random.default_rng(seed)
    if len(det_train) > cap:
        idx = rng.choice(len(det_train), size=cap, replace=False)
        det_train, obs_train = det_train[idx], obs_train[idx]
    clf = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    return _fit_predict(clf, det_train, obs_train, det_test)


def make_classifiers(seed: int) -> dict:
    """(b), (c), (e): generic classifiers that take the raw detector-bit vector as-is."""
    return {
        "logreg": LogisticRegression(max_iter=2000, random_state=seed),
        "hgb": HistGradientBoostingClassifier(max_iter=HGB_MAX_ITER, early_stopping=True, random_state=seed),
        "mlp": MLPClassifier(
            hidden_layer_sizes=MLP_HIDDEN, max_iter=HGB_MAX_ITER, early_stopping=True, random_state=seed
        ),
    }


def fit_predict_hgb(X_train, y_train, X_test, seed: int) -> dict:
    """Gradient boosting fit/predict, exposed standalone for the learning-curve sweep.

    `early_stopping=True` is forced explicitly (sklearn's default only turns it on
    automatically above 10k samples) so that small-N points on the learning curve, and the
    unit tests, don't pay for the full `max_iter` boosting rounds on data too small to need
    them.
    """
    clf = HistGradientBoostingClassifier(max_iter=HGB_MAX_ITER, early_stopping=True, random_state=seed)
    return _fit_predict(clf, X_train, y_train, X_test)


def run_decoders(
    circuit: stim.Circuit,
    det_train: np.ndarray,
    obs_train: np.ndarray,
    det_test: np.ndarray,
    obs_test: np.ndarray,
    seed: int,
) -> dict:
    """Run every decoder in the comparison; return {name: {"pred", "train_time_s",
    "decode_time_per_sample_s"}}."""
    out: dict[str, dict] = {}

    # (a) MWPM reference, built once from the circuit's detector error model.
    t0 = time.perf_counter()
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    t1 = time.perf_counter()
    mwpm_pred_train = matching.decode_batch(det_train)[:, 0].astype(np.uint8)
    t2 = time.perf_counter()
    mwpm_pred_test = matching.decode_batch(det_test)[:, 0].astype(np.uint8)
    t3 = time.perf_counter()
    out["mwpm"] = {
        "pred": mwpm_pred_test,
        "train_time_s": t1 - t0,  # DEM construction + matching-graph build ("training" analogue)
        "decode_time_per_sample_s": (t3 - t2) / max(len(det_test), 1),
    }

    # (f) trivial baselines
    out["majority"] = _majority(obs_train, len(obs_test))
    out["parity"] = _parity(det_test)

    # (b), (c), (e) generic classifiers on raw detector bits
    for name, clf in make_classifiers(seed).items():
        out[name] = _fit_predict(clf, det_train, obs_train, det_test)

    # (d) k-NN, training set capped for tractability
    out["knn"] = _knn(det_train, obs_train, det_test, seed)

    # (g) hybrid: detector bits + MWPM's own prediction as an extra feature
    x_train = np.hstack([det_train, mwpm_pred_train.reshape(-1, 1)])
    x_test = np.hstack([det_test, mwpm_pred_test.reshape(-1, 1)])
    out["hybrid_hgb"] = fit_predict_hgb(x_train, obs_train, x_test, seed)

    return out
