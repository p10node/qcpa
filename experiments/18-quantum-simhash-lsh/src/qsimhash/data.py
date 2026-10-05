"""Synthetic datasets and angle-controlled random pairs. No network access at runtime
(EXPERIMENT_CONTRACT.md rule 7): the mixture-of-Gaussians set is generated in-process and
`load_digits` ships inside scikit-learn as bundled data (no download)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.datasets import load_digits, make_blobs
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

from .feature_maps import scale_to_angles


def mixture_of_gaussians(n_points: int, d: int = 50, n_components: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_blobs(n_samples=n_points, n_features=d, centers=n_components, cluster_std=3.0, random_state=seed)
    return X, y


def digits_dataset(n_points: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    ds = load_digits()
    X, y = ds.data.astype(float), ds.target
    if n_points is not None and n_points < len(X):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=n_points, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def pca_to_n(X: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, PCA]:
    p = PCA(n_components=n, random_state=seed)
    return p.fit_transform(X), p


def to_angles(X: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Global MinMax scale to [-1, 1] (fit on the whole set), then `scale_to_angles`."""
    Xs = MinMaxScaler(feature_range=(-1.0, 1.0)).fit_transform(X)
    return scale_to_angles(Xs, gamma)


def random_unit_vector(d: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=d)
    n = np.linalg.norm(v)
    return v / n if n > 0 else random_unit_vector(d, rng)


def angle_pair(d: int, theta: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors u, y in R^d with angle exactly `theta` between them (up to fp error).
    Components of a unit vector are automatically in [-1, 1], so these feed `scale_to_angles`
    directly without any further (data-dependent) rescaling -- this keeps the Q1 angle sweep
    independent of any dataset-fitted normaliser."""
    u = random_unit_vector(d, rng)
    w = rng.normal(size=d)
    w = w - (w @ u) * u
    wn = np.linalg.norm(w)
    w = w / wn if wn > 0 else random_unit_vector(d, rng)
    y = math.cos(theta) * u + math.sin(theta) * w
    y = y / np.linalg.norm(y)
    return u, y
