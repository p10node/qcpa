"""Client datasets: PCA-reduced sklearn digits (even vs odd) and a synthetic 2-class Gaussian, scaled to [0, pi]."""
from __future__ import annotations
import numpy as np


def digits_pca(d: int, seed: int = 0):
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    X, y = load_digits(return_X_y=True)
    Z = PCA(n_components=d, random_state=seed).fit_transform(X)
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    Z = (Z - lo) / (hi - lo) * np.pi
    return Z, (y % 2).astype(float)


def gaussian_2class(d: int, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1, d)
    X0 = rng.normal(-mu, 1.0, (n // 2, d)); X1 = rng.normal(mu, 1.0, (n // 2, d))
    X = np.vstack([X0, X1]); y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
    lo, hi = X.min(axis=0), X.max(axis=0)
    X = (X - lo) / (hi - lo) * np.pi
    return X, y
