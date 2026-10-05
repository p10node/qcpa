"""2-gram frequency features -> top-k selection -> PCA(d) -> scale to [0, pi].

Fit only ever happens on the benign training traces (one-class setting): no test-set or
anomaly-set statistics leak into the scaler/PCA, matching a real deployment where anomalies
are unseen at fit time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .data import N_SYSCALLS


def bigram_counts(traces: list[np.ndarray]) -> np.ndarray:
    """Relative-frequency 2-gram vector per trace, flattened row-major over (from, to), length N^2."""
    n = N_SYSCALLS
    X = np.zeros((len(traces), n * n), dtype=float)
    for i, tr in enumerate(traces):
        pairs = n * tr[:-1] + tr[1:]
        counts = np.bincount(pairs, minlength=n * n)
        X[i] = counts / max(1, counts.sum())
    return X


@dataclass
class FeaturePipeline:
    """top-k bigram selection (by total frequency on the training set) -> StandardScaler ->
    PCA(d) -> MinMaxScaler to [0, pi]. `d` is the number of qubits used downstream."""

    top_k: int
    d: int
    seed: int = 0

    def fit(self, X_counts_train: np.ndarray) -> "FeaturePipeline":
        totals = X_counts_train.sum(axis=0)
        self.col_idx_ = np.argsort(-totals)[: self.top_k]
        Xk = X_counts_train[:, self.col_idx_]
        self.scaler1_ = StandardScaler().fit(Xk)
        Xs = self.scaler1_.transform(Xk)
        self.pca_ = PCA(n_components=self.d, random_state=self.seed).fit(Xs)
        Xp = self.pca_.transform(Xs)
        self.scaler2_ = MinMaxScaler(feature_range=(0.0, float(np.pi))).fit(Xp)
        return self

    def transform(self, X_counts: np.ndarray) -> np.ndarray:
        Xk = X_counts[:, self.col_idx_]
        Xs = self.scaler1_.transform(Xk)
        Xp = self.pca_.transform(Xs)
        Xa = self.scaler2_.transform(Xp)
        return np.clip(Xa, 0.0, float(np.pi))

    def fit_transform(self, X_counts_train: np.ndarray) -> np.ndarray:
        return self.fit(X_counts_train).transform(X_counts_train)

    @property
    def explained_variance_ratio(self) -> list[float]:
        return [float(v) for v in self.pca_.explained_variance_ratio_]
