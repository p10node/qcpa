"""Evaluation metrics: exact MMD^2/NLL, novelty/diversity, music-theoretic scores,
genre-classifier mode-collapse check, and Kynkaeaenniemi et al. (2019) precision/recall.
"""
from __future__ import annotations

import math
import numpy as np

from . import kernel as kernel_mod
from .data import N_STEPS, euclidean_bits, rotate

_POPCOUNT = np.array([bin(i).count("1") for i in range(2 ** N_STEPS)], dtype=np.int16)


# --------------------------------------------------------------------- distribution-level
def mmd2(p: np.ndarray, held_out_bits: list[str], n_qubits: int = N_STEPS) -> float:
    idx = [int(b, 2) for b in held_out_bits]
    q = kernel_mod.empirical_vector(idx, n_qubits)
    return kernel_mod.mmd2(p, q, n_qubits)


def nll_exact(p: np.ndarray, held_out_bits: list[str]) -> float:
    """Exact held-out NLL = -mean_x log p_theta(x), for a full 2**n probability vector."""
    idx = np.array([int(b, 2) for b in held_out_bits])
    probs = np.clip(p[idx], 1e-12, None)
    return float(-np.mean(np.log(probs)))


# --------------------------------------------------------------------- sample-level
def novelty(samples: list[str], train_bits: set[str]) -> float:
    if not samples:
        return 0.0
    return sum(1 for s in samples if s not in train_bits) / len(samples)


def diversity(samples: list[str]) -> int:
    return len(set(samples))


# --------------------------------------------------------------------- music-theoretic
def metrical_weight(i: int, n_steps: int = N_STEPS) -> int:
    """Recursive-halving metrical hierarchy: weight(0) = log2(n_steps) (downbeat, strongest);
    weight(i) for i>0 = 2-adic valuation of i (the deeper positionsubdivides, the weaker).
    For n_steps=16: step 0 -> 4, step 8 -> 3, steps {4,12} -> 2, steps {2,6,10,14} -> 1,
    odd steps -> 0."""
    if i == 0:
        return int(math.log2(n_steps))
    return (i & -i).bit_length() - 1


def syncopation_score(bits: str) -> float:
    """Longuet-Higgins & Lee (1984): for every onset immediately followed (cyclically) by a
    rest that is metrically at least as strong, add (weight(rest) - weight(onset))."""
    n = len(bits)
    x = [int(c) for c in bits]
    w = [metrical_weight(i, n) for i in range(n)]
    score = 0
    for i in range(n):
        j = (i + 1) % n
        if x[i] == 1 and x[j] == 0 and w[j] >= w[i]:
            score += w[j] - w[i]
    return float(score)


def onset_density(bits: str) -> float:
    return sum(int(c) for c in bits) / len(bits)


_EUCLID_ROTATIONS_CACHE: dict[tuple[int, int], list[str]] = {}


def _euclid_rotations(n_steps: int, k: int) -> list[str]:
    key = (n_steps, k)
    if key not in _EUCLID_ROTATIONS_CACHE:
        base = euclidean_bits(k, n_steps)
        _EUCLID_ROTATIONS_CACHE[key] = [rotate(base, r) for r in range(n_steps)]
    return _EUCLID_ROTATIONS_CACHE[key]


def nearest_euclidean_distance(bits: str, ks=(3, 5, 7, 9, 11)) -> int:
    """Min Hamming distance from `bits` to any rotation of any E(k, len(bits)), k in `ks`
    (default {3,5,7,9,11}; use e.g. {2,3,5} for an 8-step corpus)."""
    n_steps = len(bits)
    best = n_steps
    for k in ks:
        if k >= n_steps:
            continue
        for r in _euclid_rotations(n_steps, k):
            d = sum(a != b for a, b in zip(bits, r))
            if d < best:
                best = d
    return best


# --------------------------------------------------------------------- genre classifier (mode-collapse check)
def bits_to_features(samples: list[str]) -> np.ndarray:
    return np.array([[int(c) for c in b] for b in samples], dtype=float)


def train_genre_classifier(train_bits: list[str], train_labels: list[str]):
    from sklearn.linear_model import LogisticRegression
    X = bits_to_features(train_bits)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X, train_labels)
    return clf


def genre_distribution(clf, samples: list[str]) -> dict[str, float]:
    """Predicted-label histogram over generated samples -> mode-collapse indicator:
    a healthy generator's histogram should look like the training label histogram;
    a collapsed one concentrates on 1-2 labels."""
    if not samples:
        return {}
    preds = clf.predict(bits_to_features(samples))
    labels, counts = np.unique(preds, return_counts=True)
    return {lab: float(c) / len(samples) for lab, c in zip(labels, counts)}


# --------------------------------------------------------------------- precision / recall (Kynkaeaenniemi et al. 2019)
def _hamming_matrix(a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    xor = a_idx[:, None] ^ b_idx[None, :]
    return _POPCOUNT[xor]


def precision_recall(real_bits: list[str], gen_bits: list[str], k: int = 5) -> tuple[float, float]:
    """Improved precision/recall via k-NN manifolds in Hamming space (Kynkaeaenniemi,
    Karras, Laine, Lehtinen, Aila, NeurIPS 2019): precision = fraction of generated
    samples inside the real-sample manifold, recall = fraction of real samples inside
    the generated-sample manifold."""
    real_idx = np.array([int(b, 2) for b in real_bits])
    gen_idx = np.array([int(b, 2) for b in gen_bits])
    if len(real_idx) <= k or len(gen_idx) <= k:
        return float("nan"), float("nan")

    d_rr = _hamming_matrix(real_idx, real_idx)
    d_gg = _hamming_matrix(gen_idx, gen_idx)
    kth = min(k, d_rr.shape[1] - 1)
    r_radius = np.sort(d_rr, axis=1)[:, kth]           # exclude self (distance 0) via kth index (0 is self)
    kth_g = min(k, d_gg.shape[1] - 1)
    g_radius = np.sort(d_gg, axis=1)[:, kth_g]

    d_gr = _hamming_matrix(gen_idx, real_idx)           # gen rows, real cols
    precision = float(np.mean(np.any(d_gr <= r_radius[None, :], axis=1)))

    d_rg = _hamming_matrix(real_idx, gen_idx)
    recall = float(np.mean(np.any(d_rg <= g_radius[None, :], axis=1)))
    return precision, recall
