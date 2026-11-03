"""Reconstruction and recommendation metrics."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def fro2(A) -> float:
    return float(A.multiply(A).sum()) if sp.issparse(A) else float(np.sum(np.asarray(A) ** 2))


def residual_fro2(A, V: np.ndarray) -> float:
    """‖A − A V Vᵀ‖_F² for any n × k matrix V, via ‖A‖² − 2 tr(BᵀB) + tr(BᵀB · VᵀV), B = A V (no m × n product)."""
    B = np.asarray(A @ V)
    G = B.T @ B
    return float(fro2(A) - 2.0 * np.trace(G) + np.sum(G * (V.T @ V)))


def relative_error(A, V: np.ndarray) -> float:
    """‖A − A V Vᵀ‖_F / ‖A‖_F."""
    return float(np.sqrt(max(residual_fro2(A, V), 0.0) / fro2(A)))


def excess_error(A, V: np.ndarray, opt_resid2: float) -> float:
    """(‖A − A V Vᵀ‖_F² − ‖A − A_k‖_F²) / ‖A‖_F²: the additive term the FKV/Tang guarantees bound by ε."""
    return float((residual_fro2(A, V) - opt_resid2) / fro2(A))


def topk_unobserved(scores: np.ndarray, observed: np.ndarray, K: int = 10) -> np.ndarray:
    """Top-K item indices per row among unobserved items, best first; ties broken by item index."""
    s = np.where(observed, -np.inf, scores.astype(float))
    idx = np.argsort(-s, axis=1, kind="stable")[:, :K]
    ok = np.take_along_axis(np.isfinite(s), idx, axis=1)
    return np.where(ok, idx, -1)


def precision_recall_at_k(recs: np.ndarray, relevant: np.ndarray, K: int = 10):
    """Per-user precision@K and recall@K; recs is (U, ≤K) with −1 for empty slots (counted as misses)."""
    recs = np.asarray(recs)
    U = recs.shape[0]
    hits = np.zeros(U)
    for u in range(U):
        r = recs[u][recs[u] >= 0][:K]
        r = np.unique(r)
        hits[u] = relevant[u, r].sum()
    nrel = relevant.sum(1)
    return hits / K, np.where(nrel > 0, hits / np.maximum(nrel, 1), 0.0)


def l2_sample_hit_rate(scores: np.ndarray, observed: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """Probability that one item drawn with P(j) ∝ score_j² over unobserved items is relevant (exact, analytic)."""
    w = np.where(observed, 0.0, scores ** 2)
    tot = w.sum(1)
    return np.where(tot > 0, (w * relevant).sum(1) / np.maximum(tot, 1e-300), 0.0)


def sampled_topk_precision(scores: np.ndarray, observed: np.ndarray, relevant: np.ndarray, n_samples: int,
                           rng: np.random.Generator, K: int = 10) -> np.ndarray:
    """Precision@K of the list built from n_samples draws j ∝ score_j² over unobserved items, ranked by score_j.

    This is the output model of the quantum (and of the dequantised) algorithm applied to a *given* preference row:
    it isolates what is lost by returning samples instead of a ranked list."""
    U = scores.shape[0]
    out = np.zeros(U)
    for u in range(U):
        w = np.where(observed[u], 0.0, scores[u] ** 2)
        tot = w.sum()
        if tot <= 0:
            continue
        draw = np.unique(rng.choice(w.size, size=n_samples, p=w / tot))
        top = draw[np.argsort(-scores[u, draw], kind="stable")[:K]]
        out[u] = relevant[u, top].sum() / K
    return out
