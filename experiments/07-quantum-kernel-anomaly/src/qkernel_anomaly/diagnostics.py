"""Kernel-structure diagnostics: eigen-spectrum, effective dimension, kernel-target alignment,
and the Huang et al. (arXiv:2011.01938) geometric difference g(K_quantum || K_classical).

These are the honest deliverable of this experiment: rather than claiming a win/loss on AUC alone,
they characterise *why* a kernel does or doesn't separate the classes, and whether a classical
kernel could in principle reproduce the quantum kernel's function on this data.
"""
from __future__ import annotations

import numpy as np


def gram_spectrum(K: np.ndarray) -> np.ndarray:
    """Eigenvalues of the (symmetric) Gram matrix, sorted descending, normalised to sum to 1.
    Tiny negative eigenvalues from floating point are clipped to 0."""
    eigs = np.linalg.eigvalsh((K + K.T) / 2.0)
    eigs = np.clip(eigs[::-1], 0.0, None)
    total = eigs.sum()
    return eigs / total if total > 0 else eigs


def effective_dimension(eigs_normalized: np.ndarray) -> float:
    """Participation ratio 1 / sum(p_i^2) of the normalised spectrum: a "how many eigen-directions
    matter" summary. Ranges from 1 (rank-1 Gram, e.g. concentrated/near-identity kernel) to n
    (perfectly flat spectrum)."""
    p = eigs_normalized
    denom = float(np.sum(p ** 2))
    return float(1.0 / denom) if denom > 0 else 0.0


def kernel_target_alignment(K: np.ndarray, y_pm1: np.ndarray) -> float:
    """Cristianini et al. kernel-target alignment: <K, y y^T>_F / (n * ||K||_F), y in {-1,+1}^n.
    Computed here on the *test* kernel block against test labels (train labels don't exist in the
    one-class setting) -- a supervised-flavoured diagnostic, not something the model uses to train."""
    n = K.shape[0]
    yyt_inner = float(y_pm1 @ K @ y_pm1)
    K_norm = float(np.linalg.norm(K, "fro"))
    return yyt_inner / (n * K_norm) if K_norm > 0 else 0.0


def _psd_sqrt(K: np.ndarray) -> np.ndarray:
    eigval, eigvec = np.linalg.eigh((K + K.T) / 2.0)
    eigval = np.clip(eigval, 0.0, None)
    return eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T


def geometric_difference(K_q: np.ndarray, K_c: np.ndarray, lam: float = 1e-3) -> float:
    """g(K_c || K_q) = sqrt(|| sqrt(K_q/n) (K_c/n + lam I)^-1 sqrt(K_q/n) ||_op)  (Huang et al.,
    arXiv:2011.01938, eq. 5 family). Gram matrices are normalised by n=n_samples before use, and
    the classical kernel is Tikhonov-regularised by `lam`. `||.||_op` = largest eigenvalue, since
    the bracketed matrix is symmetric PSD. Large g means a classical kernel method built from K_c
    cannot, in principle, cheaply reproduce functions that K_q separates easily on this data;
    small g means it plausibly can."""
    n = K_q.shape[0]
    Kq_n, Kc_n = K_q / n, K_c / n
    sqrt_Kq = _psd_sqrt(Kq_n)
    Kc_inv = np.linalg.inv(Kc_n + lam * np.eye(n))
    M = sqrt_Kq @ Kc_inv @ sqrt_Kq
    top_eig = float(np.linalg.eigvalsh((M + M.T) / 2.0)[-1])
    return float(np.sqrt(max(top_eig, 0.0)))
