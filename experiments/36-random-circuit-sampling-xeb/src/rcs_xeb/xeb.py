"""Linear cross-entropy benchmarking (XEB), samplers and the global-depolarising fidelity model.

Conventions follow qcore: probability vectors are big-endian (index bit n-1-q is qubit q).

Linear XEB of samples x_1..x_S against the ideal distribution p:
    F_XEB = 2^n * mean_i p(x_i) - 1,   SE = std(2^n p(x_i)) / sqrt(S).
Its expectation for a sampler with distribution q is exactly 2^n <p, q> - 1 (`xeb_exact`).
Porter-Thomas p gives F_XEB(ideal samples) -> 1, uniform samples give 0.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq


# ------------------------------------------------------------------ sampling
def sample_indices(p: np.ndarray, S: int, rng: np.random.Generator, cdf: np.ndarray | None = None) -> np.ndarray:
    """S i.i.d. basis-state indices from probability vector p (inverse-CDF; O(2^n) once, O(S log 2^n) per call)."""
    if cdf is None:
        cdf = np.cumsum(p)
    u = rng.random(S) * cdf[-1]
    return np.minimum(np.searchsorted(cdf, u, side="right"), len(p) - 1)


def uniform_indices(n: int, S: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2 ** n, size=S)


def xeb_from_indices(p: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """(F_XEB, standard error over samples) of the samples `idx` against ideal p."""
    v = len(p) * p[idx]
    return float(v.mean() - 1.0), float(v.std(ddof=1) / math.sqrt(len(v)))


def xeb_exact(p: np.ndarray, q: np.ndarray) -> float:
    """Expected linear XEB of a sampler with distribution q (normalised) against ideal p."""
    return float(len(p) * np.dot(p, q / q.sum()) - 1.0)


def ideal_xeb(p: np.ndarray) -> float:
    """Expected XEB of perfect samples: 2^n sum p^2 - 1 (-> 1 for Porter-Thomas)."""
    return float(len(p) * np.dot(p, p) - 1.0)


# ------------------------------------------------------------------ product-of-marginals sampler
def marginals(p: np.ndarray, n: int) -> np.ndarray:
    """m[q] = P(x_q = 1) for each qubit q."""
    return np.array([p.reshape(2 ** q, 2, 2 ** (n - q - 1)).sum(axis=(0, 2))[1] for q in range(n)])


def product_distribution(m: np.ndarray) -> np.ndarray:
    """Big-endian probability vector of independent bits with P(x_q = 1) = m[q]."""
    q = np.ones(1)
    for mq in m:
        q = np.kron(q, np.array([1.0 - mq, mq]))
    return q


def sample_product(m: np.ndarray, S: int, rng: np.random.Generator) -> np.ndarray:
    n = len(m)
    bits = (rng.random((S, n)) < m[None, :]).astype(np.int64)
    weights = (1 << (n - 1 - np.arange(n))).astype(np.int64)
    return bits @ weights


# ------------------------------------------------------------------ patch sampler (+ top-1-of-K post-selection)
def sample_patch(qA: np.ndarray, qB: np.ndarray, S: int, rng: np.random.Generator, K: int = 1) -> np.ndarray:
    """Samples from qA (x) qB (qubits of A are the leading bits). With K > 1, draw K candidates per output
    sample and keep the one with the largest patch probability qA*qB (Gao et al. 2021-style post-selection;
    costs K patch samples per output, no extra amplitudes of the full circuit)."""
    nB = int(round(math.log2(len(qB))))
    a = sample_indices(qA, S * K, rng)
    b = sample_indices(qB, S * K, rng)
    idx = (a << nB) + b
    if K == 1:
        return idx
    score = (qA[a] * qB[b]).reshape(S, K)
    return idx.reshape(S, K)[np.arange(S), score.argmax(axis=1)]


# ------------------------------------------------------------------ noise models
def fidelity_model(n1: int, n2: int, p1: float, p2: float | None = None, form: str = "pauli") -> float:
    """Global-depolarising prediction of the circuit fidelity F (and hence F_XEB ~ F * F_XEB(ideal)).

    form="replace": F = (1-p1)^n1 (1-p2)^n2 — every gate error replaces the state by the maximally mixed one
                    with the channel's probability p (the task's prescription).
    form="pauli":   F = (1 - 3 p1/4)^n1 (1 - 15 p2/16)^n2 — only the non-identity Pauli part of the depolarising
                    channel (probability p (1 - 4^-k)) counts as an error (digital error model, Arute et al. 2019).
    """
    p2 = 10 * p1 if p2 is None else p2
    if form == "replace":
        return (1 - p1) ** n1 * (1 - p2) ** n2
    if form == "pauli":
        return (1 - 0.75 * p1) ** n1 * (1 - 15 / 16 * p2) ** n2
    raise ValueError(form)


def sample_global_depolarising(p: np.ndarray, F: float, S: int, rng: np.random.Generator,
                               cdf: np.ndarray | None = None) -> np.ndarray:
    """Samples of rho = F |psi><psi| + (1-F) I/2^n."""
    n = int(round(math.log2(len(p))))
    ideal = sample_indices(p, S, rng, cdf)
    unif = uniform_indices(n, S, rng)
    return np.where(rng.random(S) < F, ideal, unif)


def crossing_p1(target: float, xeb_ideal: float, n1: int, n2: int, form: str = "pauli",
                lo: float = 1e-8, hi: float = 0.1) -> float | None:
    """Per-gate p1 (p2 = 10 p1) at which the model's expected noisy F_XEB = F(p1) * xeb_ideal drops to `target`.
    Returns 0.0 if target >= xeb_ideal (spoofer beats even the noiseless device), None if target <= 0
    (spoofer never beats the device in expectation)."""
    if target >= xeb_ideal:
        return 0.0
    if target <= 0:
        return None
    f = lambda lp: fidelity_model(n1, n2, math.exp(lp), form=form) * xeb_ideal - target
    if f(math.log(hi)) > 0:
        return hi
    if f(math.log(lo)) <= 0:
        return lo
    return float(math.exp(brentq(f, math.log(lo), math.log(hi), xtol=1e-6)))
