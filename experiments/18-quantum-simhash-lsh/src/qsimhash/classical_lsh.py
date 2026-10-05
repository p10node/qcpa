"""Classical baselines: Charikar's random-hyperplane SimHash (STOC 2002) and a sign hash built
from a classical random Fourier feature map (Rahimi & Recht, NeurIPS 2007) of the same
dimensionality, both organised the same way as the quantum hash: a pool of `n_hashes` iid bits,
sliced into K-bit / L-table LSH indexes downstream (see `lsh.py`)."""
from __future__ import annotations

import numpy as np


def charikar_bits(X: np.ndarray, n_hashes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Charikar random-hyperplane SimHash: bit = 1[x . r >= 0], r ~ N(0, I). Theoretical
    single-bit collision probability for a *pair* (x, y) is exactly 1 - theta(x,y)/pi."""
    d = X.shape[1]
    R = rng.normal(size=(d, n_hashes))
    proj = X @ R
    return (proj >= 0.0).astype(np.int8), proj


def rff_bits(X: np.ndarray, n_hashes: int, rng: np.random.Generator, gamma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Sign hash of a classical random Fourier feature map (Rahimi & Recht 2007):
    phi_w,b(x) = cos(w.x + b), w ~ N(0, 2*gamma*I), b ~ U(0, 2 pi); bit = 1[phi_w,b(x) >= 0].
    RFF approximates the RBF kernel k(x,y) = exp(-gamma ||x-y||^2); the sign hash is a
    nonlinear random projection of the *same* input space as the quantum map, used in Q3 to ask
    whether the quantum hash is more than a nonlinear random projection."""
    d = X.shape[1]
    W = rng.normal(scale=np.sqrt(2.0 * gamma), size=(d, n_hashes))
    b = rng.uniform(0.0, 2 * np.pi, size=n_hashes)
    proj = np.cos(X @ W + b)
    return (proj >= 0.0).astype(np.int8), proj


def charikar_theory(theta: np.ndarray) -> np.ndarray:
    """Exact single-hyperplane collision probability P[h(x)=h(y)] = 1 - theta/pi."""
    return 1.0 - np.asarray(theta) / np.pi
