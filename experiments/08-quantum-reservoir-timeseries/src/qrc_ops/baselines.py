"""Classical baselines, all consuming the same univariate input series and the same splits.

* ``echo_state_features``      -- Jaeger (2001) ESN: leaky-integrator reservoir, tanh,
                                  spectral radius rescaled, ridge readout. N = 50, 200.
* ``delay_embedding_features`` -- plain ridge on [u_t, ..., u_{t-F+1}], F chosen to equal
                                  the QRC feature count. The "is the reservoir doing
                                  anything?" control.
* ``random_feature_features``  -- fixed random nonlinear map tanh(W [u_t..u_{t-L+1}] + b)
                                  with exactly F features. The "is the *quantum* part
                                  doing anything?" control: same count, same randomness,
                                  same readout, no Hilbert space.
* ``ar_lstsq``                 -- AR(p) least squares (p = 10), the trivial forecaster.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------- ESN
def echo_state_features(u: np.ndarray, n_reservoir: int = 200, seed: int = 0,
                        spectral_radius: float = 0.9, input_scaling: float = 1.0,
                        leak: float = 0.3, density: float = 0.1,
                        include_input: bool = True) -> np.ndarray:
    """Leaky-integrator ESN states, shape (T, n_reservoir [+1]).

    x_t = (1-a) x_{t-1} + a tanh(W_in u_t + W x_{t-1} + b)
    """
    rng = np.random.default_rng(seed)
    N = int(n_reservoir)
    W = rng.normal(0.0, 1.0, (N, N))
    mask = rng.random((N, N)) < density
    W *= mask
    ev = np.max(np.abs(np.linalg.eigvals(W))) if np.any(mask) else 0.0
    if ev > 0:
        W *= spectral_radius / ev
    w_in = rng.uniform(-input_scaling, input_scaling, N)
    b = rng.uniform(-0.1, 0.1, N)

    u = np.asarray(u, float).reshape(-1)
    X = np.zeros((len(u), N))
    x = np.zeros(N)
    for t, ut in enumerate(u):
        x = (1 - leak) * x + leak * np.tanh(w_in * ut + W @ x + b)
        X[t] = x
    return np.column_stack([X, u]) if include_input else X


# ------------------------------------------------------- delay embedding / random features
def delay_embedding_features(u: np.ndarray, n_features: int) -> np.ndarray:
    """[u_t, u_{t-1}, ..., u_{t-F+1}], edge-padded. Exactly ``n_features`` columns."""
    u = np.asarray(u, float).reshape(-1)
    F = int(n_features)
    X = np.empty((len(u), F))
    for k in range(F):
        X[:k, k] = u[0]
        X[k:, k] = u[:len(u) - k] if k else u
    return X


def random_feature_features(u: np.ndarray, n_features: int, seed: int = 0,
                            window: int = 20, scale: float = 1.5) -> np.ndarray:
    """tanh(W w_t + b) with w_t the last ``window`` inputs; exactly ``n_features`` columns."""
    rng = np.random.default_rng(seed)
    F, L = int(n_features), int(window)
    W = rng.normal(0.0, scale / np.sqrt(L), (F, L))
    b = rng.uniform(-np.pi, np.pi, F)
    D = delay_embedding_features(u, L)
    return np.tanh(D @ W.T + b)


# --------------------------------------------------------------------- AR(p)
def ar_lstsq(series: np.ndarray, order: int, train_slice: slice, test_slice: slice,
             horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """AR(p) by ordinary least squares. Returns (y_true_test, y_pred_test)."""
    x = np.asarray(series, float).reshape(-1)
    D = delay_embedding_features(x, order)
    D = np.column_stack([D, np.ones(len(x))])
    y = np.full(len(x), np.nan)
    y[:len(x) - horizon] = x[horizon:]
    tr = np.arange(len(x))[train_slice]
    te = np.arange(len(x))[test_slice]
    tr = tr[~np.isnan(y[tr])]
    te = te[~np.isnan(y[te])]
    coef, *_ = np.linalg.lstsq(D[tr], y[tr], rcond=None)
    return y[te], D[te] @ coef
