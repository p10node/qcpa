"""Classical optimisers for variational loops. All take f(x)->float, x0, return (x_best, f_best, history)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from scipy.optimize import minimize


@dataclass
class OptResult:
    x: np.ndarray
    fun: float
    nfev: int
    history: list[float] = field(default_factory=list)


def cobyla(f: Callable[[np.ndarray], float], x0: np.ndarray, maxiter: int = 200, rhobeg: float = 0.5, tol: float = 1e-6) -> OptResult:
    hist: list[float] = []

    def g(x):
        v = float(f(x)); hist.append(v); return v
    r = minimize(g, np.asarray(x0, float), method="COBYLA", options={"maxiter": maxiter, "rhobeg": rhobeg, "tol": tol})
    return OptResult(r.x, float(r.fun), r.nfev, hist)


def lbfgs(f, x0, grad=None, maxiter: int = 200) -> OptResult:
    hist: list[float] = []

    def g(x):
        v = float(f(x)); hist.append(v); return v
    r = minimize(g, np.asarray(x0, float), jac=grad, method="L-BFGS-B", options={"maxiter": maxiter})
    return OptResult(r.x, float(r.fun), r.nfev, hist)


def spsa(f: Callable[[np.ndarray], float], x0: np.ndarray, maxiter: int = 200, a: float = 0.2, c: float = 0.1,
         alpha: float = 0.602, gamma: float = 0.101, A: float | None = None, seed: int | None = None) -> OptResult:
    """Simultaneous-perturbation SA: 2 evaluations per step regardless of dimension. Robust to shot noise."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, float).copy()
    A = A if A is not None else 0.1 * maxiter
    hist: list[float] = []
    best_x, best_f = x.copy(), np.inf
    for k in range(maxiter):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=x.shape)
        fp, fm = f(x + ck * delta), f(x - ck * delta)
        ghat = (fp - fm) / (2 * ck * delta)
        x = x - ak * ghat
        v = min(fp, fm); hist.append(v)
        if v < best_f:
            best_f, best_x = v, (x + ck * delta if fp < fm else x - ck * delta).copy()
    return OptResult(best_x, float(best_f), 2 * maxiter, hist)


def adam(f, grad, x0, lr: float = 0.05, maxiter: int = 200, b1=0.9, b2=0.999, eps=1e-8) -> OptResult:
    x = np.asarray(x0, float).copy(); m = np.zeros_like(x); v = np.zeros_like(x); hist = []
    for t in range(1, maxiter + 1):
        g = np.asarray(grad(x)); m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        x = x - lr * mh / (np.sqrt(vh) + eps)
        hist.append(float(f(x)))
    return OptResult(x, hist[-1], maxiter, hist)


def parameter_shift_grad(f: Callable[[np.ndarray], float], shift: float = np.pi / 2):
    """Exact gradient for circuits whose params enter as exp(-i θ P/2) (RX/RY/RZ/RZZ...)."""
    def g(x):
        x = np.asarray(x, float); out = np.zeros_like(x)
        for i in range(len(x)):
            e = np.zeros_like(x); e[i] = shift
            out[i] = 0.5 * (f(x + e) - f(x - e))
        return out
    return g
