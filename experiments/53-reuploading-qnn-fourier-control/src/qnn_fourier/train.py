"""QNN training: Adam (qcore.optim.adam) on exact parameter-shift gradients of the MSE, the same with
finite-shot estimates (qcore `run` on Aer, or an equivalent binomial sampler), and the equal-budget
random-search control (best of K random theta on the training loss)."""
from __future__ import annotations

import time

import numpy as np
from qcore.optim import adam

from .qnn import QNN, random_theta


def evals_per_step(qnn: QNN) -> int:
    """Full-batch passes per Adam step: f at theta, 2P shifted circuits, and the loss Adam records (2P + 2)."""
    return 2 * qnn.n_params + 2


def loss_and_grad(qnn: QNN, theta, X, y):
    Th = np.vstack([theta[None], qnn.shifted_thetas(theta)])
    F = qnn.forward(Th, X)
    f = F[0]; J = 0.5 * (F[1::2] - F[2::2])           # (P, B)
    r = f - y
    return float(np.mean(r ** 2)), 2.0 / len(y) * (J @ r)


def train_exact(qnn: QNN, X, y, theta0, steps: int, lr: float):
    t0 = time.perf_counter()
    loss = lambda th: float(np.mean((qnn.forward(th, X) - y) ** 2))
    grad = lambda th: loss_and_grad(qnn, th, X, y)[1]
    res = adam(loss, grad, theta0, lr=lr, maxiter=steps)
    return res.x, {"train_curve": res.history, "train_s": time.perf_counter() - t0,
                   "circuit_evals": steps * evals_per_step(qnn) * len(y)}


# ------------------------------------------------------------------------------------- finite shots
class ShotEstimator:
    """<O> estimated from `shots` measurements of every circuit.

    mode="aer" (or any qcore backend name): every circuit is a qcore Circuit run through that qcore backend. A fresh backend seed is drawn
    from the seeded stream for every call, because one AerBackend(seed=s) reuses the same random stream on every
    `run` call (identical circuits give identical counts, near-identical ones correlated counts), which would
    correlate the noise of the +shift and -shift terms.
    mode="binomial": k ~ Binomial(shots, (1 + f) / 2) from the exact f, the same distribution for a noiseless
    single-qubit Z readout, vectorised."""

    def __init__(self, qnn: QNN, shots: int, mode: str, seed: int):
        self.qnn, self.shots, self.mode = qnn, shots, mode
        self.rng = np.random.default_rng(seed); self.n_circuits = 0; self.sim_s = 0.0

    def estimate(self, Th, X) -> np.ndarray:
        Th = np.atleast_2d(Th); A = self.qnn.angles(X)
        self.n_circuits += Th.shape[0] * A.shape[0]
        t0 = time.perf_counter()
        if self.mode == "binomial":
            F = self.qnn.forward(Th, X)
            k = self.rng.binomial(self.shots, np.clip((1 + F) / 2, 0, 1))
            out = 2 * k / self.shots - 1
        else:
            from qcore import get_backend
            out = np.empty((Th.shape[0], A.shape[0]))
            for s, th in enumerate(Th):
                for b in range(A.shape[0]):
                    be = get_backend(self.mode, seed=int(self.rng.integers(2 ** 31 - 1)))
                    c = self.qnn.to_circuit(th, A[b], measure=True)
                    counts = be.run(c, shots=self.shots).counts
                    if self.qnn.readout == "z0":
                        out[s, b] = (counts.get("0", 0) - counts.get("1", 0)) / self.shots
                    else:
                        out[s, b] = sum((-1) ** key.count("1") * v for key, v in counts.items()) / self.shots
        self.sim_s += time.perf_counter() - t0
        return out


def train_shots(qnn: QNN, X, y, theta0, steps: int, lr: float, est: ShotEstimator):
    """Adam on shot-estimated parameter-shift gradients (f and every shifted term estimated independently).
    The loss Adam records is the exact training loss (monitoring only, not charged to the shot budget)."""
    t0 = time.perf_counter()

    def grad(th):
        Th = np.vstack([th[None], qnn.shifted_thetas(th)])
        F = est.estimate(Th, X)
        f = F[0]; J = 0.5 * (F[1::2] - F[2::2])
        return 2.0 / len(y) * (J @ (f - y))
    loss = lambda th: float(np.mean((qnn.forward(th, X) - y) ** 2))
    res = adam(loss, grad, theta0, lr=lr, maxiter=steps)
    shots_per_step = (2 * qnn.n_params + 1) * len(y) * est.shots
    return res.x, {"train_curve": res.history, "train_s": time.perf_counter() - t0, "sim_s": est.sim_s,
                   "circuits": est.n_circuits, "shots_per_epoch": shots_per_step, "shots_total": shots_per_step * steps}


# ------------------------------------------------------------------------------------- random search
def random_search(qnn: QNN, X, y, n_draws: int, rng, chunk: int = 512):
    """Best of n_draws uniform theta on the training MSE (each draw = one full-batch pass)."""
    t0 = time.perf_counter(); best = (np.inf, None)
    left = n_draws
    while left > 0:
        m = min(chunk, left); Th = random_theta(qnn, rng, m); left -= m
        L = np.mean((qnn.forward(Th, X) - y[None]) ** 2, axis=1)
        i = int(np.argmin(L))
        if L[i] < best[0]:
            best = (float(L[i]), Th[i].copy())
    return best[1], {"train_mse": best[0], "train_s": time.perf_counter() - t0, "draws": n_draws,
                     "circuit_evals": n_draws * len(y)}
