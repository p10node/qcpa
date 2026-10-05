"""Variational quantum classifier client: logistic loss on <Z_0>, gradients (exact adjoint or
shot-noisy parameter shift), FedSGD / FedAvg uploads. The canonical circuit is a qcore Circuit;
the batched simulator in sim.py is checked against it in the tests."""
from __future__ import annotations
import numpy as np
from qcore import Circuit
from .sim import Ansatz, expval_z0, expval_and_grad, shot_noise

SCALE = 3.0   # logit = SCALE * <Z_0>


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class VQCClient:
    def __init__(self, d: int, L: int = 1, r: int = 1, seed: int = 0):
        self.anz = Ansatz(d, L, r)
        self.d, self.L, self.r = d, L, r
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-np.pi, np.pi, self.anz.n_theta)

    # ------------------------------------------------------------- canonical circuit (qcore IR)
    def qcore_circuit(self, x: np.ndarray, theta: np.ndarray | None = None) -> Circuit:
        theta = self.theta if theta is None else theta
        anz = self.anz
        c = Circuit(anz.n)
        A = anz.angles(np.atleast_2d(x), theta)[0]
        for k, q, q2, slot in anz.ops:
            if k == 0:
                c.ry(float(A[slot]), q)
            elif k == 1:
                c.rz(float(A[slot]), q)
            else:
                c.cz(q, q2)
        return c

    # ------------------------------------------------------------- forward / loss / gradient
    def f(self, X: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        theta = self.theta if theta is None else theta
        return expval_z0(self.anz, self.anz.angles(X, theta))

    def loss(self, X, y, theta=None) -> float:
        p = sigmoid(SCALE * self.f(X, theta))
        y = np.asarray(y, float)
        return float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))

    def per_example_grad(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray | None = None,
                         shots: int | None = None, rng=None) -> np.ndarray:
        """dL_i/dtheta for each example i, shape (B, n_theta). Exact (adjoint) when shots is None,
        else parameter-shift estimates whose shifted expectations carry binomial shot noise."""
        theta = self.theta if theta is None else theta
        X = np.atleast_2d(X); y = np.asarray(y, float)
        anz = self.anz
        if shots is None:
            A = anz.angles(X, theta)
            f, G = expval_and_grad(anz, A)
            Gt = np.zeros((X.shape[0], anz.n_theta))
            np.add.at(Gt.T, anz.t_idx, G[:, anz.t_slot].T)       # sum slot gradients per parameter
        else:
            f = shot_noise(self.f(X, theta), shots, rng)
            nt = anz.n_theta
            TH = np.repeat(theta[None, :], 2 * nt, axis=0)
            TH[np.arange(nt), np.arange(nt)] += np.pi / 2
            TH[nt + np.arange(nt), np.arange(nt)] -= np.pi / 2
            Gt = np.zeros((X.shape[0], nt))
            for i in range(X.shape[0]):
                A = anz.angles(np.repeat(X[i:i + 1], 2 * nt, axis=0), TH)
                fs = shot_noise(expval_z0(anz, A), shots, rng)
                Gt[i] = 0.5 * (fs[:nt] - fs[nt:])
        p = sigmoid(SCALE * f)
        return ((p - y) * SCALE)[:, None] * Gt

    def batch_grad(self, X, y, theta=None, shots=None, rng=None) -> np.ndarray:
        return self.per_example_grad(X, y, theta, shots, rng).mean(axis=0)

    def fedavg_delta(self, X, y, E: int, lr: float = 0.1, theta=None) -> np.ndarray:
        """Parameter delta after E local full-batch SGD steps (what a FedAvg client uploads)."""
        th = (self.theta if theta is None else theta).copy()
        th0 = th.copy()
        for _ in range(E):
            th = th - lr * self.batch_grad(X, y, th)
        return th - th0

    # ------------------------------------------------------------- batched gradient for the attacker
    def grads_batched(self, Xb: np.ndarray, yb: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Per-row exact gradients for a batch of (x, y) rows, shape (M, n_theta). Used by the
        finite-difference attack, which packs all probes into one adjoint pass."""
        anz = self.anz
        A = anz.angles(Xb, theta)
        f, G = expval_and_grad(anz, A)
        Gt = np.zeros((Xb.shape[0], anz.n_theta))
        np.add.at(Gt.T, anz.t_idx, G[:, anz.t_slot].T)
        p = sigmoid(SCALE * f)
        return ((p - yb) * SCALE)[:, None] * Gt
