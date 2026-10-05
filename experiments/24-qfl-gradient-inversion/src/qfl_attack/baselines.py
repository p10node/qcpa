"""Classical clients with the same interface: logistic regression (linear) and a 1-hidden-layer MLP."""
from __future__ import annotations
import numpy as np
from .vqc import sigmoid


class LogisticClient:
    """f = w.x + b; per-example gradient [(p-y) x, (p-y)]. B = 1 is analytically invertible: x = g_w / g_b."""
    def __init__(self, d: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.d = d
        self.theta = np.concatenate([rng.normal(0, 0.5, d), [0.0]])
        self.n_theta = d + 1

    def grads_batched(self, Xb, yb, theta):
        w, b = theta[:-1], theta[-1]
        p = sigmoid(Xb @ w + b)
        r = (p - yb)[:, None]
        return np.concatenate([r * Xb, r], axis=1)

    def batch_grad(self, X, y, theta=None, shots=None, rng=None):
        theta = self.theta if theta is None else theta
        return self.grads_batched(np.atleast_2d(X), np.asarray(y, float), theta).mean(axis=0)

    def fedavg_delta(self, X, y, E, lr=0.1, theta=None):
        th = (self.theta if theta is None else theta).copy(); th0 = th.copy()
        for _ in range(E):
            th = th - lr * self.batch_grad(X, y, th)
        return th - th0

    @staticmethod
    def invert_single(g):
        """Closed-form B = 1 inversion (Zhu et al. 2019 for a linear layer)."""
        return g[:-1] / g[-1]


class MLPClient:
    """tanh hidden layer of H units, logistic output; gradients by hand-written backprop."""
    def __init__(self, d: int, H: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.d, self.H = d, H
        self.shapes = [(H, d), (H,), (H,), ()]
        self.theta = np.concatenate([rng.normal(0, 0.5, H * d), np.zeros(H), rng.normal(0, 0.5, H), [0.0]])
        self.n_theta = len(self.theta)

    def _unpack(self, theta):
        d, H = self.d, self.H
        W1 = theta[:H * d].reshape(H, d); b1 = theta[H * d:H * d + H]
        w2 = theta[H * d + H:H * d + 2 * H]; b2 = theta[-1]
        return W1, b1, w2, b2

    def grads_batched(self, Xb, yb, theta):
        W1, b1, w2, b2 = self._unpack(theta)
        h = np.tanh(Xb @ W1.T + b1)                     # (M, H)
        p = sigmoid(h @ w2 + b2)
        r = (p - yb)[:, None]                            # dL/dz
        g_w2 = r * h; g_b2 = r
        dh = r * w2[None, :] * (1 - h ** 2)               # (M, H)
        g_W1 = dh[:, :, None] * Xb[:, None, :]            # (M, H, d)
        g_b1 = dh
        return np.concatenate([g_W1.reshape(Xb.shape[0], -1), g_b1, g_w2, g_b2], axis=1)

    def batch_grad(self, X, y, theta=None, shots=None, rng=None):
        theta = self.theta if theta is None else theta
        return self.grads_batched(np.atleast_2d(X), np.asarray(y, float), theta).mean(axis=0)

    def fedavg_delta(self, X, y, E, lr=0.1, theta=None):
        th = (self.theta if theta is None else theta).copy(); th0 = th.copy()
        for _ in range(E):
            th = th - lr * self.batch_grad(X, y, th)
        return th - th0
