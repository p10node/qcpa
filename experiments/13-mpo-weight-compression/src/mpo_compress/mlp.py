"""NumPy MLP for sklearn's `load_digits`, with pluggable weight parameterisations.

Every layer exposes the same tiny interface:

    matrix()            -> the dense (m, n) weight actually used in the forward pass
    params()            -> list of trainable arrays (updated in place by Adam)
    grads(gW, gb)       -> list of gradients matching params(), given dL/dW (dense) and dL/db
    n_weight_params()   -> number of stored weight scalars (biases excluded)

`Dense` stores W directly; the compressed layers in `compress.py` store factors and push the
dense gradient back onto their own parameters.  Because every parameterisation is differentiable
w.r.t. the dense matrix it produces, "healing" (post-compression fine-tuning) is the same code
path for every method, with the compressed factors trained directly by backprop.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

__all__ = ["load_data", "Dense", "MLP", "Adam", "train", "accuracy", "SMALL_DIMS", "WIDE_DIMS"]

SMALL_DIMS = (64, 512, 256, 10)
WIDE_DIMS = (64, 1024, 1024, 10)


# --------------------------------------------------------------------------------------
# data (sklearn `load_digits`: 1797 8x8 greyscale digits, Alpaydin & Kaynak, UCI ML repo)
# --------------------------------------------------------------------------------------
def load_data(seed: int = 0, test_size: float = 0.25):
    d = load_digits()
    X = d.data.astype(np.float64) / 16.0                    # pixel values are 0..16
    y = d.target.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


# --------------------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------------------
class Dense:
    kind = "dense"

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_out, n_in))
        self.b = np.zeros(n_out)

    def matrix(self):
        return self.W

    def params(self):
        return [self.W, self.b]

    def grads(self, gW, gb):
        return [gW, gb]

    def n_weight_params(self):
        return int(self.W.size)

    def flops(self, batch: int = 1):
        return int(2 * batch * self.W.size)


# --------------------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------------------
class MLP:
    """ReLU MLP with softmax cross-entropy output."""

    def __init__(self, dims=SMALL_DIMS, seed: int = 0, layers=None):
        self.dims = tuple(dims)
        if layers is not None:
            self.layers = list(layers)
        else:
            rng = np.random.default_rng(seed)
            self.layers = [Dense(dims[i], dims[i + 1], rng) for i in range(len(dims) - 1)]

    # -- forward -------------------------------------------------------------------
    def forward(self, X, cache=False):
        acts = [X]
        h = X
        mats = [l.matrix() for l in self.layers]
        for i, (l, W) in enumerate(zip(self.layers, mats)):
            z = h @ W.T + l.b
            h = np.maximum(z, 0.0) if i < len(self.layers) - 1 else z
            acts.append(h)
        return (h, acts, mats) if cache else h

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def loss_and_grads(self, X, y):
        """Softmax cross-entropy loss and dL/dW (dense) + dL/db for every layer."""
        logits, acts, mats = self.forward(X, cache=True)
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        B = X.shape[0]
        loss = float(-np.log(p[np.arange(B), y] + 1e-12).mean())
        delta = p.copy()
        delta[np.arange(B), y] -= 1.0
        delta /= B
        gW, gb = [None] * len(self.layers), [None] * len(self.layers)
        for i in range(len(self.layers) - 1, -1, -1):
            gW[i] = delta.T @ acts[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ mats[i]) * (acts[i] > 0)
        return loss, gW, gb

    # -- parameter plumbing ---------------------------------------------------------
    def params(self):
        return [p for l in self.layers for p in l.params()]

    def param_grads(self, gW, gb, trainable=None):
        """Flat gradient list aligned with `params()`; frozen layers get zeros."""
        out = []
        for i, l in enumerate(self.layers):
            g = l.grads(gW[i], gb[i])
            if trainable is not None and i not in trainable:
                g = [np.zeros_like(x) for x in l.params()]
            out += g
        return out

    def n_weight_params(self):
        return int(sum(l.n_weight_params() for l in self.layers))

    def flops(self, batch: int = 1):
        return int(sum(l.flops(batch) for l in self.layers))

    def copy(self):
        import copy as _c
        return _c.deepcopy(self)


# --------------------------------------------------------------------------------------
# optimiser + training loop
# --------------------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            if self.wd and p.ndim > 1:
                g = g + self.wd * p
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * (g * g)
            p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)


def accuracy(net: MLP, X, y) -> float:
    return float((net.predict(X) == y).mean())


def train(net: MLP, Xtr, ytr, epochs=30, batch=64, lr=1e-3, seed=0, wd=1e-4,
          trainable=None, verbose=False, Xte=None, yte=None):
    """Mini-batch Adam.  `trainable` = set of layer indices to update (None = all)."""
    rng = np.random.default_rng(seed + 9973)
    opt = Adam(net.params(), lr=lr, wd=wd)
    n = Xtr.shape[0]
    hist = []
    for ep in range(epochs):
        idx = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            sl = idx[s: s + batch]
            loss, gW, gb = net.loss_and_grads(Xtr[sl], ytr[sl])
            opt.step(net.param_grads(gW, gb, trainable))
            tot += loss * len(sl)
        rec = {"epoch": ep, "loss": tot / n}
        if Xte is not None:
            rec["test_acc"] = accuracy(net, Xte, yte)
        hist.append(rec)
        if verbose:
            print(f"  ep {ep:02d} loss {rec['loss']:.4f}" + (f" test {rec.get('test_acc', 0):.4f}" if Xte is not None else ""), flush=True)
    return hist


def train_mlp(dims, Xtr, ytr, Xte, yte, seed=0, epochs=30, lr=1e-3, verbose=False):
    net = MLP(dims, seed=seed)
    hist = train(net, Xtr, ytr, epochs=epochs, lr=lr, seed=seed, verbose=verbose)
    return net, accuracy(net, Xte, yte), hist
