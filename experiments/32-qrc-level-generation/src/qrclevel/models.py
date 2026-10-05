"""Next-column generators trained on the level set: Markov chains (order 1 / 2, Laplace-smoothed), a quantum
reservoir readout, an echo-state-network readout of equal feature count, and 1-D wave-function collapse driven by
the training adjacency set. All sample levels autoregressively from a (context -> next-column) distribution."""
from __future__ import annotations
import numpy as np
from qcore.ir import Circuit, Gate, gate_matrix
from .dm import DensityMatrix, circuit_unitary
from .levels import K, GROUND


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Markov:
    def __init__(self, order: int = 1, alpha: float = 0.5):
        self.order = order; self.alpha = alpha; self.counts: dict = {}

    def fit(self, levels):
        for lvl in levels:
            for t in range(self.order, len(lvl)):
                ctx = tuple(lvl[t - self.order:t]); self.counts.setdefault(ctx, np.zeros(K)); self.counts[ctx][lvl[t]] += 1
        return self

    def probs(self, history):
        ctx = tuple(history[-self.order:]) if len(history) >= self.order else tuple([GROUND] * (self.order - len(history)) + list(history))
        c = self.counts.get(ctx, np.zeros(K)) + self.alpha
        return c / c.sum()

    def sample(self, rng, length):
        lvl = [GROUND]
        while len(lvl) < length:
            lvl.append(int(rng.choice(K, p=self.probs(lvl))))
        return lvl

    def nll(self, levels):
        tot, n = 0.0, 0
        for lvl in levels:
            for t in range(1, len(lvl)):
                tot -= np.log(self.probs(lvl[:t])[lvl[t]]); n += 1
        return tot / n


class RidgeSoftmax:
    """Multinomial logistic readout by a few Newton-free iterations of gradient descent with L2 (small problem)."""
    def __init__(self, lam: float = 1e-2, iters: int = 300, lr: float = 0.5):
        self.lam = lam; self.iters = iters; self.lr = lr

    def fit(self, X, y):
        X = np.hstack([X, np.ones((len(X), 1))]); self.mu = X.mean(axis=0); self.sd = X.std(axis=0) + 1e-9; self.sd[-1] = 1.0; self.mu[-1] = 0.0
        Xn = (X - self.mu) / self.sd; Y = np.eye(K)[y]; W = np.zeros((Xn.shape[1], K))
        for _ in range(self.iters):
            P = softmax(Xn @ W); G = Xn.T @ (P - Y) / len(Xn) + self.lam * W; W -= self.lr * G
        self.W = W; return self

    def probs(self, x):
        x = np.append(np.asarray(x, float), 1.0); return softmax(((x - self.mu) / self.sd) @ self.W)


class ReservoirGenerator:
    """Generic reservoir + readout: features(history) -> softmax over next column."""
    def __init__(self, reservoir, lam: float = 1e-2):
        self.res = reservoir; self.readout = RidgeSoftmax(lam)

    def fit(self, levels):
        X, y = [], []
        for lvl in levels:
            feats = self.res.run(lvl[:-1])
            X.append(feats); y.extend(lvl[1:])
        self.readout.fit(np.vstack(X), np.array(y)); return self

    def sample(self, rng, length):
        lvl = [GROUND]; state = self.res.init_state()
        f = self.res.step(state, lvl[0])
        while len(lvl) < length:
            c = int(rng.choice(K, p=self.readout.probs(f))); lvl.append(c); f = self.res.step(state, c)
        return lvl

    def nll(self, levels):
        tot, n = 0.0, 0
        for lvl in levels:
            F = self.res.run(lvl[:-1])
            for t in range(len(lvl) - 1):
                tot -= np.log(self.readout.probs(F[t])[lvl[t + 1]] + 1e-12); n += 1
        return tot / n


class QuantumReservoir:
    """n = K qubits; column c is injected as RY(pi) on qubit c after resetting all K input qubits to |0> (one-hot
    encoding = a fresh basis state per step); a fixed random unitary (RX/RZ + CZ ring, `depth` layers) mixes it with
    the persistent register; features = <X>, <Y>, <Z> of every qubit (3K) plus `taps` delayed copies.
    With reset on every qubit the register would carry no memory, so only the input qubit for the current column is
    reset; the other K-1 qubits keep their state."""
    def __init__(self, depth: int = 2, taps: int = 3, seed: int = 0):
        self.n = K; self.depth = depth; self.taps = taps
        rng = np.random.default_rng(seed); c = Circuit(K)
        for _ in range(depth):
            for q in range(K):
                c.rx(float(rng.uniform(0, 2 * np.pi)), q); c.rz(float(rng.uniform(0, 2 * np.pi)), q)
            for q in range(K):
                c.cz(q, (q + 1) % K)
        self.U = circuit_unitary(c); self.n_ops = len(c); self.RY = gate_matrix(Gate("ry", (0,), (np.pi,)))
        self.n_features = 3 * K * taps

    def init_state(self):
        return {"dm": DensityMatrix.zero(K), "hist": []}

    def step(self, state, c: int):
        dm = state["dm"]; dm.reset(c); dm.apply(self.RY, (c,)); dm.apply_full(self.U)
        f = dm.pauli_features(); state["hist"].append(f)
        h = state["hist"]; feats = [h[-1 - k] if len(h) > k else h[0] for k in range(self.taps)]
        return np.concatenate(feats)

    def run(self, seq):
        st = self.init_state(); return np.vstack([self.step(st, c) for c in seq])


class EchoState:
    """Classical ESN with the same feature count (3K*taps units), tanh, spectral radius 0.9, one-hot input."""
    def __init__(self, taps: int = 3, seed: int = 0, rho: float = 0.9, leak: float = 0.5):
        self.N = 3 * K * taps; rng = np.random.default_rng(seed)
        W = rng.normal(size=(self.N, self.N)); W *= rho / max(abs(np.linalg.eigvals(W)))
        self.W = W; self.Win = rng.uniform(-1, 1, size=(self.N, K)); self.leak = leak; self.n_features = self.N

    def init_state(self):
        return {"h": np.zeros(self.N)}

    def step(self, state, c: int):
        x = np.zeros(K); x[c] = 1.0
        state["h"] = (1 - self.leak) * state["h"] + self.leak * np.tanh(self.W @ state["h"] + self.Win @ x)
        return state["h"].copy()

    def run(self, seq):
        st = self.init_state(); return np.vstack([self.step(st, c) for c in seq])


class WFC:
    """1-D wave-function collapse: allowed (prev -> next) pairs from the training set (plus order-2 triples as an
    option); collapse left to right choosing uniformly among allowed columns, with backtracking on contradiction.
    A pure constraint generator: no frequency information beyond the allowed set."""
    def __init__(self, order: int = 2):
        self.order = order; self.allowed: set = set()

    def fit(self, levels):
        for lvl in levels:
            for t in range(self.order, len(lvl)):
                self.allowed.add(tuple(lvl[t - self.order:t + 1]))
        return self

    def sample(self, rng, length, max_backtracks: int = 200):
        lvl = [GROUND] * self.order; bt = 0
        while len(lvl) < length:
            ctx = tuple(lvl[-self.order:]); options = [c for c in range(K) if ctx + (c,) in self.allowed]
            if not options:
                bt += 1
                if bt > max_backtracks:
                    return lvl + [GROUND] * (length - len(lvl))
                lvl.pop(); continue
            lvl.append(int(rng.choice(options)))
        return lvl


# ---------------------------------------------------------------- constraint filter ("WFC filter" of the catalog)
def prefix_ok(prefix) -> bool:
    from .levels import playable, GROUND as _G
    return playable(list(prefix) + [_G])[0]


def constrained_sample(model, rng, length: int, max_resample: int = 50) -> list:
    """Autoregressive sampling from the model's next-column distribution restricted to columns that keep the prefix
    playable (renormalised); falls back to ground if nothing is allowed. Works for Markov and reservoir generators."""
    from .levels import GROUND as _G
    lvl = [_G]
    state = model.res.init_state() if isinstance(model, ReservoirGenerator) else None
    f = model.res.step(state, lvl[0]) if state is not None else None
    while len(lvl) < length:
        p = model.readout.probs(f) if state is not None else model.probs(lvl)
        allowed = [c for c in range(K) if prefix_ok(lvl + [c])]
        if not allowed:
            c = _G
        else:
            q = p[allowed] / p[allowed].sum(); c = int(rng.choice(allowed, p=q))
        lvl.append(c)
        if state is not None:
            f = model.res.step(state, c)
    if lvl[-1] != _G:
        lvl[-1] = _G
    return lvl
