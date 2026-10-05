"""Classical baselines for the rhythm generation benchmark.

Every model exposes ``fit(train_bits)``, ``sample(n, rng) -> list[str]`` and,
where the density is tractable, ``logprob(bits) -> float`` (natural log).
BernoulliRBM's partition function is intractable without AIS, and the
memorisation baseline is not a well-behaved density estimator either --
both are noted "N/A" for NLL rather than faked (EXPERIMENT_CONTRACT rule 4:
report honestly).
"""
from __future__ import annotations

import numpy as np

N_STEPS = 16
EPS = 1e-9


def _to_array(bits_list: list[str]) -> np.ndarray:
    return np.array([[int(c) for c in b] for b in bits_list], dtype=float)


class PositionMarkovChain:
    """First-order Markov chain over the 16 steps, transition tables conditioned on
    *position* (15 independent 2x2 tables, one per step-pair) plus a Bernoulli prior
    for step 0. Laplace-smoothed MLE."""

    name = "markov"

    def __init__(self, n_steps: int = N_STEPS, alpha: float = 1.0):
        self.n_steps = n_steps
        self.alpha = alpha
        self.p0 = 0.5
        self.trans = np.full((n_steps - 1, 2), 0.5)  # trans[t, x_t] = P(x_{t+1}=1 | x_t)

    def fit(self, train_bits: list[str]) -> "PositionMarkovChain":
        X = _to_array(train_bits)
        m = len(X)
        a = self.alpha
        self.p0 = (X[:, 0].sum() + a) / (m + 2 * a)
        for t in range(self.n_steps - 1):
            for x_t in (0, 1):
                mask = X[:, t] == x_t
                denom = mask.sum()
                num = X[mask, t + 1].sum() if denom > 0 else 0.0
                self.trans[t, x_t] = (num + a) / (denom + 2 * a)
        return self

    def logprob(self, bits: str) -> float:
        x = [int(c) for c in bits]
        lp = np.log(self.p0 if x[0] == 1 else 1 - self.p0)
        for t in range(self.n_steps - 1):
            p1 = self.trans[t, x[t]]
            lp += np.log(p1 if x[t + 1] == 1 else 1 - p1)
        return float(lp)

    def sample(self, n: int, rng: np.random.Generator) -> list[str]:
        out = []
        for _ in range(n):
            x = [1 if rng.random() < self.p0 else 0]
            for t in range(self.n_steps - 1):
                p1 = self.trans[t, x[-1]]
                x.append(1 if rng.random() < p1 else 0)
            out.append("".join(map(str, x)))
        return out

    def exact_distribution(self) -> np.ndarray:
        """Full 2**n_steps distribution, built by extending the joint one position at a
        time: dp[..., a, b] = dp[..., a] * T_t[a, b] broadcasts a new trailing axis
        (x_t = b) onto the running joint tensor without marginalising the previous axis
        (x_{t-1} = a) -- O(n_steps) instead of O(2**n_steps)."""
        dp = np.array([1 - self.p0, self.p0])
        for t in range(self.n_steps - 1):
            p1_0, p1_1 = self.trans[t, 0], self.trans[t, 1]
            T = np.array([[1 - p1_0, p1_0], [1 - p1_1, p1_1]])
            dp = dp[..., :, None] * T
        return dp.reshape(-1)


class BernoulliProduct:
    """Independent per-position Bernoulli(theta_t), Laplace-smoothed MLE."""

    name = "bernoulli"

    def __init__(self, n_steps: int = N_STEPS, alpha: float = 1.0):
        self.n_steps = n_steps
        self.alpha = alpha
        self.theta = np.full(n_steps, 0.5)

    def fit(self, train_bits: list[str]) -> "BernoulliProduct":
        X = _to_array(train_bits)
        m = len(X)
        a = self.alpha
        self.theta = (X.sum(axis=0) + a) / (m + 2 * a)
        return self

    def logprob(self, bits: str) -> float:
        x = np.array([int(c) for c in bits], dtype=float)
        return float(np.sum(x * np.log(self.theta) + (1 - x) * np.log(1 - self.theta)))

    def sample(self, n: int, rng: np.random.Generator) -> list[str]:
        draws = (rng.random((n, self.n_steps)) < self.theta[None, :]).astype(int)
        return ["".join(map(str, row)) for row in draws]

    def exact_distribution(self) -> np.ndarray:
        """Full 2**n_steps distribution as the Kronecker product of the n_steps per-bit
        [1-theta_t, theta_t] vectors (independence -> the joint factorises exactly)."""
        from functools import reduce
        vecs = [np.array([1 - t, t]) for t in self.theta]
        return reduce(np.kron, vecs)


class RBMBaseline:
    """sklearn BernoulliRBM (16 visible, `n_hidden` hidden), Gibbs sampling.

    NLL is intractable (partition function needs AIS) -- `logprob` raises
    NotImplementedError, and the experiment reports "N/A" for this model,
    per EXPERIMENT_CONTRACT rule 4 (report honestly rather than fake it).
    """

    name = "rbm"

    def __init__(self, n_steps: int = N_STEPS, n_hidden: int = 32, seed: int = 0, n_iter: int = 200):
        from sklearn.neural_network import BernoulliRBM
        self.n_steps = n_steps
        self.rbm = BernoulliRBM(n_components=n_hidden, learning_rate=0.05, n_iter=n_iter,
                                 batch_size=16, random_state=seed)
        self._train_X: np.ndarray | None = None

    def fit(self, train_bits: list[str]) -> "RBMBaseline":
        X = _to_array(train_bits)
        self._train_X = X
        self.rbm.fit(X)
        return self

    def logprob(self, bits: str) -> float:
        raise NotImplementedError("BernoulliRBM likelihood needs AIS; not computed (see README S6)")

    def sample(self, n: int, rng: np.random.Generator, burn_in: int = 100, thin: int = 5) -> list[str]:
        """Gibbs chain seeded at a random training pattern; discard `burn_in` sweeps,
        then keep one sample every `thin` sweeps to reduce autocorrelation."""
        m = len(self._train_X)
        v = self._train_X[rng.integers(0, m)].copy()
        self.rbm.random_state = np.random.RandomState(int(rng.integers(0, 2 ** 31 - 1)))
        for _ in range(burn_in):
            v = self.rbm.gibbs(v)
        out = []
        while len(out) < n:
            for _ in range(thin):
                v = self.rbm.gibbs(v)
            out.append("".join(str(int(b)) for b in v))
        return out

    def estimate_distribution(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Monte-Carlo empirical distribution from `n_samples` Gibbs draws -- NOT an exact
        density (the RBM's partition function is intractable, see `logprob`); used only to
        get an approximate MMD^2 against the held-out set on the same footing as the other
        models. Flagged "estimated" wherever it is reported."""
        samples = self.sample(n_samples, rng)
        idx = [int(b, 2) for b in samples]
        v = np.zeros(2 ** self.n_steps)
        for i in idx:
            v[i] += 1.0
        return v / v.sum()


class MemorisationBaseline:
    """Copy a training pattern and flip one random bit. Not a proper density estimator
    over the full 2**n space in a way we report NLL for (see README S6); still fully
    well-defined for sampling-based metrics (novelty, diversity, syncopation, ...)."""

    name = "memorisation"

    def __init__(self, n_steps: int = N_STEPS):
        self.n_steps = n_steps
        self.train_bits: list[str] = []

    def fit(self, train_bits: list[str]) -> "MemorisationBaseline":
        self.train_bits = list(train_bits)
        return self

    def sample(self, n: int, rng: np.random.Generator) -> list[str]:
        out = []
        m = len(self.train_bits)
        for _ in range(n):
            base = list(self.train_bits[rng.integers(0, m)])
            i = rng.integers(0, self.n_steps)
            base[i] = "0" if base[i] == "1" else "1"
            out.append("".join(base))
        return out

    def exact_distribution(self) -> np.ndarray:
        """Exact closed form: p(x) = (1/(m*n)) * #{(train pattern, bit position) pairs
        whose single-bit flip equals x}. O(m*n), no sampling needed."""
        m = len(self.train_bits)
        v = np.zeros(2 ** self.n_steps)
        for b in self.train_bits:
            idx = int(b, 2)
            for i in range(self.n_steps):
                v[idx ^ (1 << (self.n_steps - 1 - i))] += 1.0
        return v / (m * self.n_steps)
