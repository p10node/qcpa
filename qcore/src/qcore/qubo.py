"""QUBO helpers: build, penalise constraints, brute-force, classical solvers (SA via dwave-neal if installed)."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import numpy as np

from .hamiltonian import Hamiltonian


@dataclass
class QUBO:
    Q: np.ndarray          # upper-triangular or symmetric; energy = x^T Q x + offset
    offset: float = 0.0
    labels: list[str] | None = None

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    def energy(self, x) -> float:
        x = np.asarray(x, float)
        return float(x @ self.Q @ x + self.offset)

    def to_hamiltonian(self) -> Hamiltonian:
        return Hamiltonian.from_qubo(self.Q, self.offset).simplify()

    def bruteforce(self) -> tuple[float, np.ndarray]:
        if self.n > 24:
            raise ValueError("bruteforce limited to 24 vars")
        best, bx = np.inf, None
        for bits in itertools.product([0, 1], repeat=self.n):
            e = self.energy(bits)
            if e < best:
                best, bx = e, np.array(bits)
        return best, bx

    def solve_sa(self, num_reads: int = 100, seed: int | None = None, **kw) -> tuple[float, np.ndarray]:
        """Simulated annealing via dwave-neal (fast C++). Falls back to numpy SA if not installed."""
        try:
            import dimod, neal
        except ImportError:
            return self._sa_numpy(num_reads, seed)
        bqm = dimod.BinaryQuadraticModel.from_qubo({(i, j): self.Q[i, j] + (self.Q[j, i] if i != j else 0)
                                                    for i in range(self.n) for j in range(i, self.n)
                                                    if self.Q[i, j] or self.Q[j, i]}, offset=self.offset)
        ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=num_reads, seed=seed, **kw)
        x = np.array([ss.first.sample.get(i, 0) for i in range(self.n)])   # variables with no nonzero entry are absent from the BQM
        return float(ss.first.energy), x

    def _sa_numpy(self, num_reads=100, seed=None, sweeps=1000, T0=2.0, T1=0.01):
        rng = np.random.default_rng(seed)
        S = self.Q + self.Q.T - np.diag(np.diag(self.Q))
        best, bx = np.inf, None
        for _ in range(num_reads):
            x = rng.integers(0, 2, self.n)
            e = self.energy(x)
            for s in range(sweeps):
                T = T0 * (T1 / T0) ** (s / sweeps)
                i = rng.integers(self.n)
                dx = 1 - 2 * x[i]
                de = dx * (S[i] @ x - S[i, i] * x[i]) + S[i, i] * (dx ** 2 if x[i] == 0 else -1) if False else None
                x2 = x.copy(); x2[i] ^= 1; e2 = self.energy(x2)
                if e2 < e or rng.random() < np.exp(-(e2 - e) / T):
                    x, e = x2, e2
            if e < best:
                best, bx = e, x.copy()
        return float(best), bx

    def add_penalty(self, A: np.ndarray, b: np.ndarray, lam: float) -> "QUBO":
        """Add lam * ||A x - b||^2 as penalty (equality constraints)."""
        A = np.atleast_2d(A).astype(float); b = np.atleast_1d(b).astype(float)
        Q = self.Q + lam * (A.T @ A)
        Q = Q - np.diag(np.diag(lam * A.T @ A)) + np.diag(np.diag(lam * A.T @ A))  # keep diag
        lin = -2 * lam * (A.T @ b)
        Q = Q + np.diag(lin)
        return QUBO(Q, self.offset + lam * float(b @ b), self.labels)

    @staticmethod
    def from_maxcut(graph, weight: str = "weight") -> "QUBO":
        nodes = list(graph.nodes); idx = {v: i for i, v in enumerate(nodes)}
        Q = np.zeros((len(nodes), len(nodes)))
        for u, v, d in graph.edges(data=True):
            w = float(d.get(weight, 1.0)); i, j = idx[u], idx[v]
            Q[i, i] -= w; Q[j, j] -= w; Q[i, j] += 2 * w   # minimise -cut
        return QUBO(Q, 0.0, [str(v) for v in nodes])

    @staticmethod
    def one_hot_assignment(cost: np.ndarray, lam: float) -> "QUBO":
        """Assign each of m items to exactly one of k slots; cost[m,k]; var index = i*k + s."""
        m, k = cost.shape
        n = m * k
        Q = np.zeros((n, n))
        for i in range(m):
            for s in range(k):
                Q[i * k + s, i * k + s] += cost[i, s] - lam
                for s2 in range(s + 1, k):
                    Q[i * k + s, i * k + s2] += 2 * lam
        return QUBO(Q, lam * m)


def bitstring_to_x(b: str) -> np.ndarray:
    return np.array([int(c) for c in b])
