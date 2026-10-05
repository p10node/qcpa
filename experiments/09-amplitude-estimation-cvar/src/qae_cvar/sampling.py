"""Shot sampling for amplitude estimation, with an explicit query budget.

Every QAE variant here consumes the same primitive: "run A Q^k, measure the objective qubit,
`shots` times, count the 1s". That primitive costs (2k+1) applications of A / A-dagger per shot,
which is the *oracle-query* unit used on the x-axis of results/query_scaling.png.

Two implementations:

* ``DirectSampler``  -- literally ``backend.run(A;Q^k;measure(objective), shots)``. This is the
  execution model of a real device and is what the tests check.
* ``ExactShotSampler`` -- asks the backend for the exact good-state probability of the *same real
  circuit* (``backend.probabilities`` on ``A;Q^k``) once per distinct k, caches it, and then draws
  ``Binomial(shots, p)`` with the backend RNG. Identical in distribution to ``DirectSampler``
  (verified in tests/test_qae.py::test_exact_sampler_agrees_with_backend_run) but the statevector
  is only computed once per k instead of once per repetition, which is what makes the 200-repetition
  bias study affordable. run.py uses this one and says so in the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qcore import Circuit

from .oracle import apply_power


@dataclass
class QueryLedger:
    queries: int = 0          # sum over calls of shots * (2k+1)
    shots: int = 0
    calls: int = 0
    max_k: int = 0
    ks: list[int] = field(default_factory=list)

    def charge(self, k: int, shots: int) -> None:
        self.queries += shots * (2 * k + 1)
        self.shots += shots
        self.calls += 1
        self.max_k = max(self.max_k, k)
        self.ks.append(k)


class _BaseSampler:
    """Holds A, Q, the objective qubit and the running query ledger."""

    def __init__(self, backend, A: Circuit, Q: Circuit, objective: int, k_max: int = 64):
        self.backend = backend
        self.A = A
        self.Q = Q
        self.objective = objective
        self.k_max = k_max
        self.ledger = QueryLedger()

    def reset(self) -> None:
        self.ledger = QueryLedger()

    def circuit(self, k: int) -> Circuit:
        if k > self.k_max:
            raise ValueError(f"k={k} exceeds k_max={self.k_max}")
        c = self.A.copy()
        apply_power(c, self.Q, k)
        return c

    def good_probability(self, k: int) -> float:
        raise NotImplementedError

    def sample(self, k: int, shots: int) -> int:
        raise NotImplementedError


class DirectSampler(_BaseSampler):
    """One ``backend.run`` per call: the literal execution model."""

    def good_probability(self, k: int) -> float:
        p = self.backend.probabilities(self.circuit(k))
        t = p.reshape([2] * self.A.n_qubits)
        return float(np.moveaxis(t, self.objective, 0)[1].sum())

    def sample(self, k: int, shots: int) -> int:
        c = self.circuit(k)
        c.measure(self.objective)
        res = self.backend.run(c, shots=shots)
        self.ledger.charge(k, shots)
        return sum(cnt for bit, cnt in res.counts.items() if bit[0] == "1")


class ExactShotSampler(_BaseSampler):
    """Exact good-state probability from the backend (cached per k) + binomial shot noise."""

    def __init__(self, backend, A: Circuit, Q: Circuit, objective: int, k_max: int = 64):
        super().__init__(backend, A, Q, objective, k_max)
        self._cache: dict[int, float] = {}
        self._built_k = 0
        self._built = A.copy()

    def good_probability(self, k: int) -> float:
        if k not in self._cache:
            if k < self._built_k:                      # cannot un-apply Q: rebuild
                self._built, self._built_k = self.A.copy(), 0
            if k > self.k_max:
                raise ValueError(f"k={k} exceeds k_max={self.k_max}")
            while self._built_k < k:
                self._built.compose(self.Q)
                self._built_k += 1
            p = self.backend.probabilities(self._built)
            t = p.reshape([2] * self.A.n_qubits)
            self._cache[k] = float(np.clip(np.moveaxis(t, self.objective, 0)[1].sum(), 0.0, 1.0))
        return self._cache[k]

    def sample(self, k: int, shots: int) -> int:
        p = self.good_probability(k)
        self.ledger.charge(k, shots)
        return int(self.backend.rng.binomial(shots, p))
