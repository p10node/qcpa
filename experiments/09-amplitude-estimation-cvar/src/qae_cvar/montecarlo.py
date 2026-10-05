"""Classical Monte Carlo baseline: estimate a tail probability (or any Bernoulli-indicator
expectation) by sampling. Two ways, to show they agree: (a) sample directly from the exact pmf
with numpy, (b) sample the *loaded quantum circuit* (state_prep + comparator) via
`backend.run(...)`, i.e. measure the tail ancilla after preparing A_tail on the chosen backend."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qcore import Circuit


@dataclass
class MCResult:
    estimate: float
    ci_lo: float
    ci_hi: float
    n_samples: int


def mc_from_pmf(pmf, threshold: int, n_samples: int, rng: np.random.Generator) -> MCResult:
    idx = rng.choice(len(pmf), size=n_samples, p=pmf)
    hits = int(np.sum(idx >= threshold))
    return _wilson(hits, n_samples)


def mc_from_circuit(backend, A_tail: Circuit, tail_qubit: int, n_samples: int) -> MCResult:
    c = A_tail.copy()
    c.measure(tail_qubit)
    res = backend.run(c, shots=n_samples)
    hits = sum(cnt for bit, cnt in res.counts.items() if bit[0] == "1")
    return _wilson(hits, n_samples)


def hoeffding_samples_needed(epsilon: float, alpha: float) -> int:
    """N such that a Hoeffding/CLT bound gives a two-sided (1-alpha) CI of half-width epsilon
    for a probability estimate: N = ceil( ln(2/alpha) / (2*epsilon^2) )."""
    return int(np.ceil(np.log(2.0 / alpha) / (2.0 * epsilon ** 2)))


def _wilson(hits: int, n: int, z: float = 1.959963984540054) -> MCResult:
    """Wilson score 95% CI for a binomial proportion (robust at small p, unlike normal approx)."""
    if n == 0:
        return MCResult(0.0, 0.0, 1.0, 0)
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return MCResult(p, max(0.0, center - half), min(1.0, center + half), n)


def mc_from_sampler(sampler, n_samples: int) -> MCResult:
    """Monte Carlo via the *quantum* circuit at Grover power k = 0: preparing A and measuring the
    objective qubit once is exactly one classical sample of the indicator, and costs one oracle
    query. This makes the query axis directly comparable with IQAE/MLAE."""
    hits = sampler.sample(0, n_samples)
    return _wilson(hits, n_samples)


def mc_var_cvar(pmf, values, level: float, n_samples: int, rng: np.random.Generator) -> tuple[float, float]:
    """Classical MC ground-truth baseline: empirical VaR/CVaR from `n_samples` draws of the pmf.
    One draw = one evaluation of the loss model = one 'oracle query' in the comparison."""
    idx = rng.choice(len(pmf), size=n_samples, p=pmf)
    x = np.asarray(values)[idx]
    var = float(np.quantile(x, level, method="inverted_cdf"))
    tail = x[x >= var]
    return var, float(tail.mean()) if tail.size else var
