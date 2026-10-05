"""Synthetic discretised portfolio-loss distributions (no external data, generated from scipy CDFs).

Loss L is binned on 2^m equal-width bins over [lo, hi]; bin i carries loss value lo + (i + 1/2) * delta.
Mass below lo / above hi is absorbed in the first / last bin (documented in README).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

# parameters chosen so that VaR_0.95 lies in the upper third of the grid (no real data fitted)
LOSS_MODELS: dict[str, dict] = {
    "lognormal": {"mu": 0.0, "sigma": 0.5, "lo": 0.0, "hi": 4.0},
    "student_t": {"df": 3.0, "loc": 1.0, "scale": 0.4, "lo": -1.0, "hi": 5.0},
}


@dataclass(frozen=True)
class LossGrid:
    name: str
    m: int
    lo: float
    hi: float
    params: dict = field(default_factory=dict)
    pmf: np.ndarray = field(default_factory=lambda: np.ones(1))

    @property
    def n_bins(self) -> int:
        return 2 ** self.m

    @property
    def delta(self) -> float:
        return (self.hi - self.lo) / self.n_bins

    def value(self, idx) -> np.ndarray | float:
        """Loss value of bin index (float indices allowed: interpolated CVaR)."""
        return self.lo + (np.asarray(idx, dtype=float) + 0.5) * self.delta


def _frozen(name: str, params: dict):
    if name == "lognormal":
        return stats.lognorm(s=params["sigma"], scale=float(np.exp(params["mu"])))
    if name == "student_t":
        return stats.t(df=params["df"], loc=params["loc"], scale=params["scale"])
    raise KeyError(name)


def discretise(dist, m: int, lo: float, hi: float) -> np.ndarray:
    edges = np.linspace(lo, hi, 2 ** m + 1)
    cdf = dist.cdf(edges)
    p = np.diff(cdf)
    p[0] += cdf[0]
    p[-1] += 1.0 - cdf[-1]
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def make_loss_grid(name: str, m: int) -> LossGrid:
    params = dict(LOSS_MODELS[name])
    lo, hi = params.pop("lo"), params.pop("hi")
    pmf = discretise(_frozen(name, params), m, lo, hi)
    return LossGrid(name, m, lo, hi, params, pmf)


def reweight_tail(pmf: np.ndarray, threshold: int, a: float) -> np.ndarray:
    """Rescale the mass of bins >= threshold to exactly `a`, keeping the shape of both parts (bias study)."""
    pmf = np.asarray(pmf, dtype=float)
    tail = pmf[threshold:].sum()
    body = 1.0 - tail
    out = pmf.copy()
    out[threshold:] *= a / tail
    out[:threshold] *= (1.0 - a) / body
    return out / out.sum()
