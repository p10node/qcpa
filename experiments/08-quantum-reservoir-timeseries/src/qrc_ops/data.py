"""Synthetic DevOps telemetry + literature calibration tasks.

Everything is generated locally from a seeded ``numpy.random.Generator``; no network
access, no files read at import time (contract rule 7).

Telemetry model (5-minute scrape interval, so 288 samples/day, 2016 samples/week):

* ``cpu``     -- utilisation %, daily sinusoid + weekly modulation + AR(2) coloured
                 noise + exponentially-decaying load spikes.
* ``latency`` -- p95 request latency (ms) = baseline + queueing nonlinearity
                 a*rho/(1-rho) with rho = cpu/100 (M/M/1 waiting-time form) +
                 heavy-tailed (Student-t, df=3) noise.
* ``errors``  -- error rate in [0,1]: floor + logistic ramp once CPU saturates +
                 Gamma jitter.

Six labelled incident windows (20-60 steps) are injected with a trapezoidal
envelope: latency x3, CPU pushed toward saturation, additive error step.

Calibration tasks: Mackey-Glass (tau=17) and NARMA-10, the two standard reservoir
computing benchmarks (Jaeger 2001; Atiya & Parlos 2000).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLES_PER_DAY = 288          # 5-minute scrape interval
SAMPLES_PER_WEEK = 7 * SAMPLES_PER_DAY

# incident windows as fractions of the series, so --quick keeps the same layout
INCIDENT_FRACTIONS = (0.10, 0.30, 0.50, 0.70, 0.82, 0.93)


@dataclass
class Telemetry:
    """Three aligned series plus ground-truth incident windows."""
    cpu: np.ndarray
    latency: np.ndarray
    errors: np.ndarray
    incidents: list[tuple[int, int]]        # [start, end) inclusive-exclusive
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.cpu)

    def label_mask(self) -> np.ndarray:
        m = np.zeros(len(self), dtype=bool)
        for a, b in self.incidents:
            m[a:b] = True
        return m


def _ar2(n: int, rng: np.random.Generator, phi1: float = 0.60, phi2: float = -0.25,
         sigma: float = 1.5) -> np.ndarray:
    """AR(2) process; roots inside the unit circle for phi1=0.6, phi2=-0.25."""
    e = np.zeros(n)
    eps = rng.normal(0.0, sigma, n)
    for t in range(2, n):
        e[t] = phi1 * e[t - 1] + phi2 * e[t - 2] + eps[t]
    return e


def _load_spikes(n: int, rng: np.random.Generator, rate: float = 1 / 200.0,
                 decay: float = 12.0) -> np.ndarray:
    """Poisson arrivals with exponentially decaying amplitude (deploys, batch jobs)."""
    s = np.zeros(n)
    n_spikes = max(1, rng.poisson(rate * n))
    for _ in range(n_spikes):
        t0 = int(rng.integers(0, n))
        amp = float(rng.uniform(8.0, 25.0))
        k = np.arange(n - t0)
        s[t0:] += amp * np.exp(-k / decay)
    return s


def _trapezoid(length: int) -> np.ndarray:
    """Envelope in [0,1]: 20% ramp-up, flat, 20% ramp-down."""
    r = max(1, int(round(0.2 * length)))
    env = np.ones(length)
    env[:r] = np.linspace(0.0, 1.0, r, endpoint=False)
    env[length - r:] = np.linspace(1.0, 0.0, r, endpoint=False)
    return env


def devops_telemetry(n: int = 3000, seed: int = 0, n_incidents: int = 6) -> Telemetry:
    """Seeded synthetic CPU / p95-latency / error-rate telemetry with labelled incidents."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)

    # ---- CPU -------------------------------------------------------------
    daily = 18.0 * np.sin(2 * np.pi * t / SAMPLES_PER_DAY - 0.7)
    weekly = 8.0 * np.sin(2 * np.pi * t / SAMPLES_PER_WEEK)          # weekday/weekend
    weekly_gain = 1.0 + 0.25 * np.sin(2 * np.pi * t / SAMPLES_PER_WEEK + 1.1)
    cpu = 45.0 + weekly + weekly_gain * daily + _ar2(n, rng) + _load_spikes(n, rng)

    # ---- incident windows ------------------------------------------------
    fracs = INCIDENT_FRACTIONS[:n_incidents]
    incidents: list[tuple[int, int]] = []
    durations = rng.integers(20, 61, size=len(fracs))
    for f, d in zip(fracs, durations):
        a = int(round(f * n))
        b = min(n, a + int(d))
        if b - a >= 10:
            incidents.append((a, b))

    inc_env = np.zeros(n)
    for a, b in incidents:
        inc_env[a:b] = np.maximum(inc_env[a:b], _trapezoid(b - a))

    # CPU saturation during incidents: pull CPU 70% of the way to 98%
    cpu = cpu + inc_env * 0.70 * (98.0 - cpu)
    cpu = np.clip(cpu, 1.0, 99.0)

    # ---- p95 latency -----------------------------------------------------
    rho = np.clip(cpu / 100.0, 0.0, 0.97)
    queueing = 25.0 * rho / (1.0 - rho)                              # M/M/1 waiting time
    heavy = rng.standard_t(df=3, size=n) * 6.0                       # heavy-tailed jitter
    latency = 120.0 + queueing + heavy
    latency = latency * (1.0 + 2.0 * inc_env)                        # incident: x3 at peak
    latency = np.maximum(latency, 5.0)

    # ---- error rate ------------------------------------------------------
    sat = 1.0 / (1.0 + np.exp(-(cpu - 85.0) / 4.0))
    errors = 0.002 + 0.015 * sat + rng.gamma(2.0, 0.0008, n)
    errors = errors + inc_env * 0.05                                 # incident: error step
    errors = np.clip(errors, 0.0, 1.0)

    meta = {"samples_per_day": SAMPLES_PER_DAY, "samples_per_week": SAMPLES_PER_WEEK,
            "n_incidents": len(incidents), "seed": seed,
            "incident_durations": [int(b - a) for a, b in incidents]}
    return Telemetry(cpu=cpu, latency=latency, errors=errors, incidents=incidents, meta=meta)


# ---------------------------------------------------------------- calibration tasks
def mackey_glass(n: int = 3000, tau: int = 17, seed: int = 0, dt: float = 1.0,
                 beta: float = 0.2, gamma: float = 0.1, p: int = 10,
                 discard: int = 1000) -> np.ndarray:
    """Mackey-Glass delay ODE, RK4, unit sampling. tau=17 is the standard mildly chaotic case.

    dx/dt = beta * x(t-tau) / (1 + x(t-tau)^p) - gamma * x(t)
    """
    rng = np.random.default_rng(seed)
    steps_per_sample = 10
    h = dt / steps_per_sample
    hist_len = int(round(tau / h))
    total = (n + discard) * steps_per_sample + hist_len + 1
    x = np.empty(total)
    x[:hist_len + 1] = 1.2 + 0.05 * rng.standard_normal(hist_len + 1)

    def f(xt: float, xd: float) -> float:
        return beta * xd / (1.0 + xd ** p) - gamma * xt

    for i in range(hist_len, total - 1):
        xd = x[i - hist_len]
        xd_h = x[i - hist_len + 1] if i - hist_len + 1 <= i else xd
        xd_mid = 0.5 * (xd + xd_h)
        k1 = f(x[i], xd)
        k2 = f(x[i] + 0.5 * h * k1, xd_mid)
        k3 = f(x[i] + 0.5 * h * k2, xd_mid)
        k4 = f(x[i] + h * k3, xd_h)
        x[i + 1] = x[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    series = x[hist_len::steps_per_sample]
    return series[discard:discard + n]


def narma10(n: int = 3000, seed: int = 0, order: int = 10,
            burn: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """NARMA-10 (Atiya & Parlos 2000). Returns (u, y), u ~ U(0, 0.5).

    y[t+1] = 0.3 y[t] + 0.05 y[t] sum_{i=0}^{9} y[t-i] + 1.5 u[t-9] u[t] + 0.1
    Occasionally divergent for unlucky seeds; the state is clipped to [-5, 5] and the
    (rare) clipping is reported by ``narma10_is_stable``.
    """
    rng = np.random.default_rng(seed)
    m = n + burn
    u = rng.uniform(0.0, 0.5, m)
    y = np.zeros(m)
    for t in range(order - 1, m - 1):
        y[t + 1] = (0.3 * y[t] + 0.05 * y[t] * np.sum(y[t - order + 1:t + 1])
                    + 1.5 * u[t - order + 1] * u[t] + 0.1)
        y[t + 1] = float(np.clip(y[t + 1], -5.0, 5.0))
    return u[burn:], y[burn:]


def narma10_is_stable(y: np.ndarray, bound: float = 4.9) -> bool:
    return bool(np.max(np.abs(y)) < bound)


# ---------------------------------------------------------------- real-data hook
def load_prometheus_csv(path: str, time_col: str = "timestamp",
                        value_cols: tuple[str, ...] = ("cpu", "latency", "errors"),
                        resample: int | None = None) -> Telemetry:
    """Loader stub for a Prometheus range-query CSV export. NOT called by run.py.

    Expected layout (one row per scrape, header required), e.g. produced by
    ``curl -sG .../api/v1/query_range --data-urlencode 'query=...' | jq -r ...``::

        timestamp,cpu,latency,errors
        1726790400,41.2,131.7,0.0021
        1726790700,43.8,138.2,0.0019

    Incident windows are not present in such an export, so ``incidents`` comes back
    empty; supply them from the on-call/incident tracker before scoring anomaly
    detection. Kept dependency-free (stdlib ``csv``) on purpose.
    """
    import csv

    rows: dict[str, list[float]] = {c: [] for c in (time_col,) + tuple(value_cols)}
    with open(path, newline="") as fh:
        for rec in csv.DictReader(fh):
            for c in rows:
                if c not in rec:
                    raise KeyError(f"column {c!r} missing from {path}")
                rows[c].append(float(rec[c]))
    arrs = {c: np.asarray(v, dtype=float) for c, v in rows.items()}
    if resample and resample > 1:
        k = (len(arrs[time_col]) // resample) * resample
        arrs = {c: v[:k].reshape(-1, resample).mean(axis=1) for c, v in arrs.items()}
    return Telemetry(cpu=arrs[value_cols[0]], latency=arrs[value_cols[1]],
                     errors=arrs[value_cols[2]], incidents=[],
                     meta={"source": path, "resample": resample})
