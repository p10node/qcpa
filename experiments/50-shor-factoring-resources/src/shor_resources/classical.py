"""Classical referees: timed trial division, Pollard-Brent rho and brute-force order finding."""
from __future__ import annotations

import time

import numpy as np

from .numtheory import mult_order, pollard_brent, random_semiprime, trial_division


def _median_time(fn, reps: int) -> float:
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        ts[i] = time.perf_counter_ns() - t0
    return float(np.median(ts)) / 1e3          # microseconds


def time_small(N: int, a: int, seed: int, reps: int = 2000) -> dict:
    rng = np.random.default_rng([seed, N, 7])
    p_td = trial_division(N)
    p_rho = pollard_brent(N, rng)
    assert N % p_td == 0 and 1 < p_td < N and N % p_rho == 0 and 1 < p_rho < N
    return {"N": N, "trial_division_factor": p_td, "pollard_factor": p_rho,
            "trial_division_us": _median_time(lambda: trial_division(N), reps),
            "pollard_brent_us": _median_time(lambda: pollard_brent(N, rng), reps),
            "brute_force_order_us": _median_time(lambda: mult_order(a, N), reps),
            "order_a": a, "order": mult_order(a, N)}


def pollard_scaling(bit_sizes, seed: int, per_size: int = 5) -> list[dict]:
    """Pollard-Brent on random balanced semiprimes: time grows ~ N^{1/4} (context, not the record method)."""
    out = []
    for b in bit_sizes:
        rng = np.random.default_rng([seed, b, 11])
        ts = []
        for _ in range(per_size):
            N = random_semiprime(b, rng)
            t0 = time.perf_counter()
            p = pollard_brent(N, rng)
            ts.append(time.perf_counter() - t0)
            assert N % p == 0 and 1 < p < N
        out.append({"bits": b, "median_s": float(np.median(ts)), "max_s": float(np.max(ts)), "instances": per_size})
    return out
