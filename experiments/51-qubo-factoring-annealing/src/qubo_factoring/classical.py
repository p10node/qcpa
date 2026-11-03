"""Classical referees: trial division, Pollard rho (Brent's variant), Fermat's difference of squares, and an exact
MILP (HiGHS via scipy.optimize.milp) on the column equations with McCormick-linearised products."""
from __future__ import annotations
from math import gcd, isqrt
import time
import numpy as np


def trial_division(N: int) -> tuple[int, int]:
    """Smallest odd factor >= 3 by trial division; returns (factor, number of divisions)."""
    k = 0
    for d in range(3, isqrt(N) + 1, 2):
        k += 1
        if N % d == 0:
            return d, k
    return N, k


def pollard_brent(N: int, seed: int = 0, max_iter: int = 10 ** 7) -> tuple[int, int]:
    """Brent's cycle-finding variant of Pollard's rho with f(x) = x^2 + c (mod N), batched gcds (m = 32).
    Returns (nontrivial factor, number of f evaluations). Restarts with a new c on failure."""
    rng = np.random.default_rng(seed)
    evals = 0
    while evals < max_iter:
        y = int(rng.integers(1, N)); c = int(rng.integers(1, N)); m = 32
        g = r = qacc = 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % N; evals += 1
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % N; evals += 1
                    qacc = qacc * abs(x - y) % N
                g = gcd(qacc, N); k += m
            r *= 2
        if g == N:
            while True:
                ys = (ys * ys + c) % N; evals += 1
                g = gcd(abs(x - ys), N)
                if g > 1:
                    break
        if 1 < g < N:
            return g, evals
    return N, evals


def fermat(N: int, max_iter: int = 10 ** 8) -> tuple[int, int]:
    """Fermat: a = ceil(sqrt N), a += 1 until a^2 - N is a square. Returns (factor, iterations).
    Iterations ~ (q - p)^2 / (8 sqrt N): one step when the factors are close."""
    a = isqrt(N)
    if a * a < N:
        a += 1
    for it in range(1, max_iter + 1):
        b2 = a * a - N
        b = isqrt(b2)
        if b * b == b2:
            return a - b, it
        a += 1
    return N, max_iter


def timed(fn, *args, repeats: int = 20):
    """Median wall-clock of fn(*args) over `repeats` calls (s) and its last return value."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns(); out = fn(*args); ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) * 1e-9, out


def milp_factor(sp, time_limit: float = 30.0) -> dict:
    """Exact feasibility MILP: column equations (tight carries, fixed LSB/MSB, no rule-based elimination) with
    products w = p_i q_k linearised by McCormick (w <= p, w <= q, w >= p + q - 1)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from .encoding import column_system, fix_known_bits, ONE
    S = column_system(sp); fix_known_bits(S)
    live = sorted(S.live_vars())
    monos2 = sorted({m for p in S.cols.values() for m in p if len(m) == 2}, key=lambda m: sorted(m))
    idx = {v: i for i, v in enumerate(live)}
    widx = {m: len(live) + k for k, m in enumerate(monos2)}
    nv = len(live) + len(monos2)
    rows, lb, ub = [], [], []
    for poly in S.cols.values():
        if not poly:
            continue
        r = np.zeros(nv)
        for m, a in poly.items():
            if m == ONE:
                continue
            r[widx[m] if len(m) == 2 else idx[next(iter(m))]] += a
        c = -poly.get(ONE, 0)
        rows.append(r); lb.append(c); ub.append(c)
    for m, w in widx.items():
        u, v = sorted(m)
        for x in (u, v):
            r = np.zeros(nv); r[w] = 1; r[idx[x]] = -1; rows.append(r); lb.append(-np.inf); ub.append(0)
        r = np.zeros(nv); r[w] = 1; r[idx[u]] = -1; r[idx[v]] = -1; rows.append(r); lb.append(-1); ub.append(np.inf)
    t0 = time.perf_counter()
    res = milp(np.zeros(nv), constraints=[LinearConstraint(np.array(rows), lb, ub)], integrality=np.ones(nv),
               bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
    t = time.perf_counter() - t0
    ok = False
    if res.x is not None:
        x = np.round(res.x).astype(int)
        val = {v: x[idx[v]] for v in live}
        p = sum(S.value_of(v, val) << i for i, v in enumerate(S.P))
        q = sum(S.value_of(v, val) << k for k, v in enumerate(S.Q))
        ok = p * q == sp.N
    return {"time_s": t, "solved": bool(ok), "status": int(res.status), "n_vars": nv, "n_rows": len(rows)}
