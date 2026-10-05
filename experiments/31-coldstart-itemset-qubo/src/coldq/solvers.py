"""Greedy (Nemhauser et al. 1978), popularity top-k, random, exact max-coverage ILP (HiGHS), local search on true
coverage, simulated bifurcation and SA on the surrogate QUBO, and Golden-Alt / Dannenbring extreme-value estimation
of the optimum from independent sampler restarts."""
from __future__ import annotations
import itertools
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix
from .model import Instance


def greedy(inst: Instance) -> tuple[list[int], dict]:
    t0 = time.perf_counter(); covered = np.zeros(inst.U, bool); S = []
    for _ in range(inst.k):
        gain = (inst.R & ~covered[:, None]).sum(axis=0).astype(float); gain[S] = -1
        i = int(np.argmax(gain)); S.append(i); covered |= inst.R[:, i]
    return S, {"time_s": time.perf_counter() - t0}


def popularity(inst: Instance) -> tuple[list[int], dict]:
    t0 = time.perf_counter()
    return [int(i) for i in np.argsort(-inst.R.sum(axis=0), kind="stable")[:inst.k]], {"time_s": time.perf_counter() - t0}


def random_set(inst: Instance, rng: np.random.Generator) -> list[int]:
    return [int(i) for i in rng.choice(inst.I, inst.k, replace=False)]


def exact_ilp(inst: Instance, time_limit: float = 120.0) -> tuple[list[int] | None, dict]:
    """max sum_u y_u  s.t.  y_u <= sum_i R_ui x_i, sum_i x_i = k, x binary, 0 <= y <= 1."""
    t0 = time.perf_counter(); U, I = inst.U, inst.I; n = I + U
    c = np.zeros(n); c[I:] = -1.0
    A = lil_matrix((U + 1, n))
    for u in range(U):
        A[u, I + u] = 1.0
        for i in np.flatnonzero(inst.R[u]):
            A[u, i] = -1.0
    A[U, :I] = 1.0
    lo = np.concatenate([np.full(U, -np.inf), [inst.k]]); hi = np.concatenate([np.zeros(U), [inst.k]])
    integ = np.zeros(n); integ[:I] = 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(np.zeros(n), np.ones(n)), options={"time_limit": time_limit, "disp": False})
    info = {"time_s": time.perf_counter() - t0, "optimal": res.status == 0}
    if res.x is None:
        return None, info
    return [int(i) for i in np.flatnonzero(res.x[:I] > 0.5)], info


def local_search(inst: Instance, start: list[int], rng: np.random.Generator, iters: int = 500) -> tuple[list[int], dict]:
    """First-improvement swap local search on true coverage."""
    t0 = time.perf_counter(); S = list(start); val = inst.coverage(S); n_eval = 0
    for _ in range(iters):
        i = int(rng.integers(len(S))); j = int(rng.integers(inst.I))
        if j in S:
            continue
        T = S.copy(); T[i] = j; v = inst.coverage(T); n_eval += 1
        if v > val + 1e-12:
            S, val = T, v
    return S, {"time_s": time.perf_counter() - t0, "evals": n_eval}


def enumerate_optimum(inst: Instance, max_subsets: int = 300_000) -> tuple[float, tuple] | None:
    from math import comb
    if comb(inst.I, inst.k) > max_subsets:
        return None
    best, bs = -1.0, None
    for S in itertools.combinations(range(inst.I), inst.k):
        v = inst.coverage(S)
        if v > best + 1e-12:
            best, bs = v, S
    return best, bs


# ---------------------------------------------------------------- simulated bifurcation (same as experiment 27)
def qubo_to_ising(Q: np.ndarray, offset: float = 0.0):
    Qs = (Q + Q.T) / 2.0; d = np.diag(Qs).copy(); off = Qs.copy(); np.fill_diagonal(off, 0.0)
    return -d / 2.0 - off.sum(axis=1) / 2.0, off / 2.0, offset + d.sum() / 2.0 + np.triu(off, 1).sum() / 2.0


def sb_minimize(Q: np.ndarray, offset: float = 0.0, R: int = 64, n_steps: int = 1000, dt: float = 0.25, seed: int = 0, a0: float = 1.0) -> dict:
    h, J, c = qubo_to_ising(Q, offset); n = Q.shape[0]
    Jf = np.zeros((n + 1, n + 1)); Jf[1:, 1:] = J; Jf[0, 1:] = h; Jf[1:, 0] = h; Jc = -Jf
    rng = np.random.default_rng(seed); N = n + 1
    c0 = 0.5 / (np.sqrt(N) * np.sqrt(np.mean(Jc ** 2))) if np.any(Jc) else 0.5 / np.sqrt(N)
    x = rng.uniform(-0.1, 0.1, size=(R, N)); y = rng.uniform(-0.1, 0.1, size=(R, N)); t0 = time.perf_counter()
    for step in range(n_steps):
        at = a0 * step / n_steps
        y = y + dt * ((at - a0) * x + c0 * (np.sign(x) @ Jc)); x = x + dt * a0 * y
        mask = np.abs(x) > 1.0; x = np.clip(x, -1.0, 1.0); y = np.where(mask, 0.0, y)
    s = np.sign(x); s[s == 0] = 1.0; s = s * s[:, :1]
    xs = ((1 - s[:, 1:]) / 2).astype(int); en = np.einsum("ri,ij,rj->r", xs, Q, xs) + offset
    b = int(np.argmin(en))
    return {"x": xs[b], "energy": float(en[b]), "all_x": xs, "all_energy": en, "time_s": time.perf_counter() - t0}


# ---------------------------------------------------------------- extreme-value estimation of the optimum
def evt_estimate(values: np.ndarray) -> dict:
    """Independent restarts' best values (to be MINIMISED). Dannenbring (1977) point estimate of the global minimum
    from the three smallest order statistics, Golden & Alt (1979) Weibull-based interval, and the empirical hit rate
    of the sample minimum -> samples needed to see it again with 99 % probability."""
    v = np.sort(np.asarray(values, float)); m = len(v)
    v1, v2, vm = v[0], v[1], v[-1]
    denom = v1 + vm - 2 * v2
    dannenbring = float((v1 * vm - v2 ** 2) / denom) if abs(denom) > 1e-12 else float(v1)
    # Golden-Alt: fit a 3-parameter Weibull to the sample by MLE with location bounded above by v1
    from scipy.stats import weibull_min
    try:
        c, loc, scale = weibull_min.fit(v, floc=None) if len(set(v)) > 2 else (1.0, v1, 1.0)
        loc = min(loc, v1)
    except Exception:
        c, loc, scale = 1.0, v1, 1.0
    p_hit = float(np.mean(np.abs(v - v1) < 1e-9))
    n99 = float(np.log(0.01) / np.log(1 - p_hit)) if 0 < p_hit < 1 else (1.0 if p_hit >= 1 else float("inf"))
    return {"m": m, "sample_min": float(v1), "dannenbring": min(dannenbring, float(v1)), "weibull_loc": float(loc), "weibull_shape": float(c),
            "p_hit_sample_min": p_hit, "samples_for_99pct": n99}
