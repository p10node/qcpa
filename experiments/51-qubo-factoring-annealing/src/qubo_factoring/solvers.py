"""Samplers on the factoring QUBO. Each returns samples plus its cost in elementary evaluations:
single-variable Metropolis proposals (SA, SQA), local-field evaluations (dSB), single-flip energy differences (local
search) or full guesses (uniform control).

* SA: dwave-neal on exactly the BQM that qcore's QUBO.solve_sa builds (solve_sa returns only the best read; a test
  checks agreement).
* dSB and PIMC-SQA: copied from experiment 35 (src/sqa_qubo/solvers.py, sqa.py), which copied dSB from 14/27.
* RR-LS: random-restart steepest-descent 1-flip local search on the QUBO (ties -> lowest index, the rule the exhaustive
  basin audit uses, so its success rate per restart is the exact basin fraction in expectation).
* uniform: uniform random bitstrings (seeded per instance) through the same decoder.
"""
from __future__ import annotations
import time
import numpy as np


def qubo_energies(Q: np.ndarray, offset: float, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return np.einsum("...i,ij,...j->...", X, Q, X) + offset


def _bqm(qubo):
    """Exactly the BQM that qcore.qubo.QUBO.solve_sa builds."""
    import dimod
    Q = qubo.Q
    return dimod.BinaryQuadraticModel.from_qubo({(i, j): Q[i, j] + (Q[j, i] if i != j else 0)
                                                 for i in range(qubo.n) for j in range(i, qubo.n)
                                                 if Q[i, j] or Q[j, i]}, offset=qubo.offset)


def sa_neal(qubo, reads: int, sweeps: int, seed: int) -> dict:
    import warnings
    import neal
    warnings.filterwarnings("ignore", message="All bqm biases are zero")
    t0 = time.perf_counter()
    bqm = _bqm(qubo)
    t1 = time.perf_counter()
    ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    t2 = time.perf_counter()
    order = list(ss.variables)
    arr = ss.record.sample
    X = np.zeros((len(arr), qubo.n), dtype=np.int8)
    for c, v in enumerate(order):
        X[:, v] = arr[:, c]
    return {"samples": X, "time_s": t2 - t1, "build_s": t1 - t0, "evals_per_sample": sweeps * qubo.n,
            "reads": reads}


# ----------------------------------------------------------------------------- dSB (copied from experiment 35)
def qubo_to_ising(Q: np.ndarray, offset: float = 0.0):
    """x = (1 - s)/2. x^T Q x + offset = sum_{i<j} J_ij s_i s_j + sum_i h_i s_i + c (J symmetric, zero diagonal)."""
    Qs = (Q + Q.T) / 2.0
    d = np.diag(Qs).copy()
    off = Qs.copy(); np.fill_diagonal(off, 0.0)
    J = off / 2.0
    h = -d / 2.0 - off.sum(axis=1) / 2.0
    c = offset + d.sum() / 2.0 + np.triu(off, 1).sum() / 2.0
    return h, J, c


def dsb(qubo, trajectories: int, steps: int, seed: int, dt: float = 0.25, a0: float = 1.0) -> dict:
    """Discrete simulated bifurcation (Goto et al., Sci. Adv. 7, eabe7953 (2021)); local fields carried by an ancilla
    spin; c0 scaled by rms(J) (the experiment-14 lesson). Budget: steps * (N + 1) field evaluations per trajectory."""
    t0 = time.perf_counter()
    h, J, c = qubo_to_ising(np.asarray(qubo.Q, float), float(qubo.offset))
    n = qubo.n
    Jf = np.zeros((n + 1, n + 1)); Jf[1:, 1:] = J; Jf[0, 1:] = h; Jf[1:, 0] = h
    Jc = -Jf
    rng = np.random.default_rng(seed)
    N = n + 1
    c0 = 0.5 / (np.sqrt(N) * np.sqrt(np.mean(Jc ** 2))) if np.any(Jc) else 0.5 / np.sqrt(N)
    x = rng.uniform(-0.1, 0.1, size=(trajectories, N)); y = rng.uniform(-0.1, 0.1, size=(trajectories, N))
    for step in range(steps):
        at = a0 * step / steps
        y = y + dt * ((at - a0) * x + c0 * (np.sign(x) @ Jc))
        x = x + dt * a0 * y
        mask = np.abs(x) > 1.0
        x = np.clip(x, -1.0, 1.0); y = np.where(mask, 0.0, y)
    s = np.sign(x); s[s == 0] = 1.0
    s = s * s[:, :1]
    X = ((1 - s[:, 1:]) / 2).astype(np.int8)
    return {"samples": X, "time_s": time.perf_counter() - t0, "evals_per_sample": steps * N, "c0": float(c0)}


# ----------------------------------------------------------------------------- PIMC-SQA (copied from experiment 35)
def _colour_classes(J: np.ndarray, min_classes: int = 3):
    N = J.shape[0]
    colour = -np.ones(N, int)
    for i in np.argsort(-(J != 0).sum(axis=1), kind="stable"):
        used = set(colour[np.flatnonzero(J[i])].tolist()); c = 0
        while c in used:
            c += 1
        colour[i] = c
    classes = [list(np.flatnonzero(colour == c)) for c in range(colour.max() + 1)]
    while len(classes) < min(min_classes, N):
        classes.sort(key=len); big = classes.pop()
        classes += [big[: len(big) // 2], big[len(big) // 2:]]
    cmax = max(len(c) for c in classes)
    members = np.full((len(classes), cmax), N, dtype=np.intp); valid = np.zeros((len(classes), cmax), bool)
    for k, c in enumerate(classes):
        members[k, :len(c)] = c; valid[k, :len(c)] = True
    return members, valid


def _slice_offsets(P: int) -> np.ndarray:
    if P == 1:
        return np.zeros(1, np.intp)
    off = (np.arange(P) % 2).astype(np.intp)
    if P % 2 == 1:
        off[-1] = 2
    return off


def jperp(gamma, P: int, T: float):
    x = np.asarray(gamma, float) / (P * T)
    with np.errstate(divide="ignore"):
        return -0.5 * P * T * np.log(np.tanh(x))


def qubo_scale(Q: np.ndarray) -> float:
    Q = np.asarray(Q, float)
    pair = np.triu(Q + Q.T, 1)
    return float(max(np.abs(np.diag(Q)).max(initial=0.0), np.abs(pair).max(initial=0.0))) or 1.0


def sqa(qubo, reads: int, P: int, T: float, steps: int, seed: int, gamma0: float = 3.0, gamma1: float = 1e-3) -> dict:
    """Path-integral SQA, P Trotter slices at fixed T, Gamma linear gamma0 -> gamma1 (units of the largest QUBO
    coefficient); dense local-field updates; each read returns its lowest-energy slice. Budget: steps * P * N."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    h, J, c = qubo_to_ising(np.asarray(qubo.Q, float), float(qubo.offset))
    scale = qubo_scale(qubo.Q); h = h / scale; J = J / scale
    N = h.shape[0]; R = reads
    members, valid = _colour_classes(J)
    C = members.shape[0]
    Jpad = np.zeros((N + 1, N + 1)); Jpad[:N, :N] = J
    S = np.ones((P, R, N + 1)); S[:, :, :N] = rng.choice(np.array([-1.0, 1.0]), size=(P, R, N))
    F = S @ Jpad; F[:, :, :N] += h
    kk = np.arange(P); K3 = kk[:, None, None]; Km3 = ((kk - 1) % P)[:, None, None]; Kp3 = ((kk + 1) % P)[:, None, None]
    R3 = np.arange(R)[None, :, None]
    off = _slice_offsets(P)
    gammas = np.linspace(gamma0, gamma1, steps)
    jps = jperp(gammas, P, T) if P > 1 else np.zeros(steps)
    temp = P * T
    for jp in jps:
        order = rng.permutation(C)
        thr = -temp * np.log1p(-rng.random((C, P, R, members.shape[1])))
        for t in range(C):
            cls = order[(t + off) % C] if P > 1 else np.full(P, order[t])
            M = members[cls]; M3 = M[:, None, :]
            s = S[K3, R3, M3]; f = F[K3, R3, M3]
            dH = 2.0 * s * (jp * (S[Km3, R3, M3] + S[Kp3, R3, M3]) - f) if P > 1 else -2.0 * s * f
            acc = (dH <= thr[t]) & valid[cls][:, None, :]
            ds = np.where(acc, -2.0 * s, 0.0)
            S[K3, R3, M3] += ds
            F += np.matmul(ds, Jpad[M])
    Sx = np.transpose(S[:, :, :N], (1, 0, 2))
    X = ((1 - Sx) / 2).astype(np.int8)                                    # (R, P, N)
    E = qubo_energies(np.asarray(qubo.Q, float), float(qubo.offset), X)
    b = np.argmin(E, axis=1)
    Xb = X[np.arange(R), b]
    return {"samples": Xb, "all_slices": X, "time_s": time.perf_counter() - t0, "evals_per_sample": steps * P * N}


# ----------------------------------------------------------------------------- local search and uniform control
def steepest_descent(qubo, X0: np.ndarray, max_steps: int = 100_000) -> dict:
    """Batched steepest-descent 1-flip local search from the rows of X0 until no single flip lowers the energy.
    Cost: N energy differences per step (+ N for the final check), counted per restart."""
    Q = np.asarray(qubo.Q, float)
    d = np.diag(Q).copy()
    U = np.triu(Q + Q.T, 1); Soff = U + U.T
    X = np.asarray(X0, dtype=np.int8).copy()
    B, n = X.shape
    G = X.astype(float) @ Soff
    steps = np.zeros(B, dtype=np.int64)
    active = np.ones(B, bool)
    rows = np.arange(B)
    for _ in range(max_steps):
        if not active.any():
            break
        r = rows[active]
        dE = (1 - 2 * X[r]).astype(float) * (d + G[r])
        i = np.argmin(dE, axis=1)
        imp = dE[np.arange(len(r)), i] < -1e-9
        r_imp, i_imp = r[imp], i[imp]
        sgn = 1 - 2 * X[r_imp, i_imp].astype(float)
        X[r_imp, i_imp] ^= 1
        G[r_imp] += sgn[:, None] * Soff[i_imp]
        steps[r_imp] += 1
        active[r[~imp]] = False
    return {"samples": X, "steps": steps, "evals": n * (steps + 1)}


def rr_local_search(qubo, restarts: int, seed: int) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X0 = rng.integers(0, 2, size=(restarts, qubo.n), dtype=np.int8)
    out = steepest_descent(qubo, X0)
    out["time_s"] = time.perf_counter() - t0
    out["evals_per_sample"] = float(out["evals"].mean())
    return out


def uniform(n_vars: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, size=(draws, n_vars), dtype=np.int8)
