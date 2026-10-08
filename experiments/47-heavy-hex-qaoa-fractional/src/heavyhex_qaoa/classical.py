"""Classical referees and baselines for H(z) = Σ_(ij)∈E J_ij z_i z_j, z ∈ {±1}^n (bit b = 0 ↔ z = +1).

* `ground_ilp`: exact ground state by the standard MaxCut-type ILP (x_i ∈ {0,1}, y_ij = x_i XOR x_j, z_i z_j = 1 − 2 y_ij;
  y ≤ x_i + x_j, y ≤ 2 − x_i − x_j for J > 0 and y ≥ |x_i − x_j| for J < 0), solved by scipy.optimize.milp (HiGHS).
* `ground_bruteforce`: exact enumeration (vectorised, n ≤ 24).
* `simulated_annealing`: Metropolis SA, all reads in parallel, checkerboard updates (heavy-hex is bipartite).
* `local_search`: steepest descent with 1-flip and adjacent 2-flip moves from given starts (a non-adjacent 2-flip is two
  1-flips, so these two move sets reach the 2-flip local optimum).
* `energies(bits)`: vectorised energies of qubit-ordered bit arrays; `counts_to_arrays` for count dictionaries.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def energies(bits: np.ndarray, edges, J) -> np.ndarray:
    """bits: (m, n) uint8 array (bit 1 ↔ z = −1). Returns H per row."""
    bits = np.asarray(bits)
    e = np.asarray(edges)
    z = 1 - 2 * bits.astype(np.int8)
    return (z[:, e[:, 0]] * z[:, e[:, 1]]) @ np.asarray(J, float)


def counts_to_arrays(counts: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = list(counts)
    bits = np.frombuffer("".join(keys).encode(), dtype=np.uint8).reshape(len(keys), -1) - 48
    return bits.astype(np.uint8), np.array([counts[k] for k in keys], dtype=np.int64)


def ground_bruteforce(n: int, edges, J) -> dict:
    if n > 24:
        raise ValueError("brute force limited to n <= 24")
    t0 = time.perf_counter()
    J = np.asarray(J, float)
    x = np.arange(2 ** (n - 1), dtype=np.int64)          # fix bit 0 = 0 (global Z2 symmetry)
    E = np.zeros(len(x))
    for (a, b), j in zip(edges, J):
        za = 1 - 2 * ((x >> (n - 1 - a)) & 1) if a > 0 else 1
        zb = 1 - 2 * ((x >> (n - 1 - b)) & 1) if b > 0 else 1
        E += j * za * zb
    # x here indexes bits 1..n-1 in positions n-1-q (bit 0 never set since x < 2^(n-1))
    emin = float(E.min())
    deg = int(np.sum(np.isclose(E, emin, atol=1e-9))) * 2
    i = int(np.argmin(E))
    bits = np.array([(i >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.uint8)
    return {"energy": emin, "bits": bits, "degeneracy": deg, "time_s": time.perf_counter() - t0, "method": "bruteforce"}


def ground_ilp(n: int, edges, J, time_limit: float = 600.0) -> dict:
    t0 = time.perf_counter()
    J = np.asarray(J, float)
    m = len(edges)
    nv = n + m
    c = np.zeros(nv)
    c[n:] = -2 * J                                         # H = Σ J − 2 Σ J y  → minimise −2 Σ J y
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for k, ((a, b), j) in enumerate(zip(edges, J)):
        y = n + k
        if j > 0:     # y ≤ x_a + x_b ; y ≤ 2 − x_a − x_b
            rows += [r, r, r]; cols += [y, a, b]; vals += [1, -1, -1]; lo.append(-np.inf); hi.append(0); r += 1
            rows += [r, r, r]; cols += [y, a, b]; vals += [1, 1, 1]; lo.append(-np.inf); hi.append(2); r += 1
        elif j < 0:   # y ≥ x_a − x_b ; y ≥ x_b − x_a
            rows += [r, r, r]; cols += [y, a, b]; vals += [1, -1, 1]; lo.append(0); hi.append(np.inf); r += 1
            rows += [r, r, r]; cols += [y, a, b]; vals += [1, 1, -1]; lo.append(0); hi.append(np.inf); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    lb = np.zeros(nv)
    ub = np.ones(nv)
    ub[0] = 0                                              # x_0 = 0 (Z2 symmetry)
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv), bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "disp": False})
    dt = time.perf_counter() - t0
    if res.x is None:
        return {"energy": None, "status": res.status, "message": res.message, "time_s": dt, "method": "milp-highs"}
    bits = np.round(res.x[:n]).astype(np.uint8)
    e = float(energies(bits[None, :], edges, J)[0])
    return {"energy": e, "bits": bits, "status": int(res.status), "optimal": res.status == 0,
            "mip_gap": getattr(res, "mip_gap", None), "time_s": dt, "method": "milp-highs",
            "n_vars": nv, "n_constraints": r}


def _sparse_J(n, edges, J):
    e = np.asarray(edges)
    Jv = np.asarray(J, float)
    M = coo_matrix((np.concatenate([Jv, Jv]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                   shape=(n, n)).tocsr()
    return M


def two_colouring(n, edges) -> np.ndarray:
    col = -np.ones(n, int)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    for s in range(n):
        if col[s] >= 0:
            continue
        col[s] = 0
        st = [s]
        while st:
            v = st.pop()
            for w in adj[v]:
                if col[w] < 0:
                    col[w] = 1 - col[v]
                    st.append(w)
                elif col[w] == col[v]:
                    raise ValueError("graph is not bipartite")
    return col


def simulated_annealing(n, edges, J, reads: int, sweeps: int, T0: float = 3.0, T1: float = 0.05, seed: int = 0) -> dict:
    """Metropolis SA, `reads` independent chains in parallel, geometric temperature schedule, checkerboard sweeps.
    Budget = reads × sweeps × n single-spin proposals."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    M = _sparse_J(n, edges, J)
    col = two_colouring(n, edges)
    parts = [np.where(col == c)[0] for c in (0, 1)]
    z = rng.choice([-1.0, 1.0], size=(reads, n))
    Ts = T0 * (T1 / T0) ** (np.arange(sweeps) / max(1, sweeps - 1))
    for T in Ts:
        for idx in parts:
            h = (M @ z.T).T[:, idx]                     # local fields on this sublattice
            dE = -2 * z[:, idx] * h                     # ΔE of flipping each spin of the sublattice
            acc = (dE <= 0) | (rng.random(dE.shape) < np.exp(-np.clip(dE, 0, None) / T))
            z[:, idx] = np.where(acc, -z[:, idx], z[:, idx])
    bits = ((1 - z) / 2).astype(np.uint8)
    E = energies(bits, edges, J)
    return {"energies": E, "best": float(E.min()), "bits_best": bits[int(np.argmin(E))], "time_s": time.perf_counter() - t0,
            "reads": reads, "sweeps": sweeps, "proposals": reads * sweeps * n}


def local_search(bits0: np.ndarray, edges, J, max_rounds: int = 10_000) -> dict:
    """Steepest descent from every row of bits0: best improving 1-flip, else best improving adjacent 2-flip."""
    t0 = time.perf_counter()
    bits0 = np.asarray(bits0, dtype=np.uint8)
    m, n = bits0.shape
    e = np.asarray(edges)
    Jv = np.asarray(J, float)
    M = _sparse_J(n, edges, J)
    z = 1.0 - 2.0 * bits0
    active = np.ones(m, bool)
    rounds = 0
    moves = 0
    while active.any() and rounds < max_rounds:
        rounds += 1
        za = z[active]
        h = (M @ za.T).T
        d1 = -2 * za * h                                 # ΔE of flipping each spin
        i1 = np.argmin(d1, axis=1)
        b1 = d1[np.arange(len(za)), i1]
        # adjacent 2-flips: ΔE = d_a + d_b + 4 J_ab z_a z_b (the shared edge is unchanged)
        d2 = d1[:, e[:, 0]] + d1[:, e[:, 1]] + 4 * Jv * za[:, e[:, 0]] * za[:, e[:, 1]]
        i2 = np.argmin(d2, axis=1)
        b2 = d2[np.arange(len(za)), i2]
        rows = np.where(active)[0]
        use1 = b1 < -1e-12
        use2 = (~use1) & (b2 < -1e-12)
        z[rows[use1], i1[use1]] *= -1
        r2 = rows[use2]
        z[r2, e[i2[use2], 0]] *= -1
        z[r2, e[i2[use2], 1]] *= -1
        moves += int(use1.sum() + use2.sum())
        active[rows[~(use1 | use2)]] = False
    bits = ((1 - z) / 2).astype(np.uint8)
    E = energies(bits, edges, J)
    return {"energies": E, "best": float(E.min()), "bits_best": bits[int(np.argmin(E))], "rounds": rounds, "moves": moves,
            "time_s": time.perf_counter() - t0}


def uniform_bits(n: int, shots: int, seed) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, size=(shots, n), dtype=np.uint8)


# ----------------------------------------------------------------------------- statistics
def wilson(k: int, m: int, z: float = 1.96) -> tuple[float, float]:
    if m == 0:
        return (0.0, 1.0)
    p = k / m
    d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d
    h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sample_stats(E: np.ndarray, w: np.ndarray | None, e_ground: float, tol: float = 1e-6) -> dict:
    """Mean ± SE, best, P(ground) with Wilson 95 % CI of a weighted sample of energies."""
    E = np.asarray(E, float)
    w = np.ones(len(E), np.int64) if w is None else np.asarray(w, np.int64)
    m = int(w.sum())
    mean = float(np.dot(w, E) / m)
    var = float(np.dot(w, (E - mean) ** 2) / max(1, m - 1))
    k = int(w[E <= e_ground + tol].sum())
    lo, hi = wilson(k, m)
    return {"shots": m, "mean": mean, "se": math.sqrt(var / m), "best": float(E.min()), "ratio_mean": mean / e_ground,
            "ratio_best": float(E.min()) / e_ground, "p_ground": k / m, "p_ground_ci95": [lo, hi], "n_ground_hits": k}
