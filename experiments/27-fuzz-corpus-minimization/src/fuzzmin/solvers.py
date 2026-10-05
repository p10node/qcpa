"""Corpus minimisers: afl-cmin's algorithm, Chvátal greedy, exact ILP (HiGHS), enumeration of all optimal
corpora, simulated bifurcation (Goto et al. 2019/2021, with local fields via an ancilla spin) and SA on a QUBO,
coverage repair, and diversity measures of a corpus."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, vstack
from .instance import Instance


def afl_cmin(inst: Instance) -> tuple[np.ndarray, dict]:
    """afl-cmin (AFL 2.x / AFL++ afl-cmin.bash): for every tuple the smallest input exercising it is its
    'best' file; tuples are then walked rarest-first and a tuple that is not yet covered by the selected set
    adds its best file. Unweighted objective is implicit (it only uses size to pick the representative)."""
    t0 = time.perf_counter()
    A, w = inst.A, inst.w
    x = np.zeros(inst.N, bool)
    if inst.E == 0:
        return x, {"time_s": time.perf_counter() - t0}
    order_seeds = np.lexsort((np.arange(inst.N), w))          # smallest first, index tie-break
    best = np.empty(inst.E, int)
    for e in range(inst.E):
        cov = order_seeds[A[e, order_seeds]]
        best[e] = cov[0]
    covered = np.zeros(inst.E, bool)
    for e in np.lexsort((np.arange(inst.E), A.sum(axis=1))):  # rarest tuples first
        if not covered[e]:
            x[best[e]] = True
            covered |= A[:, best[e]]
    return x, {"time_s": time.perf_counter() - t0}


def greedy(inst: Instance, weighted: bool = False) -> tuple[np.ndarray, dict]:
    """Chvátal (1979): repeatedly add the seed with the best (new edges / weight) ratio; ln(E)-approximation."""
    t0 = time.perf_counter()
    A = inst.A.astype(np.int32); w = inst.w if weighted else np.ones(inst.N)
    x = np.zeros(inst.N, bool); uncovered = np.ones(inst.E, bool)
    while uncovered.any():
        gain = uncovered.astype(np.int32) @ A
        gain = gain / w
        gain[x] = -1
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        x[i] = True; uncovered &= ~inst.A[:, i]
    return x, {"time_s": time.perf_counter() - t0}


def exact_ilp(inst: Instance, weighted: bool = False, time_limit: float = 60.0, exclude: list[np.ndarray] | None = None) -> tuple[np.ndarray | None, dict]:
    """min c^T x s.t. A x >= 1, x binary (+ optional no-good cuts sum_{i in S} x_i <= |S| - 1)."""
    t0 = time.perf_counter()
    if inst.N == 0 or inst.E == 0:
        x = np.zeros(inst.N, bool)
        if exclude and any(np.array_equal(x, np.asarray(S, bool)) for S in exclude):
            return None, {"time_s": time.perf_counter() - t0, "optimal": False, "status": 2}
        return x, {"time_s": time.perf_counter() - t0, "optimal": True, "status": 0}
    c = inst.w if weighted else np.ones(inst.N)
    rows = [csr_matrix(inst.A.astype(float))]; lo = [np.ones(inst.E)]; hi = [np.full(inst.E, np.inf)]
    for S in (exclude or []):
        r = np.zeros(inst.N); r[np.asarray(S, bool)] = 1.0
        rows.append(csr_matrix(r)); lo.append(np.array([-np.inf])); hi.append(np.array([float(r.sum() - 1)]))
    M = vstack(rows) if len(rows) > 1 else rows[0]
    res = milp(c, constraints=LinearConstraint(M, np.concatenate(lo), np.concatenate(hi)), integrality=np.ones(inst.N),
               bounds=Bounds(np.zeros(inst.N), np.ones(inst.N)), options={"time_limit": time_limit, "disp": False})
    info = {"time_s": time.perf_counter() - t0, "optimal": res.status == 0, "status": int(res.status)}
    if res.x is None:
        return None, info
    return res.x > 0.5, info


def enumerate_optima(inst: Instance, weighted: bool = False, max_k: int = 200, time_limit: float = 30.0) -> tuple[list[np.ndarray], dict]:
    """All optimal covers via repeated ILP with no-good cuts (stops at max_k or when the objective worsens)."""
    t0 = time.perf_counter()
    optima = []; opt_val = None; complete = True
    while len(optima) < max_k:
        x, info = exact_ilp(inst, weighted, time_limit, exclude=optima)
        if x is None or not info["optimal"]:
            complete = x is None and info["status"] == 2      # infeasible = enumeration exhausted
            break
        val = inst.size(x) if weighted else inst.count(x)
        if opt_val is None:
            opt_val = val
        elif val > opt_val + 1e-9:
            break
        optima.append(x)
    else:
        complete = False
    return optima, {"n": len(optima), "complete": complete, "opt": opt_val, "time_s": time.perf_counter() - t0}


def repair(inst: Instance, x, weighted: bool = False) -> tuple[np.ndarray, int]:
    """Make x a cover (greedy on uncovered edges) then drop redundant seeds (largest first)."""
    x = np.asarray(x, bool).copy(); changes = 0
    A = inst.A.astype(np.int32)
    uncovered = ~inst.A[:, x].any(axis=1) if x.any() else np.ones(inst.E, bool)
    w = inst.w if weighted else np.ones(inst.N)
    while uncovered.any():
        gain = (uncovered.astype(np.int32) @ A) / w; gain[x] = -1
        i = int(np.argmax(gain)); x[i] = True; changes += 1; uncovered &= ~inst.A[:, i]
    cnt = A[:, x].sum(axis=1)                                  # coverage multiplicity
    for i in sorted(np.flatnonzero(x), key=lambda i: -w[i]):
        if np.all(cnt[inst.A[:, i]] >= 2):
            x[i] = False; cnt -= A[:, i]; changes += 1
    return x, changes


# ---------------------------------------------------------------- simulated bifurcation with local fields
def qubo_to_ising(Q: np.ndarray, offset: float = 0.0):
    """x = (1 - s)/2, s in {+1, -1}.  x^T Q x + offset = sum_{i<j} J_ij s_i s_j + sum_i h_i s_i + c,
    with J symmetric, zero diagonal (the pair sum runs over i < j)."""
    Qs = (Q + Q.T) / 2.0
    d = np.diag(Qs).copy()
    off = Qs.copy(); np.fill_diagonal(off, 0.0)
    J = off / 2.0
    h = -d / 2.0 - off.sum(axis=1) / 2.0
    c = offset + d.sum() / 2.0 + np.triu(off, 1).sum() / 2.0
    return h, J, c


def ising_energy(h, J, c, s) -> float:
    s = np.asarray(s, float)
    return float(s @ np.triu(J, 1) @ s + h @ s + c)


def sb_minimize(Q: np.ndarray, offset: float = 0.0, variant: str = "dSB", R: int = 64, n_steps: int = 1000, dt: float = 0.25,
                seed: int = 0, a0: float = 1.0) -> dict:
    """Ballistic/discrete SB (Goto et al., Sci. Adv. 2021) minimising the QUBO via its Ising form. Local fields
    are absorbed by an ancilla spin s_0 = +1 coupled by J_{0i} = h_i / 1 (Goto 2019 §Methods); the sampled
    configuration is flipped if the ancilla comes out −1. Returns best x and all R decoded samples."""
    variant = variant.upper()
    h, J, c = qubo_to_ising(Q, offset)
    n = Q.shape[0]
    Jf = np.zeros((n + 1, n + 1)); Jf[1:, 1:] = J; Jf[0, 1:] = h; Jf[1:, 0] = h     # E = sum_{i<j} Jf_ij s_i s_j + c with s_0 = +1
    Jc = -Jf                                                                        # SB maximises sum_{i<j} Jc_ij s_i s_j
    rng = np.random.default_rng(seed)
    N = n + 1
    c0 = 0.5 / (np.sqrt(N) * np.sqrt(np.mean(Jc ** 2))) if np.any(Jc) else 0.5 / np.sqrt(N)
    x = rng.uniform(-0.1, 0.1, size=(R, N)); y = rng.uniform(-0.1, 0.1, size=(R, N))
    t0 = time.perf_counter()
    for step in range(n_steps):
        at = a0 * step / n_steps
        coupling = (np.sign(x) if variant == "DSB" else x) @ Jc
        y = y + dt * ((at - a0) * x + c0 * coupling)
        x = x + dt * a0 * y
        mask = np.abs(x) > 1.0
        x = np.clip(x, -1.0, 1.0); y = np.where(mask, 0.0, y)
    s = np.sign(x); s[s == 0] = 1.0
    s = s * s[:, :1]                                              # gauge: ancilla = +1
    xs = ((1 - s[:, 1:]) / 2).astype(int)
    energies = np.einsum("ri,ij,rj->r", xs, Q, xs) + offset
    b = int(np.argmin(energies))
    return {"x": xs[b], "energy": float(energies[b]), "all_x": xs, "all_energy": energies, "time_s": time.perf_counter() - t0, "R": R}


# ---------------------------------------------------------------- diversity of a corpus
def diversity(inst: Instance, x) -> dict:
    """Mean pairwise Jaccard distance of the selected seeds' edge sets, mean coverage multiplicity, total bytes."""
    idx = np.flatnonzero(np.asarray(x, bool))
    if len(idx) < 2:
        return {"jaccard": 0.0, "multiplicity": float(inst.A[:, idx].sum(axis=1).mean()) if len(idx) else 0.0, "bytes": inst.size(x)}
    S = inst.A[:, idx].astype(np.int32)
    inter = S.T @ S; sz = np.diag(inter)
    union = sz[:, None] + sz[None, :] - inter
    iu = np.triu_indices(len(idx), 1)
    jac = 1 - inter[iu] / np.maximum(union[iu], 1)
    return {"jaccard": float(jac.mean()), "multiplicity": float(inst.A[:, idx].sum(axis=1).mean()), "bytes": inst.size(x)}
