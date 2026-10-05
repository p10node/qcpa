"""Classical baselines on the REAL objective in the feasible space (every move preserves feasibility), random-restart
local search at a given wall-clock, and exact solvers (Hungarian / brute force / HiGHS MILP with a time limit)."""
from __future__ import annotations
import itertools, math, time
import numpy as np
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from .data import Assignment, SetCover, LinearOrdering, MaxCut


# ============================================================================== assignment (permutations, 2-swap)
def _assign_greedy(inst: Assignment):
    order = np.argsort(inst.C, axis=None, kind="stable")
    pi = -np.ones(inst.n, int); used = np.zeros(inst.n, bool)
    for k in order:
        i, a = divmod(int(k), inst.n)
        if pi[i] < 0 and not used[a]:
            pi[i] = a; used[a] = True
    return pi


def _assign_ls(inst: Assignment, pi):
    """Steepest 2-swap descent: swap the columns of rows i and j."""
    pi = np.array(pi); C = inst.C; r = np.arange(inst.n)
    while True:
        cur = C[r, pi]
        D = C[r[:, None], pi[None, :]] + C[r[None, :], pi[:, None]] - cur[:, None] - cur[None, :]
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if D[i, j] >= -1e-12:
            return pi
        pi[i], pi[j] = pi[j], pi[i]


# ============================================================================== set cover (covers, drop / 2-for-1)
def _drop_redundant(inst: SetCover, xs, order=None):
    xs = xs.copy(); A = inst.Acov.astype(np.int32); cnt = A[:, xs].sum(axis=1)
    for i in (np.flatnonzero(xs)[::-1] if order is None else [k for k in order if xs[k]]):
        if np.all(cnt[inst.Acov[:, i]] >= 2):
            xs[i] = False; cnt -= A[:, i]
    return xs


def _cover_greedy(inst: SetCover):
    """Chvatal greedy (most new elements per set) + redundant-set removal."""
    return inst.repair(np.zeros(inst.N, int))


def _cover_ls(inst: SetCover, xs):
    """Feasibility-preserving descent: drop redundant sets; replace two chosen sets by one unchosen set that covers
    every element only they covered (a 2-for-1 swap); repeat until no move improves."""
    xs = _drop_redundant(inst, np.asarray(xs, bool))
    Ab = inst.Acov; A = Ab.astype(np.int32)
    improved = True
    while improved:
        improved = False
        cnt = A[:, xs].sum(axis=1)
        chosen = np.flatnonzero(xs); free = np.flatnonzero(~xs)
        for a, b in itertools.combinations(chosen, 2):
            need = (cnt - A[:, a] - A[:, b]) == 0                    # elements that lose all coverage
            ok = np.all(Ab[need][:, free], axis=0) if need.any() else np.ones(len(free), bool)
            if ok.any():
                k = free[int(np.argmax(ok))]
                xs[a] = False; xs[b] = False; xs[k] = True
                xs = _drop_redundant(inst, xs)
                improved = True
                break
    return xs


def _cover_random(inst: SetCover, rng):
    """Random cover: add sets in random order until covered, then drop redundant sets in random order."""
    xs = np.zeros(inst.N, bool); covered = np.zeros(inst.E, bool)
    for i in rng.permutation(inst.N):
        if not covered.all():
            if (inst.Acov[:, i] & ~covered).any():
                xs[i] = True; covered |= inst.Acov[:, i]
    return _drop_redundant(inst, xs, order=list(rng.permutation(inst.N)))


# ============================================================================== linear ordering (insertion moves)
def _order_greedy(inst: LinearOrdering):
    """Sort by out-degree minus in-degree (Eades-Lin-Smyth flavour): sources first."""
    score = inst.W.sum(1) - inst.W.sum(0)
    order = np.argsort(-score, kind="stable")
    pos = np.empty(inst.n, int); pos[order] = np.arange(inst.n)
    return pos


def _order_ls(inst: LinearOrdering, pos):
    """Steepest descent over insertion moves (remove a node from the order and reinsert it at another position)."""
    n = inst.n; W = inst.W
    order = list(np.argsort(pos))
    cur = inst.backward(W, pos)
    while True:
        best = (cur, None)
        for a in range(n):
            v = order[a]; rest = order[:a] + order[a + 1:]
            for b in range(n):
                if b == a:
                    continue
                cand = rest[:b] + [v] + rest[b:]
                p = np.empty(n, int); p[cand] = np.arange(n)
                val = inst.backward(W, p)
                if val < best[0]:
                    best = (val, cand)
        if best[1] is None:
            p = np.empty(n, int); p[order] = np.arange(n)
            return p
        cur, order = best[0], best[1]


def _order_random(inst: LinearOrdering, rng):
    return rng.permutation(inst.n)


# ============================================================================== MaxCut (1-flip)
def _cut_greedy(inst: MaxCut):
    x = -np.ones(inst.n, int)
    for v in range(inst.n):
        nb = [u for u in inst.graph.neighbors(v) if x[u] >= 0]
        ones = sum(x[u] for u in nb)
        x[v] = 0 if ones >= len(nb) - ones else 1          # join the side opposite the majority of placed neighbours
    return x


def _cut_ls(inst: MaxCut, x):
    x = np.array(x, int); nbrs = [list(inst.graph.neighbors(v)) for v in range(inst.n)]
    while True:
        gain = np.array([sum(1 if x[u] == x[v] else -1 for u in nbrs[v]) for v in range(inst.n)])
        v = int(np.argmax(gain))
        if gain[v] <= 0:
            return x
        x[v] ^= 1


def _cut_random(inst: MaxCut, rng):
    return rng.integers(0, 2, inst.n)


# ============================================================================== dispatch
_TABLE = {
    Assignment: (_assign_greedy, _assign_ls, lambda inst, rng: rng.permutation(inst.n)),
    SetCover: (_cover_greedy, _cover_ls, _cover_random),
    LinearOrdering: (_order_greedy, _order_ls, _order_random),
    MaxCut: (_cut_greedy, _cut_ls, _cut_random),
}


def greedy(inst):
    t0 = time.perf_counter(); sol = _TABLE[type(inst)][0](inst)
    return sol, time.perf_counter() - t0


def local_search(inst, sol):
    t0 = time.perf_counter(); sol = _TABLE[type(inst)][1](inst, sol)
    return sol, time.perf_counter() - t0


def random_solution(inst, rng):
    return _TABLE[type(inst)][2](inst, rng)


def random_restart_ls(inst, time_budget_s: float, rng, min_restarts: int = 1):
    """Random feasible start -> local search on the real objective, repeated until the wall-clock budget is spent."""
    t0 = time.perf_counter(); best, best_val, k = None, None, 0
    better = (lambda a, b: a < b) if inst.sense == "min" else (lambda a, b: a > b)
    while k < min_restarts or time.perf_counter() - t0 < time_budget_s:
        sol = _TABLE[type(inst)][1](inst, random_solution(inst, rng))
        val = inst.objective(sol); k += 1
        if best is None or better(val, best_val):
            best, best_val = sol, val
    return best, {"restarts": k, "time_s": time.perf_counter() - t0}


# ============================================================================== exact
def exact(inst, time_limit: float = 30.0, force_milp: bool = False) -> dict:
    """assignment: Hungarian (polynomial, exact); ordering: brute force over n! orders (n <= 7);
    set cover: HiGHS MILP; MaxCut: brute force (n <= 22) else HiGHS MILP (y_e <= x_u + x_v, y_e <= 2 - x_u - x_v)."""
    t0 = time.perf_counter()
    if isinstance(inst, Assignment):
        r, c = linear_sum_assignment(inst.C)
        return {"opt": float(inst.C[r, c].sum()), "optimal": True, "method": "hungarian", "time_s": time.perf_counter() - t0}
    if isinstance(inst, LinearOrdering):
        opt, _, n_opt = inst.brute_force(inst.W)
        return {"opt": float(opt), "optimal": True, "method": "brute-force n!", "time_s": time.perf_counter() - t0,
                "n_optimal_orders": n_opt, "n_orders": math.factorial(inst.n)}
    if isinstance(inst, SetCover):
        res = milp(np.ones(inst.N), constraints=LinearConstraint(inst.Acov.astype(float), np.ones(inst.E), np.inf),
                   integrality=np.ones(inst.N), bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
        return {"opt": float(np.round(res.fun)) if res.x is not None else None, "optimal": res.status == 0,
                "method": "HiGHS MILP", "time_s": time.perf_counter() - t0}
    if isinstance(inst, MaxCut):
        n, E = inst.n, inst.edges
        if n <= 22 and not force_milp:
            idx = np.arange(2 ** (n - 1))                               # fix x_{n-1} = 0 (symmetry)
            X = ((idx[:, None] >> np.arange(n - 1)[None, :]) & 1).astype(np.int8)
            X = np.concatenate([X, np.zeros((len(idx), 1), np.int8)], axis=1)
            cuts = (X[:, E[:, 0]] != X[:, E[:, 1]]).sum(axis=1)
            return {"opt": float(cuts.max()), "optimal": True, "method": "brute force 2^(n-1)", "time_s": time.perf_counter() - t0}
        m = len(E); nv = n + m
        A = lil_matrix((2 * m + 1, nv)); lo = np.full(2 * m + 1, -np.inf); hi = np.zeros(2 * m + 1)
        for k, (u, v) in enumerate(E):
            A[2 * k, n + k] = 1; A[2 * k, u] = -1; A[2 * k, v] = -1; hi[2 * k] = 0          # y - x_u - x_v <= 0
            A[2 * k + 1, n + k] = 1; A[2 * k + 1, u] = 1; A[2 * k + 1, v] = 1; hi[2 * k + 1] = 2  # y + x_u + x_v <= 2
        A[2 * m, 0] = 1; lo[2 * m] = 0; hi[2 * m] = 0                                          # symmetry: x_0 = 0
        c = np.concatenate([np.zeros(n), -np.ones(m)])
        res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1),
                   options={"time_limit": time_limit, "disp": False})
        return {"opt": float(-np.round(res.fun)) if res.x is not None else None, "optimal": res.status == 0,
                "method": "HiGHS MILP", "time_s": time.perf_counter() - t0,
                "dual_bound": float(-res.mip_dual_bound) if getattr(res, "mip_dual_bound", None) is not None else None}
    raise TypeError(type(inst))
