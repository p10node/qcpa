"""Exact solvers via scipy's HiGHS MILP: (a) a continuous-time disjunctive (big-M) model for
R|prec|Cmax (+ lam * cost) - the true optimum; (b) a time-indexed model on the slotted instance
with the same start-time windows as the QUBO - the discretised optimum the QUBO is trying to reach."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from .instances import Instance
from .schedule import Schedule, evaluate, heft
from .windows import windows as _windows


def milp_continuous(inst: Instance, lam: float = 0.0, time_limit: float = 60.0) -> tuple[Schedule | None, dict]:
    """Variables: S_j >= 0 (start), a_{j,m} in {0,1} (assignment), o_{jk} in {0,1} (order of an
    unordered pair on a shared machine), Cmax. Big-M = HEFT makespan (an upper bound on every finish)."""
    t0 = time.perf_counter()
    J, M = inst.J, inst.M
    h, _ = heft(inst, lam); UB = evaluate(inst, h, lam)["makespan"]; bigM = UB + 1.0
    compat = [inst.compatible(j) for j in range(J)]
    # index map
    iS = list(range(J)); n = J
    iA = {}
    for j in range(J):
        for m in compat[j]:
            iA[(j, m)] = n; n += 1
    # pairs not ordered by precedence (transitive closure)
    import networkx as nx
    G = inst.graph(); TC = nx.transitive_closure_dag(G)
    pairs = [(j, k) for j in range(J) for k in range(j + 1, J) if not TC.has_edge(j, k) and not TC.has_edge(k, j)
             and set(compat[j]) & set(compat[k])]
    iO = {}
    for (j, k) in pairs:
        iO[(j, k)] = n; n += 1
    iC = n; n += 1
    c = np.zeros(n); c[iC] = 1.0
    for (j, m), v in iA.items():
        c[v] += lam * inst.mdur(j, m) * inst.cost[inst.machines[m]]
    rows, lo, hi = [], [], []

    def add(coefs: dict, lb, ub):
        rows.append(coefs); lo.append(lb); hi.append(ub)
    for j in range(J):                                              # assignment
        add({iA[(j, m)]: 1.0 for m in compat[j]}, 1.0, 1.0)
        # Cmax >= S_j + sum_m d_jm a_jm
        add({iC: 1.0, iS[j]: -1.0, **{iA[(j, m)]: -inst.mdur(j, m) for m in compat[j]}}, 0.0, np.inf)
    for a, b in inst.edges:                                         # precedence: S_b - S_a - D_a >= 0
        add({iS[b]: 1.0, iS[a]: -1.0, **{iA[(a, m)]: -inst.mdur(a, m) for m in compat[a]}}, 0.0, np.inf)
    for (j, k) in pairs:                                            # disjunction on each shared machine
        for m in set(compat[j]) & set(compat[k]):
            # o=1: k after j:  S_k - S_j - d_jm >= -M(3 - o - a_jm - a_km)  -> S_k - S_j - M o - M a_jm - M a_km >= d_jm - 3M
            add({iS[k]: 1.0, iS[j]: -1.0, iO[(j, k)]: -bigM, iA[(j, m)]: -bigM, iA[(k, m)]: -bigM}, inst.mdur(j, m) - 3 * bigM, np.inf)
            # o=0: j after k:  S_j - S_k - d_km >= -M(2 + o - a_jm - a_km) -> S_j - S_k + M o - M a_jm - M a_km >= d_km - 2M
            add({iS[j]: 1.0, iS[k]: -1.0, iO[(j, k)]: bigM, iA[(j, m)]: -bigM, iA[(k, m)]: -bigM}, inst.mdur(k, m) - 2 * bigM, np.inf)
    A = lil_matrix((len(rows), n))
    for r, coefs in enumerate(rows):
        for v, cf in coefs.items():
            A[r, v] = cf
    integrality = np.zeros(n); lb = np.zeros(n); ub = np.full(n, np.inf)
    for v in list(iA.values()) + list(iO.values()):
        integrality[v] = 1; ub[v] = 1
    ub[iC] = UB
    for j in range(J):
        ub[iS[j]] = UB
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "disp": False})
    info = {"time_s": time.perf_counter() - t0, "status": int(res.status), "optimal": res.status == 0,
            "n_binary": len(iA) + len(iO), "n_constraints": len(rows), "message": res.message}
    if res.x is None:
        return None, info
    x = res.x
    mach = np.zeros(J, dtype=int)
    for (j, m), v in iA.items():
        if x[v] > 0.5:
            mach[j] = m
    start = np.round(x[:J], 6)
    return Schedule(start, mach), info


def milp_discrete(inst_s: Instance, T: int, lam: float = 0.0, time_limit: float = 60.0) -> tuple[Schedule | None, dict]:
    """Time-indexed model on the slotted instance with QUBO windows: x_{j,m,t} in {0,1};
    one-hot per job; per (machine, slot) capacity <= 1; precedence via expected start/finish
    (exact because of one-hot); Cmax >= finish_j. Same variable set as the QUBO."""
    t0 = time.perf_counter()
    W = _windows(inst_s, T)
    var = [(j, m, t) for (j, m), ts in W.items() for t in ts]
    idx = {v: i for i, v in enumerate(var)}
    n = len(var) + 1; iC = n - 1
    c = np.zeros(n); c[iC] = 1.0
    for (j, m, t), i in idx.items():
        c[i] += lam * inst_s.mdur(j, m) * inst_s.cost[inst_s.machines[m]]
    rows, lo, hi = [], [], []

    def add(coefs, lb, ub):
        rows.append(coefs); lo.append(lb); hi.append(ub)
    J = inst_s.J
    for j in range(J):
        add({idx[(j, m, t)]: 1.0 for (jj, m), ts in W.items() if jj == j for t in ts}, 1.0, 1.0)
        add({iC: 1.0, **{idx[(j, m, t)]: -(t + inst_s.mdur(j, m)) for (jj, m), ts in W.items() if jj == j for t in ts}}, 0.0, np.inf)
    for m in range(inst_s.M):
        for tau in range(T):
            coefs = {}
            for (j, mm), ts in W.items():
                if mm != m:
                    continue
                d = inst_s.mdur(j, m)
                for t in ts:
                    if t <= tau < t + d:
                        coefs[idx[(j, m, t)]] = 1.0
            if len(coefs) > 1:
                add(coefs, -np.inf, 1.0)
    for a, b in inst_s.edges:
        coefs = {}
        for (j, m), ts in W.items():
            if j == b:
                for t in ts:
                    coefs[idx[(b, m, t)]] = coefs.get(idx[(b, m, t)], 0.0) + t
            if j == a:
                for t in ts:
                    coefs[idx[(a, m, t)]] = coefs.get(idx[(a, m, t)], 0.0) - (t + inst_s.mdur(a, m))
        add(coefs, 0.0, np.inf)
    A = lil_matrix((len(rows), n))
    for r, coefs in enumerate(rows):
        for v, cf in coefs.items():
            A[r, v] = cf
    integrality = np.ones(n); integrality[iC] = 0
    ub = np.ones(n); ub[iC] = T
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integrality, bounds=Bounds(np.zeros(n), ub),
               options={"time_limit": time_limit, "disp": False})
    info = {"time_s": time.perf_counter() - t0, "status": int(res.status), "optimal": res.status == 0,
            "n_binary": len(var), "n_constraints": len(rows), "message": res.message}
    if res.x is None:
        return None, info
    start = np.zeros(J); mach = np.zeros(J, dtype=int)
    for (j, m, t), i in idx.items():
        if res.x[i] > 0.5:
            start[j] = t; mach[j] = m
    return Schedule(start, mach), info
