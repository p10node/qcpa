"""Time-indexed QUBO for R|prec|Cmax on the slotted instance (Venturelli, Marchand, Rojo, arXiv:1506.08479
style), two objective encodings, decoding with repair, and the audit against the true objective.

Variables x_{j,m,t} (job j starts on machine m at slot t), t restricted to the pruned window.
  E = obj + A * sum_j (1 - sum_{m,t} x_{j,m,t})^2
        + B * sum_m sum_{j<k} sum_{overlapping (t,t')} x_{j,m,t} x_{k,m,t'}
        + C * sum_{(a->b)} sum_{m,m'} sum_{t' < t + d_{a,m}} x_{a,m,t} x_{b,m',t'}
  obj  "sink"     : sum_{j in sinks} sum (t + d_{j,m}) x_{j,m,t}     (= makespan iff a single sink)
       "makespan" : one-hot y_tau (tau in [LB, T]), obj = sum tau y_tau,
                    + C * sum x_{j,m,t} y_tau [t + d_{j,m} > tau]     (exact makespan, T - LB + 1 extra qubits)
  plus lam * sum cost_{j,m} x_{j,m,t} in both.
Penalty weights A = B = C = (range of obj) + 1: any infeasible assignment costs more than any feasible one.
"""
from __future__ import annotations
import itertools
import math
import numpy as np
from scipy.stats import spearmanr
from qcore.qubo import QUBO
from .instances import Instance
from .schedule import Schedule, evaluate, list_schedule, critical_path_lb
from .windows import windows


def build_qubo(inst_s: Instance, T: int, encoding: str = "sink", lam: float = 0.0, count_only: bool = False) -> tuple[QUBO | None, list, dict]:
    """count_only=True skips the dense Q allocation and returns only the variable/term counts in meta."""
    W = windows(inst_s, T)
    var = [(j, m, t) for (j, m), ts in W.items() for t in ts]
    sinks = inst_s.sinks()
    LB = int(np.ceil(critical_path_lb(inst_s)))
    yvar = list(range(LB, T + 1)) if encoding == "makespan" else []
    n = len(var) + len(yvar)
    idx = {v: i for i, v in enumerate(var)}
    yidx = {tau: len(var) + i for i, tau in enumerate(yvar)}
    obj_range = (len(sinks) * T if encoding == "sink" else T) + lam * sum(
        max(inst_s.mdur(j, m) * inst_s.cost[inst_s.machines[m]] for m in inst_s.compatible(j)) for j in range(inst_s.J))
    pen = float(obj_range) + 1.0
    Q = np.zeros((1, 1)) if count_only else np.zeros((n, n))
    if count_only:
        class _Sink:
            def __getitem__(self, k): return 0.0
            def __setitem__(self, k, v): pass
        Q = _Sink()
    # objective
    for (j, m, t), i in idx.items():
        if encoding == "sink" and j in sinks:
            Q[i, i] += t + inst_s.mdur(j, m)
        Q[i, i] += lam * inst_s.mdur(j, m) * inst_s.cost[inst_s.machines[m]]
    for tau, i in yidx.items():
        Q[i, i] += tau
    # one-hot per job (and on y): A (1 - sum x)^2 = A - 2A sum x + 2A sum_{i<i'} x x' + A sum x
    groups = [[idx[(j, m, t)] for (jj, m), ts in W.items() if jj == j for t in ts] for j in range(inst_s.J)]
    if yvar:
        groups.append(list(yidx.values()))
    offset = 0.0
    for g in groups:
        offset += pen
        for a in g:
            Q[a, a] -= pen
        for a, b in itertools.combinations(g, 2):
            Q[a, b] += 2 * pen
    n_quad = 0
    # machine overlap
    for m in range(inst_s.M):
        jobs_m = [(j, W[(j, m)]) for j in range(inst_s.J) if (j, m) in W]
        for (j, ts), (k, ts2) in itertools.combinations(jobs_m, 2):
            dj, dk = inst_s.mdur(j, m), inst_s.mdur(k, m)
            for t in ts:
                for t2 in ts2:
                    if t < t2 + dk and t2 < t + dj:
                        a, b = idx[(j, m, t)], idx[(k, m, t2)]
                        Q[min(a, b), max(a, b)] += pen; n_quad += 1
    # precedence
    for a_, b_ in inst_s.edges:
        for (j, m), ts in W.items():
            if j != a_:
                continue
            d = inst_s.mdur(a_, m)
            for (k, m2), ts2 in W.items():
                if k != b_:
                    continue
                for t in ts:
                    for t2 in ts2:
                        if t2 < t + d:
                            a, b = idx[(a_, m, t)], idx[(b_, m2, t2)]
                            Q[min(a, b), max(a, b)] += pen; n_quad += 1
    # makespan indicator
    for tau, iy in yidx.items():
        for (j, m, t), i in idx.items():
            if t + inst_s.mdur(j, m) > tau:
                Q[min(i, iy), max(i, iy)] += pen; n_quad += 1
    labels = [f"x[{inst_s.jobs[j]},m{m},t{t}]" for (j, m, t) in var] + [f"y[{tau}]" for tau in yvar]
    n_onehot_pairs = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    meta = {"n_vars": n, "n_x": len(var), "n_y": len(yvar), "n_unpruned": inst_s.J * inst_s.M * T, "penalty": pen,
            "n_quadratic_penalty_terms": n_quad, "n_onehot_pairs": n_onehot_pairs,
            "n_nonzero_offdiag": None if count_only else int(np.count_nonzero(np.triu(Q, 1))),
            "encoding": encoding, "T": T, "LB": LB}
    if count_only:
        return None, var + [("y", tau) for tau in yvar], meta
    return QUBO(Q, offset, labels), var + [("y", tau) for tau in yvar], meta


def decode(x, var, J: int) -> tuple[list, list, bool, int | None]:
    """Returns (start per job or None, machine per job or None, one_hot_ok, makespan_var or None)."""
    x = np.asarray(x).astype(int)
    start = [None] * J; mach = [None] * J; ok = True; y = None; ycount = 0
    hits = [[] for _ in range(J)]
    for v, b in zip(var, x):
        if not b:
            continue
        if v[0] == "y":
            ycount += 1; y = v[1]
        else:
            hits[v[0]].append(v)
    for j in range(J):
        if len(hits[j]) == 1:
            start[j] = hits[j][0][2]; mach[j] = hits[j][0][1]
        else:
            ok = False
    if any(v[0] == "y" for v in var) and ycount != 1:
        ok = False
    return start, mach, ok, y


def to_schedule(start, mach, J: int) -> Schedule | None:
    if any(s is None for s in start):
        return None
    return Schedule(np.array(start, float), np.array(mach, int))


def repair(inst_s: Instance, start, mach) -> Schedule:
    """Decoded start times become priorities (earlier = higher; undecoded jobs last) and decoded machines
    are kept; insertion list scheduling then produces a feasible schedule on the slotted instance."""
    J = inst_s.J
    prio = np.array([-(s if s is not None else 10 ** 6) for s in start], float)
    machine_of = [m if (m is not None and np.isfinite(inst_s.mdur(j, m))) else None for j, m in enumerate(mach)]
    return list_schedule(inst_s, prio, machine_of, insertion=True)


def audit(inst_s: Instance, qubo: QUBO, var, meta: dict, opt_disc: float, lam: float = 0.0,
          max_qubits: int = 22, max_onehot: int = 300_000) -> dict | None:
    """Two enumerations. (i) All 2^n bitstrings via the Hamiltonian diagonal (n <= max_qubits): is the global
    argmin one-hot, feasible and optimal? (ii) The one-hot subspace (product of the per-job windows, and the
    y window; <= max_onehot points): number of feasible schedules, degeneracy of the optimum, and Spearman
    between QUBO energy and the true objective on the feasible set (where a proxy objective would show)."""
    n = qubo.n; J = inst_s.J
    out = {"n_qubits": n, "opt_disc": opt_disc}
    n_terms = int(np.count_nonzero(qubo.Q))
    if n <= max_qubits and n_terms * 2 ** n <= 4e9:          # diagonal cost is O(terms * 2^n)
        E = qubo.to_hamiltonian().diagonal()
        kmin = int(np.argmin(E)); bits = [int(c) for c in format(kmin, f"0{n}b")]
        st, mc, ok, y = decode(bits, var, J)
        s = to_schedule(st, mc, J) if ok else None
        ev = evaluate(inst_s, s, lam) if s is not None else {"valid": False, "objective": float("inf")}
        out.update({"global_argmin_onehot": ok, "global_argmin_feasible": bool(ev["valid"]), "global_argmin_objective": ev["objective"],
                    "global_min_energy": float(E[kmin]), "global_argmin_is_optimal": bool(ev["valid"] and abs(ev["objective"] - opt_disc) < 1e-9)})
    groups = [[i for i, v in enumerate(var) if v[0] == j] for j in range(J)]
    ygroup = [i for i, v in enumerate(var) if v[0] == "y"]
    if ygroup:
        groups.append(ygroup)
    size = math.prod(len(g) for g in groups)          # Python int: no int64 overflow for large windows
    out["n_onehot_assignments"] = size
    if size > max_onehot:
        return out
    feas_e, feas_obj, distinct_opt = [], [], set()
    x = np.zeros(n)
    for choice in itertools.product(*groups):
        x[:] = 0; x[list(choice)] = 1
        st, mc, ok, y = decode(x, var, J)
        sc = to_schedule(st, mc, J)
        e = evaluate(inst_s, sc, lam)
        if not e["valid"] or (y is not None and abs(y - e["makespan"]) > 1e-9):   # y must be the tight makespan
            continue
        feas_e.append(qubo.energy(x)); feas_obj.append(e["objective"])
        if abs(e["objective"] - opt_disc) < 1e-9:
            distinct_opt.add((tuple(st), tuple(mc)))
    rho = float(spearmanr(feas_e, feas_obj).statistic) if len(set(feas_obj)) > 1 and len(set(feas_e)) > 1 else 1.0
    out.update({"n_feasible_assignments": len(feas_e), "n_optimal_schedules": len(distinct_opt),
                "onehot_min_energy": float(min(feas_e)) if feas_e else None,
                "onehot_argmin_is_optimal": bool(feas_e and abs(feas_obj[int(np.argmin(feas_e))] - opt_disc) < 1e-9),
                "spearman_energy_vs_objective": rho,
                "energy_equals_objective": bool(np.allclose(feas_e, feas_obj)) if feas_e else None})
    return out
