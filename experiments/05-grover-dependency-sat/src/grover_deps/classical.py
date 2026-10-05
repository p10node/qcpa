"""Classical baselines: brute force, DPLL (numpy, tracks oracle/clause evaluations), pysat."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .cnf import CNF


@dataclass
class SolveResult:
    sat: bool
    solution: tuple[int, ...] | None
    n_solutions: int | None   # None if not exhaustively counted
    time_s: float
    evals: int                # "oracle"/clause evaluations used (method-dependent resource count)


def brute_force(cnf: CNF) -> SolveResult:
    t0 = time.perf_counter()
    sols = cnf.all_satisfying_assignments()
    evals = 2 ** cnf.n_vars
    return SolveResult(bool(sols), sols[0] if sols else None, len(sols), time.perf_counter() - t0, evals)


def dpll_numpy(cnf: CNF) -> SolveResult:
    """Minimal recursive DPLL with unit propagation, implemented directly on the clause list
    (numpy not actually needed for correctness at these sizes; kept dependency-free and simple).
    `evals` counts full-CNF satisfaction checks performed at leaves + unit-propagation clause
    scans, i.e. total individual clause evaluations -- the resource this experiment compares
    against Grover's oracle-application count."""
    t0 = time.perf_counter()
    evals = 0
    n = cnf.n_vars
    clauses = [list(c) for c in cnf.clauses]

    def clause_status(clause, assign):
        """Return True (sat), False (unsat/all false), or None (undetermined) for a partial
        assignment (dict var0idx -> 0/1)."""
        unassigned = []
        for l in clause:
            v = abs(l) - 1
            if v not in assign:
                unassigned.append(l)
                continue
            val = assign[v]
            if (l > 0 and val == 1) or (l < 0 and val == 0):
                return True, unassigned
        if not unassigned:
            return False, unassigned
        return None, unassigned

    def dpll(assign: dict[int, int]) -> dict[int, int] | None:
        nonlocal evals
        # unit propagation
        changed = True
        assign = dict(assign)
        while changed:
            changed = False
            for clause in clauses:
                evals += 1
                status, unassigned = clause_status(clause, assign)
                if status is False:
                    return None
                if status is None and len(unassigned) == 1:
                    l = unassigned[0]
                    assign[abs(l) - 1] = 1 if l > 0 else 0
                    changed = True
        if len(assign) == n:
            evals += 1
            return assign if cnf.is_satisfied([assign[i] for i in range(n)]) else None
        # branch on first unassigned var
        var = next(v for v in range(n) if v not in assign)
        for val in (1, 0):
            a2 = dict(assign)
            a2[var] = val
            res = dpll(a2)
            if res is not None:
                return res
        return None

    sol = dpll({})
    t = time.perf_counter() - t0
    if sol is None:
        return SolveResult(False, None, 0, t, evals)
    return SolveResult(True, tuple(sol[i] for i in range(n)), None, t, evals)


def pysat_solve(cnf: CNF, solver: str = "Glucose4") -> SolveResult:
    from pysat.solvers import Solver
    t0 = time.perf_counter()
    with Solver(name=solver, bootstrap_with=cnf.clauses) as s:
        sat = s.solve()
        model = s.get_model() if sat else None
        stats = s.accum_stats() if hasattr(s, "accum_stats") else {}
    t = time.perf_counter() - t0
    solution = None
    if model is not None:
        vals = {abs(l) - 1: (1 if l > 0 else 0) for l in model}
        solution = tuple(vals.get(i, 0) for i in range(cnf.n_vars))
    evals = stats.get("conflicts", 0) + stats.get("decisions", 0) if stats else 0
    return SolveResult(bool(sat), solution, None, t, int(evals))
