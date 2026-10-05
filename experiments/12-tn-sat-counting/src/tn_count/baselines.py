"""Classical baselines: vectorized brute-force enumeration (<=22 vars) and a DPLL model
counter with unit propagation, connected-component decomposition and component caching
(a small from-scratch relative of Relsat/Cachet/sharpSAT's #DPLL, <=50 vars -- see
README Section 3 and Section 6 for how this relates to sharpSAT/d4's DNNF compilation)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feature_models import CNF


def brute_force_count(cnf: CNF, fixed: dict[int, int] | None = None, max_free_vars: int = 22) -> int:
    """Exact count by enumerating every assignment of the free (non-fixed) variables,
    vectorized over all 2**m assignments at once with numpy (m = #free vars)."""
    fixed = fixed or {}
    free_vars = [v for v in range(1, cnf.n_vars + 1) if v not in fixed]
    m = len(free_vars)
    if m > max_free_vars:
        raise ValueError(f"brute force only supported for <= {max_free_vars} free vars, got {m}")
    col = {v: j for j, v in enumerate(free_vars)}
    size = 1 << m
    idx = np.arange(size, dtype=np.int64)
    ok = np.ones(size, dtype=bool)
    for clause in cnf.clauses:
        clause_ok = np.zeros(size, dtype=bool)
        satisfied_regardless = False
        for lit in clause:
            v = abs(lit)
            want = 1 if lit > 0 else 0
            if v in fixed:
                if fixed[v] == want:
                    satisfied_regardless = True
                    break
                continue
            bit = (idx >> col[v]) & 1
            clause_ok |= (bit == want)
        if satisfied_regardless:
            continue
        ok &= clause_ok
        if not ok.any():
            return 0
    return int(ok.sum())


def brute_force_marginal(cnf: CNF, var: int) -> float:
    denom = brute_force_count(cnf)
    if denom == 0:
        return float("nan")
    return brute_force_count(cnf, fixed={var: 1}) / denom


class _UNSAT(Exception):
    pass


def _vars_in(clauses) -> set[int]:
    s: set[int] = set()
    for c in clauses:
        for lit in c:
            s.add(abs(lit))
    return s


def _full_unit_propagate(clauses: set[frozenset[int]]) -> tuple[set[frozenset[int]], dict[int, int]]:
    assigned: dict[int, int] = {}
    clauses = set(clauses)
    while True:
        if frozenset() in clauses:
            raise _UNSAT()
        units = [c for c in clauses if len(c) == 1]
        if not units:
            return clauses, assigned
        lit = next(iter(units[0]))
        v, val = abs(lit), int(lit > 0)
        if v in assigned and assigned[v] != val:
            raise _UNSAT()
        assigned[v] = val
        new_clauses = set()
        for c in clauses:
            if lit in c:
                continue
            if -lit in c:
                c2 = c - {-lit}
                if not c2:
                    raise _UNSAT()
                new_clauses.add(c2)
            else:
                new_clauses.add(c)
        clauses = new_clauses


def _propagate_literal(clauses: set[frozenset[int]], lit: int) -> tuple[set[frozenset[int]], set[int]]:
    v = abs(lit)
    new_clauses = set()
    for c in clauses:
        if lit in c:
            continue
        if -lit in c:
            c2 = c - {-lit}
            if not c2:
                raise _UNSAT()
            new_clauses.add(c2)
        else:
            new_clauses.add(c)
    final_clauses, extra_assigned = _full_unit_propagate(new_clauses)
    return final_clauses, {v} | set(extra_assigned.keys())


def _components(clauses: set[frozenset[int]]) -> list[frozenset[frozenset[int]]]:
    var_to_clauses: dict[int, list[frozenset[int]]] = {}
    for c in clauses:
        for lit in c:
            var_to_clauses.setdefault(abs(lit), []).append(c)
    seen: set[frozenset[int]] = set()
    comps: list[frozenset[frozenset[int]]] = []
    for c in clauses:
        if c in seen:
            continue
        stack, comp = [c], set()
        seen.add(c)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for lit in cur:
                for c2 in var_to_clauses[abs(lit)]:
                    if c2 not in seen:
                        seen.add(c2)
                        stack.append(c2)
        comps.append(frozenset(comp))
    return comps


def _pick_var(clauses) -> int:
    counts: dict[int, int] = {}
    for c in clauses:
        for lit in c:
            counts[abs(lit)] = counts.get(abs(lit), 0) + 1
    return max(counts, key=counts.get)


def _count_cached(clauses: frozenset[frozenset[int]], cache: dict[frozenset, int]) -> int:
    if not clauses:
        return 1
    comps = _components(clauses)
    if len(comps) > 1:
        total = 1
        for comp in comps:
            total *= _count_cached(comp, cache)
        return total
    key = clauses
    if key in cache:
        return cache[key]
    v = _pick_var(clauses)
    vars_before = _vars_in(clauses)
    total = 0
    for lit in (v, -v):
        try:
            new_clauses, newly_assigned = _propagate_literal(set(clauses), lit)
        except _UNSAT:
            continue
        vanished = vars_before - newly_assigned - _vars_in(new_clauses)
        total += _count_cached(frozenset(new_clauses), cache) * (2 ** len(vanished))
    cache[key] = total
    return total


@dataclass
class DpllResult:
    count: int
    n_cache_entries: int


def dpll_count(cnf: CNF, fixed: dict[int, int] | None = None, max_vars: int = 50) -> DpllResult:
    """Exact #SAT via DPLL with unit propagation, component decomposition and component
    caching (memoizing sub-formula counts, as in DPLL#/sharpSAT/Cachet)."""
    if cnf.n_vars > max_vars:
        raise ValueError(f"dpll_count intended for <= {max_vars} vars, got {cnf.n_vars}")
    fixed = fixed or {}
    base_clauses = {frozenset(c) for c in cnf.clauses}
    for v, val in fixed.items():
        base_clauses.add(frozenset({v if val else -v}))
    try:
        clauses, assigned = _full_unit_propagate(base_clauses)
    except _UNSAT:
        return DpllResult(count=0, n_cache_entries=0)
    all_vars = set(range(1, cnf.n_vars + 1))
    vanished = all_vars - set(assigned.keys()) - _vars_in(clauses)
    cache: dict[frozenset, int] = {}
    total = _count_cached(frozenset(clauses), cache) * (2 ** len(vanished))
    return DpllResult(count=total, n_cache_entries=len(cache))


def dpll_marginal(cnf: CNF, var: int, max_vars: int = 50) -> float:
    denom = dpll_count(cnf, max_vars=max_vars).count
    if denom == 0:
        return float("nan")
    return dpll_count(cnf, fixed={var: 1}, max_vars=max_vars).count / denom
