"""One-hot QUBO for k-colouring with spilling, plus the audit against the true objective."""
from __future__ import annotations
import itertools
import numpy as np
from qcore.qubo import QUBO
from .interference import Instance
from .solvers import is_valid, spill_cost


def var(v_index: int, choice: int, k: int) -> int:
    return v_index * (k + 1) + choice


def build_qubo(inst: Instance, k: int, A: float | None = None, B: float | None = None) -> tuple[QUBO, list]:
    """x_{v,c}, c in 0..k-1 = colour, c = k = spill.
    E = sum_v w_v x_{v,k} + A * sum_v (1 - sum_c x_{v,c})^2 + B * sum_{(u,v) in E} sum_{c<k} x_{u,c} x_{v,c}.
    Defaults: B = sum(w) + 1 (a conflict is never cheaper than spilling), A = 2B."""
    G = inst.graph; w = inst.weights
    nodes = list(G.nodes); idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes); K = k + 1; N = n * K
    if B is None:
        B = sum(w.values()) + 1.0
    if A is None:
        A = 2.0 * B
    Q = np.zeros((N, N))
    for v in nodes:
        Q[var(idx[v], k, k), var(idx[v], k, k)] += w[v]
    for u, v in G.edges:
        for c in range(k):
            a, b = var(idx[u], c, k), var(idx[v], c, k)
            Q[min(a, b), max(a, b)] += B
    base = QUBO(Q, 0.0, labels=[f"x[{v},{c if c < k else 'spill'}]" for v in nodes for c in range(K)])
    M = np.zeros((n, N))
    for i in range(n):
        for c in range(K):
            M[i, var(i, c, k)] = 1.0
    return base.add_penalty(M, np.ones(n), A), nodes


def assignment_to_x(nodes, spill: set, colour: dict, k: int) -> np.ndarray:
    K = k + 1
    x = np.zeros(len(nodes) * K, dtype=int)
    for i, v in enumerate(nodes):
        x[var(i, k if v in spill else colour[v], k)] = 1
    return x


def decode(x, nodes, k: int) -> tuple[set, dict, bool]:
    """One-hot decode; returns (spill, colour, one_hot_ok). Nodes with 0 or >= 2 set bits count as invalid."""
    K = k + 1
    x = np.asarray(x).reshape(len(nodes), K)
    spill, colour, ok = set(), {}, True
    for i, v in enumerate(nodes):
        on = np.flatnonzero(x[i])
        if len(on) != 1:
            ok = False; spill.add(v); continue
        c = int(on[0])
        if c == k:
            spill.add(v)
        else:
            colour[v] = c
    return spill, colour, ok


def true_objective(inst: Instance, spill: set, colour: dict, k: int) -> float:
    return spill_cost(inst, spill) if is_valid(inst, spill, colour, k) else float("inf")


def audit(inst: Instance, k: int, qubo: QUBO, nodes) -> dict:
    """Enumerate the one-hot subspace ((k+1)^n assignments) and, when n(k+1) <= 20, all 2^{n(k+1)}
    bitstrings, to check whether the QUBO's minimisers are feasible and optimal."""
    n = len(nodes); K = k + 1
    best_true, best_e_onehot, argmin_onehot_true = float("inf"), float("inf"), None
    for choice in itertools.product(range(K), repeat=n):
        spill = {nodes[i] for i in range(n) if choice[i] == k}
        colour = {nodes[i]: choice[i] for i in range(n) if choice[i] < k}
        t = true_objective(inst, spill, colour, k)
        best_true = min(best_true, t)
        e = qubo.energy(assignment_to_x(nodes, spill, colour, k))
        if e < best_e_onehot - 1e-9:
            best_e_onehot, argmin_onehot_true = e, t
    out = {"n_assignments": K ** n, "true_optimum": best_true, "onehot_argmin_true_cost": argmin_onehot_true,
           "onehot_argmin_is_optimal": bool(abs(argmin_onehot_true - best_true) < 1e-9)}
    if n * K <= 20:
        E = qubo.to_hamiltonian().diagonal()
        kmin = int(np.argmin(E)); bits = np.array([int(c) for c in format(kmin, f"0{n * K}b")])
        spill, colour, ok = decode(bits, nodes, k)
        out["global_argmin_onehot"] = ok
        out["global_argmin_feasible"] = bool(ok and is_valid(inst, spill, colour, k))
        out["global_argmin_true_cost"] = true_objective(inst, spill, colour, k) if ok else float("inf")
        out["global_min_energy"] = float(E[kmin]); out["onehot_min_energy"] = best_e_onehot
    return out
