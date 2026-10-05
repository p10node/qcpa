"""One-hot QUBO: x_{i,a} for each AP i and allowed start a; E = sum_{edges} sum_{a,b} g_ij * overlap(i,a,j,b) x_{i,a} x_{j,b}
+ A * sum_i (1 - sum_a x_{i,a})^2 with A = (upper bound on the interference) + 1."""
from __future__ import annotations
import itertools
import numpy as np
from qcore.qubo import QUBO
from .model import Instance


def build_qubo(inst: Instance) -> tuple[QUBO, list, dict]:
    var = [(i, a) for i in range(inst.n) for a in inst.options(i)]
    idx = {v: k for k, v in enumerate(var)}; N = len(var)
    Q = np.zeros((N, N)); n_quad = 0
    ub = 0.0
    for i in range(inst.n):
        for j in range(i + 1, inst.n):
            if inst.G[i, j] <= 0:
                continue
            ub += inst.G[i, j] * min(inst.widths[i], inst.widths[j])
            for a in inst.options(i):
                for b in inst.options(j):
                    ov = inst.overlap(i, a, j, b)
                    if ov > 0:
                        p, q = idx[(i, a)], idx[(j, b)]; Q[min(p, q), max(p, q)] += inst.G[i, j] * ov; n_quad += 1
    A = float(ub + 1.0)
    M = np.zeros((inst.n, N))
    for (i, a), k in idx.items():
        M[i, k] = 1.0
    q = QUBO(Q, 0.0, [f"x[{i},{a}]" for i, a in var]).add_penalty(M, np.ones(inst.n), A)
    return q, var, {"n_vars": N, "A": A, "n_quadratic": n_quad}


def decode(x, var, inst: Instance) -> tuple[np.ndarray, bool]:
    """One-hot decode; APs with 0 or >1 bits get the option minimising interference with the decoded rest (repair)."""
    x = np.asarray(x); assign = np.full(inst.n, -1); ok = True
    for i in range(inst.n):
        hits = [a for (ii, a), k in zip(var, range(len(var))) if ii == i and x[k] == 1]
        if len(hits) == 1:
            assign[i] = hits[0]
        else:
            ok = False
    for i in range(inst.n):
        if assign[i] < 0:
            best, bs = np.inf, inst.options(i)[0]
            for s in inst.options(i):
                c = sum(inst.G[i, j] * inst.overlap(i, s, j, int(assign[j])) for j in range(inst.n) if inst.G[i, j] > 0 and assign[j] >= 0)
                if c < best:
                    best, bs = c, s
            assign[i] = bs
    return assign, ok


def audit(inst: Instance, q: QUBO, var, opt: float, max_qubits: int = 22) -> dict | None:
    if q.n > max_qubits or np.count_nonzero(q.Q) * 2 ** q.n > 4e9:
        return None
    E = q.to_hamiltonian().diagonal(); kmin = int(np.argmin(E))
    bits = np.array([int(c) for c in format(kmin, f"0{q.n}b")])
    assign, ok = decode(bits, var, inst)
    val = inst.interference(assign)
    return {"n_qubits": q.n, "global_min_energy": float(E[kmin]), "global_argmin_one_hot": ok, "global_argmin_objective": val,
            "global_argmin_is_optimal": bool(ok and abs(val - opt) < 1e-9), "n_minimisers": int(np.sum(np.abs(E - E[kmin]) < 1e-9))}
