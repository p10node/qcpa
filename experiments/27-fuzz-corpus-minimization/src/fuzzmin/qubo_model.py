"""Two QUBO encodings of weighted set cover and the audit against the true constrained objective.

exactly-one (the encoding of the test-minimisation literature, arXiv:2308.05505 and experiment 02):
    E = sum_i w_i x_i + lam * sum_e (1 - sum_{i in cov(e)} x_i)^2          (N qubits)
slack (Lucas 2014 §5.1, at-least-one):
    E = sum_i w_i x_i + lam * sum_e (sum_{i in cov(e)} x_i - 1 - sum_b 2^b y_{e,b})^2
    with ceil(log2 m_e) slack bits per edge (m_e = number of coverers)      (N + sum_e ceil(log2 m_e) qubits)
lam = max_i w_i + 1 in both (leaving an edge uncovered is never cheaper than adding a seed)."""
from __future__ import annotations
import numpy as np
from qcore.qubo import QUBO
from .instance import Instance


def build_qubo(inst: Instance, encoding: str = "slack", weighted: bool = False, lam: float | None = None) -> tuple[QUBO, dict]:
    w = inst.w if weighted else np.ones(inst.N)
    lam = float(w.max() + 1.0) if lam is None else lam
    m = inst.A.sum(axis=1)
    if encoding == "exactly-one":
        n = inst.N
        base = QUBO(np.diag(w.astype(float)), 0.0, labels=[f"x{i}" for i in range(n)])
        q = base.add_penalty(inst.A.astype(float), np.ones(inst.E), lam)
        meta = {"n_vars": n, "n_x": n, "n_slack": 0, "lam": lam}
        return q, meta
    bits = [int(np.ceil(np.log2(k))) if k > 1 else 0 for k in m]
    n = inst.N + sum(bits)
    Q = np.zeros((n, n)); Q[np.arange(inst.N), np.arange(inst.N)] = w
    M = np.zeros((inst.E, n)); off = inst.N
    for e in range(inst.E):
        M[e, :inst.N] = inst.A[e]
        for b in range(bits[e]):
            M[e, off + b] = -(2 ** b)
        off += bits[e]
    labels = [f"x{i}" for i in range(inst.N)] + [f"y{e}_{b}" for e in range(inst.E) for b in range(bits[e])]
    q = QUBO(Q, 0.0, labels).add_penalty(M, np.ones(inst.E), lam)
    return q, {"n_vars": n, "n_x": inst.N, "n_slack": n - inst.N, "lam": lam}


def slack_qubits(inst: Instance) -> int:
    m = inst.A.sum(axis=1)
    return int(sum(int(np.ceil(np.log2(k))) for k in m if k > 1))


def decode(x, inst: Instance) -> np.ndarray:
    return np.asarray(x[:inst.N], bool)


def audit(inst: Instance, q: QUBO, encoding: str, opt: float, weighted: bool = False, max_qubits: int = 22) -> dict | None:
    """All 2^n bitstrings: is the global argmin a cover, and optimal? How many minimisers are covers?"""
    n = q.n
    if n > max_qubits or np.count_nonzero(q.Q) * 2 ** n > 4e9:
        return None
    E = q.to_hamiltonian().diagonal()
    kmin = int(np.argmin(E)); emin = float(E[kmin])
    bits = np.array([int(c) for c in format(kmin, f"0{n}b")])
    x = decode(bits, inst)
    feas = inst.covers(x)
    val = (inst.size(x) if weighted else inst.count(x)) if feas else float("inf")
    # energies of all covers: for covers, energy (slack) == objective iff slack bits chosen tight; check min over covers
    idx = np.arange(2 ** n)
    X = ((idx[:, None] >> (n - 1 - np.arange(inst.N))[None, :]) & 1).astype(bool)
    covers = np.all(inst.A.astype(np.int32) @ X.T.astype(np.int32) >= 1, axis=0) if inst.E else np.ones(2 ** n, bool)
    obj = (X @ (inst.w if weighted else np.ones(inst.N)))
    best_cover_energy = float(E[covers].min()) if covers.any() else None
    best_cover_obj = float(obj[covers].min()) if covers.any() else None
    n_min = int(np.sum(np.abs(E - emin) < 1e-9)); n_min_cover = int(np.sum((np.abs(E - emin) < 1e-9) & covers))
    return {"n_qubits": n, "global_min_energy": emin, "global_argmin_is_cover": bool(feas), "global_argmin_objective": val,
            "global_argmin_is_optimal": bool(feas and abs(val - opt) < 1e-9), "n_minimisers": n_min, "n_minimisers_cover": n_min_cover,
            "min_energy_over_covers": best_cover_energy, "min_objective_over_covers": best_cover_obj,
            "energy_equals_objective_at_best_cover": bool(best_cover_energy is not None and abs(best_cover_energy - best_cover_obj) < 1e-9)}
