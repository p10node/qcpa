"""QAOA (p <= 2) on the smallest non-trivial factoring QUBO, statevector via qcore.get_backend (aer by default).

The cost Hamiltonian is the QUBO divided by its largest coefficient (so angles are O(1)), mapped to Z / ZZ terms by
qcore.Hamiltonian.from_qubo; cost layer exp(-i gamma H) with rz / rzz, mixer rx(2 beta). Success = probability mass on
basis states that decode to the factors (the decoder reads only the p / q qubits). No warm start: at <= 12 qubits any
classical warm start (SA, local search) already returns the factors.
"""
from __future__ import annotations
import numpy as np

from qcore import Circuit, Hamiltonian
from qcore.optim import cobyla


def cost_hamiltonian(qubo) -> tuple[Hamiltonian, float]:
    from .solvers import qubo_scale
    s = qubo_scale(qubo.Q)
    return Hamiltonian.from_qubo(np.asarray(qubo.Q, float) / s, qubo.offset / s).simplify(), s


def circuit(H: Hamiltonian, gammas, betas) -> Circuit:
    n = H.n_qubits
    c = Circuit(n, name="qaoa")
    for q in range(n):
        c.h(q)
    for g, b in zip(gammas, betas):
        for t in H.terms:
            s = t.support
            if len(s) == 1:
                c.rz(2 * g * t.coef, s[0])
            elif len(s) == 2:
                c.rzz(2 * g * t.coef, s[0], s[1])
        for q in range(n):
            c.rx(2 * b, q)
    return c


def success_mask_bigendian(enc) -> np.ndarray:
    """Big-endian basis index b -> qubit q value (b >> (n-1-q)) & 1; True where the decoded p * q = N."""
    n = enc.n_vars
    b = np.arange(1 << n)
    X = np.stack([(b >> (n - 1 - q)) & 1 for q in range(n)], axis=1)
    return enc.success(X)


def run(enc, backend, p_max: int = 2, grid: int = 24, restarts: int = 4, seed: int = 0) -> dict:
    H, scale = cost_hamiltonian(enc.qubo)
    E = H.diagonal()
    succ = success_mask_bigendian(enc)
    e_min = float(E.min())

    def stats(theta, p):
        pr = backend.probabilities(circuit(H, theta[:p], theta[p:]))
        return float(pr @ E), float(pr[succ].sum()), float(pr[np.isclose(E, e_min)].sum())

    out = {"n_qubits": enc.n_vars, "N": enc.sp.N, "uniform_p_success": float(succ.mean()), "scale": scale, "layers": {}}
    gs = np.linspace(0, np.pi, grid, endpoint=False); bs = np.linspace(0, np.pi / 2, grid, endpoint=False)
    best_e, best_p = (np.inf, None), (-1.0, None)
    for g in gs:
        for b in bs:
            e, ps, _ = stats(np.array([g, b]), 1)
            if e < best_e[0]:
                best_e = (e, np.array([g, b]))
            if ps > best_p[0]:
                best_p = (ps, np.array([g, b]))
    rng = np.random.default_rng(seed)
    prev = best_e[1]
    for p in range(1, p_max + 1):
        k = len(prev) // 2                       # INTERP-style init from the previous depth's optimum
        grid_old = np.linspace(0, 1, k) if k > 1 else np.zeros(1)
        grid_new = np.linspace(0, 1, p) if p > 1 else np.zeros(1)
        inits = [np.concatenate([np.interp(grid_new, grid_old, prev[:k]), np.interp(grid_new, grid_old, prev[k:])])]
        inits += [np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)]) for _ in range(restarts - 1)]
        best = None; nfev = 0
        for x0 in inits:
            r = cobyla(lambda th: stats(th, p)[0], x0, maxiter=300, rhobeg=0.2)
            nfev += r.nfev
            if best is None or r.fun < best.fun:
                best = r
        e, ps, pg = stats(best.x, p)
        out["layers"][str(p)] = {"energy": e, "p_success": ps, "p_ground": pg, "nfev": nfev,
                                 "angles": [float(a) for a in best.x]}
        prev = best.x
    out["p1_grid_best_energy"] = {"energy": best_e[0], "p_success": stats(best_e[1], 1)[1]}
    out["p1_grid_oracle_p_success"] = best_p[0]        # angles chosen by P(success) itself: uses the answer
    out["e_uniform"] = float(E.mean()); out["e_min"] = e_min
    return out
