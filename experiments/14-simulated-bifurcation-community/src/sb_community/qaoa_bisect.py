"""QAOA for the modularity bisection Ising Hamiltonian, built on the qcore IR.

Copied/adapted from experiments/01-qaoa-maxcut-scaling/src/qaoa_maxcut/qaoa.py (each experiment
keeps its own copy per the experiment contract). Sign convention preserved verbatim: cost_layer
implements exp(-i gamma C) with C = -H, where H = modularity_ising_hamiltonian(B, m) already
satisfies "minimise H <=> maximise modularity" (same role as C = -H in the MaxCut experiment), so
the same literature-style angle schedules apply.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

from qcore import Circuit, Hamiltonian


def cost_layer(c: Circuit, H: Hamiltonian, gamma: float) -> None:
    """exp(-i gamma C) with C = -H."""
    for t in H.terms:
        s = t.support
        if len(s) == 0:
            continue
        if len(s) == 1:
            c.rz(-2 * gamma * t.coef, s[0])
        elif len(s) == 2:
            c.rzz(-2 * gamma * t.coef, s[0], s[1])
        else:
            raise ValueError("cost layer supports up to 2-local diagonal terms")


def qaoa_circuit(H: Hamiltonian, gammas, betas) -> Circuit:
    n = H.n_qubits
    c = Circuit(n, name="qaoa_modularity")
    for q in range(n):
        c.h(q)
    for gamma, beta in zip(gammas, betas):
        cost_layer(c, H, gamma)
        for q in range(n):
            c.rx(2 * beta, q)
    return c


def energy_fn(backend, H: Hamiltonian, p: int, shots: int | None = None):
    def f(x):
        x = np.asarray(x, float)
        circ = qaoa_circuit(H, x[:p], x[p:])
        return backend.expval(circ, H, shots=shots)
    return f


def optimize(backend, H: Hamiltonian, p: int, x0, maxiter: int = 150, shots=None):
    f = energy_fn(backend, H, p, shots)
    hist = []

    def g(x):
        v = f(x); hist.append(v); return v
    r = minimize(g, np.asarray(x0, float), method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return r.x, float(r.fun), len(hist)


def transfer_init(p: int) -> np.ndarray:
    """Linear-ramp (TQA-style) initial angles (Sack & Serbyn 2021)."""
    dt = 0.75
    gam = np.array([(k + 0.5) / p * dt for k in range(p)])
    bet = np.array([(1 - (k + 0.5) / p) * dt for k in range(p)])
    return np.concatenate([gam, bet])


def sample_stats(backend, H: Hamiltonian, x, p, shots=2000):
    circ = qaoa_circuit(H, x[:p], x[p:]).measure_all()
    res = backend.run(circ, shots=shots)
    energies = {b: H.energy_of_bitstring(b) for b in res.counts}
    best = min(energies.values())
    mean = sum(energies[b] * c for b, c in res.counts.items()) / shots
    return {"best_sampled_energy": best, "mean_sampled_energy": mean, "counts": res.counts}
