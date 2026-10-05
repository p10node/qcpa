"""QAOA circuit construction on the qcore IR + warm-start variant (Egger, Marecek, Woerner, Quantum 5, 479 (2021))."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

from qcore import Circuit, Hamiltonian
from qcore.ir import Gate


def cost_layer(c: Circuit, H: Hamiltonian, gamma: float) -> None:
    """exp(-i gamma C) with C = -H (MaxCut objective), so literature angles (e.g. p=1 3-regular: gamma=0.616, beta=0.393) apply."""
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


def qaoa_circuit(H: Hamiltonian, gammas, betas, warm: np.ndarray | None = None) -> Circuit:
    """Standard QAOA: |+>^n, then p layers of cost/mixer.
    warm: optional continuous relaxation c in [0,1]^n -> warm-start init state + rotated mixer."""
    n = H.n_qubits
    c = Circuit(n, name="qaoa")
    if warm is None:
        for q in range(n):
            c.h(q)
    else:
        thetas = 2 * np.arcsin(np.sqrt(warm))
        for q in range(n):
            c.ry(float(thetas[q]), q)
    for gamma, beta in zip(gammas, betas):
        cost_layer(c, H, gamma)
        if warm is None:
            for q in range(n):
                c.rx(2 * beta, q)
        else:
            for q in range(n):
                th = float(thetas[q])
                c.ry(-th, q); c.rz(2 * beta, q); c.ry(th, q)
    return c


def energy_fn(backend, H: Hamiltonian, p: int, warm=None, shots: int | None = None):
    def f(x):
        x = np.asarray(x, float)
        circ = qaoa_circuit(H, x[:p], x[p:], warm)
        return backend.expval(circ, H, shots=shots)
    return f


def optimize(backend, H: Hamiltonian, p: int, x0, warm=None, maxiter: int = 150, shots=None):
    f = energy_fn(backend, H, p, warm, shots)
    hist = []

    def g(x):
        v = f(x); hist.append(v); return v
    r = minimize(g, np.asarray(x0, float), method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return r.x, float(r.fun), len(hist), hist


def transfer_init(p: int) -> np.ndarray:
    """Linear-ramp (TQA-style) initial angles; good universal start (Sack & Serbyn 2021)."""
    dt = 0.75
    gam = np.array([(k + 0.5) / p * dt for k in range(p)])
    bet = np.array([(1 - (k + 0.5) / p) * dt for k in range(p)])
    return np.concatenate([gam, bet])


def sample_stats(backend, H: Hamiltonian, x, p, warm=None, shots=2000):
    circ = qaoa_circuit(H, x[:p], x[p:], warm).measure_all()
    res = backend.run(circ, shots=shots)
    energies = {b: H.energy_of_bitstring(b) for b in res.counts}
    best = min(energies.values())
    mean = sum(energies[b] * c for b, c in res.counts.items()) / shots
    return {"best_sampled_energy": best, "mean_sampled_energy": mean, "counts": res.counts}
