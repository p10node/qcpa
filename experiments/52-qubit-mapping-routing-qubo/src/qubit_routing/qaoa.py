"""QAOA on the layout QUBO for the tiniest instances (<= 16 qubits). Circuit construction copied from experiment 26
(`regalloc_q/qaoa.py`, itself from experiment 01) with the warm-start variant of Egger, Marecek & Woerner,
Quantum 5, 479 (2021): init RY(theta_q)|0> with sin^2(theta_q / 2) = c_q and the matching rotated mixer."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from qcore import Circuit, Hamiltonian


def cost_layer(c: Circuit, H: Hamiltonian, gamma: float) -> None:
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
    """Cost layers exp(+i gamma H) (H = QUBO Hamiltonian to minimise; experiment 01/26 convention, equivalent by
    complex conjugation to the adiabatic path from |+> to the ground state of H) alternating with exp(-i beta X)."""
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


def optimize(backend, H: Hamiltonian, p: int, x0, warm=None, maxiter: int = 80):
    hist = []

    def f(x):
        x = np.asarray(x, float)
        v = backend.expval(qaoa_circuit(H, x[:p], x[p:], warm), H)
        hist.append(v)
        return v
    r = minimize(f, np.asarray(x0, float), method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return r.x, float(r.fun), len(hist)


def normalised(H: Hamiltonian) -> Hamiltonian:
    """H / max |coefficient| (same argmin; keeps the angles O(1))."""
    m = max(abs(t.coef) for t in H.terms if t.support)
    return H * (1.0 / m)


def ramp_init(p: int, scale: float = 1.0) -> np.ndarray:
    """Linear-ramp (TQA-style) start (Sack & Serbyn 2021), gamma multiplied by `scale`."""
    dt = 0.75
    gam = np.array([(k + 0.5) / p * dt for k in range(p)]) * scale
    bet = np.array([(1 - (k + 0.5) / p) * dt for k in range(p)])
    return np.concatenate([gam, bet])


def sample(backend, H: Hamiltonian, x, p, warm=None, shots=2000) -> dict[str, int]:
    circ = qaoa_circuit(H, x[:p], x[p:], warm).measure_all()
    return backend.run(circ, shots=shots).counts
