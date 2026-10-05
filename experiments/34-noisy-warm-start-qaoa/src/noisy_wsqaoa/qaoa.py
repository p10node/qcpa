"""QAOA circuit construction on the qcore IR + warm-start variant (Egger, Marecek, Woerner, Quantum 5, 479 (2021)).
Copied from experiments/01-qaoa-maxcut-scaling/src/qaoa_maxcut/qaoa.py (cost_layer, qaoa_circuit, energy_fn, optimize,
transfer_init); added: the warm start's product state on its own and a noisy-objective optimiser hook."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

from qcore import Circuit, Hamiltonian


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
    warm: optional c in [0,1]^n -> warm-start init state prod_i RY(theta_i)|0>, theta_i = 2 arcsin sqrt(c_i),
    and the rotated mixer RY(theta_i) RZ(2 beta) RY(-theta_i), whose ground state is that product state."""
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


def product_state_circuit(warm: np.ndarray) -> Circuit:
    """The warm start alone: the WS-QAOA initial state with no QAOA layer (n single-qubit RY gates)."""
    c = Circuit(len(warm), name="warm_product")
    for q, th in enumerate(2 * np.arcsin(np.sqrt(np.asarray(warm, float)))):
        c.ry(float(th), q)
    return c


def energy_fn(backend, H: Hamiltonian, p: int, warm=None, shots: int | None = None, H_circ: Hamiltonian | None = None):
    """Expectation of H for angles x = (gammas, betas). H_circ (default H) is the Hamiltonian used in the cost layer
    (a rescaled copy for the assignment QUBO, so that the linear-ramp init has a sensible angle scale)."""
    Hc = H if H_circ is None else H_circ

    def f(x):
        x = np.asarray(x, float)
        circ = qaoa_circuit(Hc, x[:p], x[p:], warm)
        return backend.expval(circ, H, shots=shots)
    return f


def optimize_fn(f, x0, maxiter: int = 100):
    """COBYLA (scipy counts function evaluations in maxiter), rhobeg 0.3 as in exp01."""
    hist = []

    def g(x):
        v = f(x); hist.append(v); return v
    r = minimize(g, np.asarray(x0, float), method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return r.x, float(r.fun), len(hist), hist


def optimize(backend, H: Hamiltonian, p: int, x0, warm=None, maxiter: int = 100, shots=None, H_circ=None):
    return optimize_fn(energy_fn(backend, H, p, warm, shots, H_circ), x0, maxiter)


def transfer_init(p: int) -> np.ndarray:
    """Linear-ramp (TQA-style) initial angles; good universal start (Sack & Serbyn 2021)."""
    dt = 0.75
    gam = np.array([(k + 0.5) / p * dt for k in range(p)])
    bet = np.array([(1 - (k + 0.5) / p) * dt for k in range(p)])
    return np.concatenate([gam, bet])
