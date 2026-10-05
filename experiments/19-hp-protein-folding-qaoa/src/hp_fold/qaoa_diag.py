"""QAOA for an arbitrary *diagonal* cost given as its full 2^n diagonal (statevector in, statevector out).

Why not `qaoa.py` (copied from experiment 01)?  The HP objectives of this experiment are
high-order pseudo-Boolean functions of the turn bits (a bead position is a running sum of
turn bits, and a contact is a non-linear predicate on two such sums), so their Pauli
expansion contains up to n-local Z terms.  `qaoa.py:cost_layer` only emits `rz`/`rzz`, i.e.
<= 2-local diagonal terms, and raises otherwise.  Rather than compiling an exponentially
large Pauli sum, we apply the cost unitary directly as an elementwise phase on the
statevector:

    U_C(gamma) |x> = exp(-i gamma E(x)) |x>          (E = the objective being minimised)
    U_B(beta)      = prod_q RX(2 beta)_q             (standard transverse-field mixer)
    |psi(gamma, beta)> = U_B(beta_p) U_C(gamma_p) ... U_B(beta_1) U_C(gamma_1) |+>^n

Conventions: big-endian statevector (qubit 0 = most significant bit), matching qcore.
NOTE the sign convention differs from `qaoa.py`, which implements exp(-i gamma C) with
C = -H; here the phase is exp(-i gamma E) with E the *minimised* objective, i.e. the
equivalent of qaoa.py's gamma with H = E.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def initial_state(n: int) -> np.ndarray:
    """|+>^n as a big-endian statevector."""
    return np.full(1 << n, 2.0 ** (-n / 2), dtype=complex)


def apply_cost(psi: np.ndarray, E: np.ndarray, gamma: float) -> np.ndarray:
    """exp(-i gamma E) as an elementwise phase. psi may carry leading batch axes."""
    return psi * np.exp(-1j * gamma * E)


def apply_mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    """prod_q RX(2 beta)_q. psi shape (..., 2^n); qubit 0 is the most significant index bit."""
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    t = np.array(psi, dtype=complex, copy=True).reshape(-1, 1 << n)
    B = t.shape[0]
    for q in range(n):
        t = t.reshape(B, 1 << q, 2, 1 << (n - q - 1))
        a = t[:, :, 0, :].copy()
        b = t[:, :, 1, :].copy()
        t[:, :, 0, :] = c * a + s * b
        t[:, :, 1, :] = s * a + c * b
        t = t.reshape(B, 1 << n)
    return t.reshape(psi.shape)


def qaoa_state(E: np.ndarray, n: int, gammas, betas) -> np.ndarray:
    psi = initial_state(n)
    for g, b in zip(gammas, betas):
        psi = apply_mixer(apply_cost(psi, E, g), b, n)
    return psi


def expectation(psi: np.ndarray, E: np.ndarray) -> float:
    return float(np.dot(np.abs(psi) ** 2, E))


def energy_fn(E: np.ndarray, n: int, p: int):
    def f(x):
        x = np.asarray(x, float)
        return expectation(qaoa_state(E, n, x[:p], x[p:]), E)
    return f


def linear_ramp_init(p: int, scale: float = 0.75) -> np.ndarray:
    """TQA-style linear ramp (Sack & Serbyn arXiv:2101.05742), as in experiment 01."""
    gam = np.array([(k + 0.5) / p * scale for k in range(p)])
    bet = np.array([(1 - (k + 0.5) / p) * scale for k in range(p)])
    return np.concatenate([gam, bet])


def optimize(E: np.ndarray, n: int, p: int, x0=None, maxiter: int = 100):
    f = energy_fn(E, n, p)
    hist: list[float] = []

    def g(x):
        v = f(x)
        hist.append(v)
        return v
    x0 = linear_ramp_init(p) if x0 is None else np.asarray(x0, float)
    r = minimize(g, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return np.asarray(r.x, float), float(r.fun), len(hist)


def grid_p1(E: np.ndarray, n: int, n_grid: int = 50, feasible=None, optimal=None,
            E_contacts=None, gmax: float = 2 * np.pi, bmax: float = np.pi):
    """<E> (and, if masks are given, P(feasible)/P(optimal)/<E_HP | feasible>) on an
    n_grid x n_grid (gamma, beta) grid at p = 1. Batched over gamma, one pass per beta.

    E is integer-valued for integer penalty weights, so gamma has period 2*pi; the RX mixer
    gives beta period pi (beta -> beta + pi is a global phase times Z^(x)n on |psi|^2).
    """
    gammas = np.linspace(0.0, gmax, n_grid, endpoint=False)
    betas = np.linspace(0.0, bmax, n_grid, endpoint=False)
    psi0 = initial_state(n)
    phased = psi0[None, :] * np.exp(-1j * gammas[:, None] * E[None, :])      # (G, 2^n)
    Z = np.empty((n_grid, n_grid))
    PF = np.empty((n_grid, n_grid)) if feasible is not None else None
    PO = np.empty((n_grid, n_grid)) if optimal is not None else None
    MF = np.empty((n_grid, n_grid)) if E_contacts is not None else None
    for j, b in enumerate(betas):
        pr = np.abs(apply_mixer(phased, float(b), n)) ** 2                   # (G, 2^n)
        Z[:, j] = pr @ E
        if PF is not None:
            PF[:, j] = pr[:, feasible].sum(axis=1)
        if PO is not None:
            PO[:, j] = pr[:, optimal].sum(axis=1)
        if MF is not None:
            num = pr[:, feasible] @ E_contacts[feasible]
            MF[:, j] = num / np.maximum(pr[:, feasible].sum(axis=1), 1e-300)
    return {"gammas": gammas, "betas": betas, "Z": Z, "PF": PF, "PO": PO, "MF": MF}


def sample_metrics(probs: np.ndarray, feasible: np.ndarray, optimal: np.ndarray,
                   E_contacts: np.ndarray, E_min: float) -> dict:
    """Exact (infinite-shot) outcome statistics of a QAOA state.

    E_contacts = -contacts_all, i.e. the true HP energy evaluated on every bitstring
    (only used where `feasible`).
    """
    pf = float(probs[feasible].sum())
    po = float(probs[optimal].sum())
    if pf > 0:
        mean_feas = float((probs[feasible] * E_contacts[feasible]).sum() / pf)
    else:
        mean_feas = float("nan")
    ratio = 1.0 if E_min == 0 else (mean_feas / E_min if pf > 0 else 0.0)
    return {"p_feasible": pf, "p_optimal": po, "mean_energy_feasible": mean_feas,
            "approx_ratio_feasible": ratio,
            "p_optimal_given_feasible": (po / pf if pf > 0 else 0.0)}
