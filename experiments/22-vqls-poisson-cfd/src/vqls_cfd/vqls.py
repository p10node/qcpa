"""Variational quantum linear solver (Bravo-Prieto et al., arXiv:1909.05820) for A x = b.

Ansatz: hardware-efficient RY + CZ ring, depth L, P = n (L + 1) parameters, all real-amplitude.
Cost functions: the global C_G = 1 - |<b|A|psi>|^2 / <psi|A^dag A|psi> and the local C_L built
from the one-body projectors of Bravo-Prieto et al. section III.  Both are evaluated exactly
from the statevector by default and can be re-evaluated with a faithful shot simulation of the
Hadamard-test estimator set.

The ansatz statevector is produced by a small numpy kernel (`ansatz_state`); `ansatz_circuit`
builds the same circuit in the qcore IR, and the test suite asserts that
``qcore.get_backend(...).statevector(ansatz_circuit(...)) == ansatz_state(...)`` to 1e-12.
The kernel exists only because the time loop needs O(10^5) evaluations of a 4-6 qubit circuit
and rebuilding gate matrices per call dominates that budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .poisson import pauli_matrix


# --------------------------------------------------------------------------- ansatz
def n_params(n_qubits: int, depth: int) -> int:
    return n_qubits * (depth + 1)


def _cz_ring_pairs(n: int) -> list[tuple[int, int]]:
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    return [(q, (q + 1) % n) for q in range(n)]


def _cz_sign(n: int) -> np.ndarray:
    idx = np.arange(2 ** n)
    bits = [(idx >> (n - 1 - q)) & 1 for q in range(n)]      # big-endian: qubit 0 is the MSB
    s = np.ones(2 ** n)
    for a, b in _cz_ring_pairs(n):
        s *= np.where(bits[a] & bits[b], -1.0, 1.0)
    return s


_CZ_CACHE: dict[int, np.ndarray] = {}


def ansatz_state_batch(thetas: np.ndarray, n: int, depth: int) -> np.ndarray:
    """Evaluate a *batch* of parameter vectors at once: thetas (B, P) -> states (B, 2**n).

    Batching matters: a parameter-shift gradient needs 2P + 1 statevectors and every one of
    them runs the same gate sequence with different angles, so the whole gradient costs one
    pass of P broadcast numpy operations instead of (2P + 1) P scalar ones.
    """
    thetas = np.atleast_2d(np.asarray(thetas, float))
    B = thetas.shape[0]
    half = thetas.reshape(B, depth + 1, n) / 2.0
    C, S = np.cos(half), np.sin(half)
    if n not in _CZ_CACHE:
        _CZ_CACHE[n] = _cz_sign(n)
    sign = _CZ_CACHE[n]
    psi = np.zeros((B, 2 ** n))
    psi[:, 0] = 1.0
    for layer in range(depth + 1):
        for q in range(n):
            st = 1 << (n - 1 - q)
            v = psi.reshape(B, -1, 2, st)
            a = v[:, :, 0, :].copy()
            b = v[:, :, 1, :].copy()
            c = C[:, layer, q].reshape(B, 1, 1)
            s = S[:, layer, q].reshape(B, 1, 1)
            v[:, :, 0, :] = c * a - s * b
            v[:, :, 1, :] = s * a + c * b
        if layer < depth:
            psi *= sign
    return psi


def ansatz_state(theta: np.ndarray, n: int, depth: int) -> np.ndarray:
    """|psi(theta)> = [RY layer, CZ ring]^depth, RY layer.  Real amplitudes, big-endian."""
    return ansatz_state_batch(np.asarray(theta, float)[None, :], n, depth)[0]


def ansatz_circuit(theta: np.ndarray, n: int, depth: int):
    """The same ansatz in the qcore IR (used for depth / gate counts and for the equality test)."""
    from qcore import Circuit
    theta = np.asarray(theta, float).reshape(depth + 1, n)
    c = Circuit(n, name=f"hea_ry_cz_L{depth}")
    for layer in range(depth + 1):
        for q in range(n):
            c.ry(float(theta[layer, q]), q)
        if layer < depth:
            for a, b in _cz_ring_pairs(n):
                c.cz(a, b)
    return c


def ansatz_stats(n: int, depth: int) -> dict:
    c = ansatz_circuit(np.zeros(n_params(n, depth)), n, depth)
    return {"n_params": n_params(n, depth), "depth": c.depth,
            "two_qubit_gates": c.n_two_qubit_gates, "gates": len(c)}


# --------------------------------------------------------------------------- state preparation of |b>
def householder_prepare(b: np.ndarray) -> np.ndarray:
    """Real orthogonal U with U|0> = b/||b||  (U = U^dag, a single Householder reflection).

    This is the *assumed oracle*: we load the right-hand side by dense linear algebra in the
    simulator and do not count its gate cost.  An exact amplitude-loading circuit for an
    arbitrary real 2**n-vector needs Theta(2**n) CNOTs (Moettoenen et al., quant-ph/0407010;
    Shende et al., quant-ph/0406176), which is the loading caveat of Aaronson (2015).
    """
    b = np.asarray(b, float)
    bh = b / np.linalg.norm(b)
    e0 = np.zeros_like(bh)
    e0[0] = 1.0
    v = e0 - bh
    nv = np.linalg.norm(v)
    if nv < 1e-14:
        return np.eye(len(b))
    v = v / nv
    return np.eye(len(b)) - 2.0 * np.outer(v, v)


# --------------------------------------------------------------------------- the VQLS problem
@dataclass
class VQLSProblem:
    """A x = b with A given both densely (for exact evaluation) and as an LCU of Pauli strings."""
    A: np.ndarray
    b: np.ndarray
    lcu: list                      # [(coef, pauli_string), ...]
    n_qubits: int
    U_b: np.ndarray = field(init=False)
    O_den: np.ndarray = field(init=False)
    O_glob: np.ndarray = field(init=False)
    O_loc: np.ndarray = field(init=False)

    def __post_init__(self):
        self.A = np.asarray(self.A, float)
        self.b = np.asarray(self.b, float)
        self.bhat = self.b / np.linalg.norm(self.b)
        self.U_b = householder_prepare(self.b)
        self.O_den = self.A.T @ self.A
        self.O_glob = self.A.T @ (np.eye(len(self.b)) - np.outer(self.bhat, self.bhat)) @ self.A
        n = self.n_qubits
        idx = np.arange(2 ** n)
        popc = np.zeros(2 ** n)
        for q in range(n):
            popc += (idx >> (n - 1 - q)) & 1
        # 1 - (1/n) sum_j |0_j><0_j| (x) I  is diagonal with entries popcount / n
        W = self.U_b * (popc / n)                       # U_b @ diag(popc/n)
        self.O_loc = self.A.T @ W @ self.U_b.T @ self.A

    # -------------------------------------------------- exact costs
    def costs(self, psi: np.ndarray) -> tuple[float, float, float]:
        """(C_global, C_local, denominator <psi|A^dag A|psi>) for a normalised psi."""
        den = float(psi @ (self.O_den @ psi))
        if den < 1e-14:
            return 1.0, 1.0, den
        # O_glob and O_loc are positive semi-definite, so both ratios are >= 0; a negative value
        # is pure round-off near a perfect solve and is clamped to 0.
        cg = max(0.0, float(psi @ (self.O_glob @ psi)) / den)
        cl = max(0.0, float(psi @ (self.O_loc @ psi)) / den)
        return cg, cl, den

    def cost(self, theta: np.ndarray, depth: int, kind: str = "local") -> float:
        psi = ansatz_state(theta, self.n_qubits, depth)
        cg, cl, _ = self.costs(psi)
        return cl if kind == "local" else cg

    # -------------------------------------------------- parameter-shift gradient
    def grad(self, theta: np.ndarray, depth: int, kind: str = "local") -> tuple[np.ndarray, float]:
        """Exact gradient of the *ratio* cost by the two-term parameter-shift rule + quotient rule.

        C = Chat / D with Chat = <psi|O|psi> and D = <psi|A^dag A|psi>; every theta_k is the
        angle of a single RY, so dChat/dtheta_k = (Chat(theta_k + pi/2) - Chat(theta_k - pi/2))/2
        and likewise for D.  Costs 2P + 1 statevector evaluations (one batched pass), and
        returns (grad, C).
        """
        O = self.O_loc if kind == "local" else self.O_glob
        theta = np.asarray(theta, float)
        P = len(theta)
        batch = np.repeat(theta[None, :], 2 * P + 1, axis=0)
        sh = np.pi / 2
        for k in range(P):
            batch[2 * k + 1, k] += sh
            batch[2 * k + 2, k] -= sh
        Psi = ansatz_state_batch(batch, self.n_qubits, depth)
        num = ((Psi @ O) * Psi).sum(1)
        den = ((Psi @ self.O_den) * Psi).sum(1)
        num0, den0 = float(num[0]), float(den[0])
        dnum = 0.5 * (num[1::2] - num[2::2])
        dden = 0.5 * (den[1::2] - den[2::2])
        g = (dnum * den0 - num0 * dden) / (den0 ** 2)
        return g, num0 / den0

    # -------------------------------------------------- solution extraction
    def recover(self, psi: np.ndarray) -> tuple[np.ndarray, float]:
        """x = alpha |psi>, alpha = argmin ||A(alpha psi) - b|| = <A psi, b> / ||A psi||^2.

        Both ingredients (<b|A|psi> and <psi|A^dag A|psi>) are already estimated by the cost's
        Hadamard tests; ||b|| itself is classical.  Returns (x, alpha).
        """
        Ap = self.A @ psi
        den = float(Ap @ Ap)
        alpha = float(Ap @ self.b) / den if den > 1e-14 else 0.0
        return alpha * psi, alpha


# --------------------------------------------------------------------------- shot-based estimator
class ShotCost:
    """Faithful shot simulation of the Hadamard-test estimators of Bravo-Prieto et al.

    We do not build the ancilla circuit: for every test the exact expectation is computed from
    the statevector and the ancilla outcome is drawn from its exact Bernoulli distribution, so
    the estimator has precisely the distribution the circuit would produce.  Counts of the tests
    actually consumed are reported (`n_tests`).
    """

    def __init__(self, problem: VQLSProblem, depth: int, shots: int, rng: np.random.Generator):
        self.p, self.depth, self.shots, self.rng = problem, depth, shots, rng
        n = problem.n_qubits
        self.c = np.array([c for c, _ in problem.lcu])
        self.Al = []
        for _, st in problem.lcu:
            M = pauli_matrix(st)
            # A is real symmetric, so every Pauli string in its LCU has an even number of Ys
            # and is itself a real symmetric orthogonal matrix.
            assert np.abs(M.imag).max() < 1e-12, f"unexpected imaginary Pauli term {st}"
            self.Al.append(M.real.astype(float))
        self.Zj = []
        idx = np.arange(2 ** n)
        for q in range(n):
            self.Zj.append(1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1))     # diagonal of Z_q
        self.n_tests = 0
        self.n_shots_used = 0
        L = len(self.c)
        self.tests_per_global = 2 * L * L
        self.tests_per_local = (n + 1) * L * L

    def _sample(self, vals: np.ndarray) -> np.ndarray:
        """Hadamard test: P(ancilla = 0) = (1 + Re<.>)/2, estimate = 2 k / shots - 1."""
        p0 = np.clip((1.0 + vals) / 2.0, 0.0, 1.0)
        k = self.rng.binomial(self.shots, p0)
        self.n_tests += int(np.size(vals))
        self.n_shots_used += int(np.size(vals)) * self.shots
        return 2.0 * k / self.shots - 1.0

    def __call__(self, theta: np.ndarray, kind: str = "local") -> float:
        p, n = self.p, self.p.n_qubits
        psi = ansatz_state(theta, n, self.depth)
        Apsi = [A @ psi for A in self.Al]
        L = len(self.c)
        beta = np.array([[float(Apsi[i] @ Apsi[j]) for j in range(L)] for i in range(L)])
        beta_hat = self._sample(beta)
        cc = np.outer(self.c, self.c)
        den = float((cc * beta_hat).sum())
        if kind == "global":
            w = np.array([float(p.bhat @ a) for a in Apsi])            # <b|A_l|psi>
            gam_hat = self._sample(np.clip(np.outer(w, w), -1, 1))
            num = den - float((cc * gam_hat).sum())
        else:
            Upsi = [p.U_b.T @ a for a in Apsi]                          # U^dag A_l |psi>
            acc = np.zeros((L, L))
            for z in self.Zj:
                d = np.array([[float(Upsi[i] @ (z * Upsi[j])) for j in range(L)] for i in range(L)])
                acc += self._sample(np.clip(d, -1, 1))
            num = 0.5 * den - float((cc * acc).sum()) / (2 * n)
        if abs(den) < 1e-9:
            return 1.0
        return float(num / den)


# --------------------------------------------------------------------------- optimisers
@dataclass
class SolveResult:
    theta: np.ndarray
    cost: float
    history: list
    circuit_evals: int      # ansatz state preparations (the quantity a Hadamard-test budget multiplies)
    cost_evals: int         # values of C(theta) the optimiser consumed
    x: np.ndarray
    residual: float
    sol_err: float
    dir_err: float
    alpha: float
    null_weight: float      # |<uniform|psi>|^2: how much of the state is the Laplacian's nullspace
    converged: bool

    @property
    def nfev(self) -> int:
        return self.circuit_evals


def _finish(problem: VQLSProblem, theta, depth, kind, history, nfev, x_ref, tol, cost_evals=None):
    psi = ansatz_state(theta, problem.n_qubits, depth)
    cg, cl, _ = problem.costs(psi)
    c = cl if kind == "local" else cg
    x, alpha = problem.recover(psi)
    res = float(np.linalg.norm(problem.A @ x - problem.b) / np.linalg.norm(problem.b))
    xr = x_ref - x_ref.mean()
    nr = np.linalg.norm(xr)
    xm = x - x.mean()
    sol_err = float(np.linalg.norm(xm - xr) / nr) if nr > 0 else 0.0
    pm = psi - psi.mean()
    npm = np.linalg.norm(pm)
    cos = abs(float(pm @ xr) / (npm * nr)) if npm > 0 and nr > 0 else 0.0
    dir_err = float(np.sqrt(max(0.0, 1.0 - cos ** 2)))
    d = len(psi)
    null_w = float((psi.sum() / np.sqrt(d)) ** 2)
    return SolveResult(theta, c, history, nfev, cost_evals if cost_evals is not None else len(history),
                       x, res, sol_err, dir_err, alpha, null_w, c <= tol)


def solve_adam(problem: VQLSProblem, depth: int, theta0, x_ref, kind: str = "local",
               lr: float = 0.25, maxiter: int = 200, tol: float = 1e-4) -> SolveResult:
    theta = np.asarray(theta0, float).copy()
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist, nfev = [], 0
    P = len(theta)
    for t in range(1, maxiter + 1):
        g, c = problem.grad(theta, depth, kind)
        nfev += 2 * P + 1
        hist.append(float(c))
        if c <= tol:
            break
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        theta = theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return _finish(problem, theta, depth, kind, hist, nfev, x_ref, tol)


def solve_cobyla(problem: VQLSProblem, depth: int, theta0, x_ref, kind: str = "local",
                 maxiter: int = 400, tol: float = 1e-4, cost_fn=None) -> SolveResult:
    """Derivative-free arm.  One cost value = one ansatz preparation."""
    from qcore.optim import cobyla
    f = cost_fn if cost_fn is not None else (lambda th: problem.cost(th, depth, kind))
    r = cobyla(f, np.asarray(theta0, float), maxiter=maxiter, rhobeg=0.4, tol=1e-10)
    return _finish(problem, r.x, depth, kind, r.history, len(r.history), x_ref, tol,
                   cost_evals=len(r.history))


def solve_lbfgs(problem: VQLSProblem, depth: int, theta0, x_ref, kind: str = "local",
                maxiter: int = 400, tol: float = 1e-4) -> SolveResult:
    """Trainability probe: quasi-Newton on the *exact* parameter-shift gradient.

    If L-BFGS reaches a cost that Adam and COBYLA miss from the same starting points, the
    solution was inside the ansatz manifold and the gap was optimisation, not representability
    (the separation used in experiment 06).
    """
    from scipy.optimize import minimize
    theta0 = np.asarray(theta0, float)
    P = len(theta0)
    hist: list[float] = []
    acc = {"circ": 0}

    def fg(th):
        g, c = problem.grad(th, depth, kind)
        hist.append(float(c))
        acc["circ"] += 2 * P + 1
        return float(c), g

    r = minimize(fg, theta0, jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "ftol": 1e-18, "gtol": 1e-14})
    return _finish(problem, r.x, depth, kind, hist, acc["circ"], x_ref, tol, cost_evals=len(hist))


# --------------------------------------------------------------------------- landscape diagnostics
def landscape_stats(problem: VQLSProblem, depth: int, theta_opt: np.ndarray, kind: str,
                    rng: np.random.Generator, n_random: int = 20, sigma: float = 0.1) -> dict:
    """Hessian-free conditioning proxies: gradient norm at the optimum vs at random points, and
    the variance of the cost under small random perturbations of theta*."""
    n = problem.n_qubits
    g_opt, c_opt = problem.grad(theta_opt, depth, kind)
    gr = []
    for _ in range(n_random):
        th = rng.uniform(-np.pi, np.pi, size=len(theta_opt))
        gr.append(float(np.linalg.norm(problem.grad(th, depth, kind)[0])))
    pert = [problem.cost(theta_opt + rng.normal(0, sigma, len(theta_opt)), depth, kind)
            for _ in range(n_random)]
    gn_opt, gn_rand = float(np.linalg.norm(g_opt)), float(np.mean(gr))
    return {"grad_norm_opt": gn_opt, "grad_norm_random_mean": gn_rand,
            "grad_norm_ratio_opt_over_random": gn_opt / gn_rand if gn_rand > 0 else np.nan,
            "cost_var_under_perturbation": float(np.var(pert)),
            "cost_mean_under_perturbation": float(np.mean(pert)), "cost_opt": float(c_opt)}


def gradient_variance(problem: VQLSProblem, depth: int, kind: str, rng: np.random.Generator,
                      n_draw: int = 60) -> dict:
    """Barren-plateau probe: Var over uniform theta of dC/dtheta_0 (the first parameter)."""
    P = n_params(problem.n_qubits, depth)
    O = problem.O_loc if kind == "local" else problem.O_glob
    th = rng.uniform(-np.pi, np.pi, size=(n_draw, P))
    batch = np.concatenate([th, th.copy(), th.copy()])
    batch[n_draw:2 * n_draw, 0] += np.pi / 2
    batch[2 * n_draw:, 0] -= np.pi / 2
    Psi = ansatz_state_batch(batch, problem.n_qubits, depth)
    num = ((Psi @ O) * Psi).sum(1)
    den = ((Psi @ problem.O_den) * Psi).sum(1)
    n0, d0 = num[:n_draw], den[:n_draw]
    dnum = 0.5 * (num[n_draw:2 * n_draw] - num[2 * n_draw:])
    dden = 0.5 * (den[n_draw:2 * n_draw] - den[2 * n_draw:])
    vals = (dnum * d0 - n0 * dden) / d0 ** 2
    return {"var": float(np.var(vals)), "mean_abs": float(np.mean(np.abs(vals))), "n_draw": n_draw}
