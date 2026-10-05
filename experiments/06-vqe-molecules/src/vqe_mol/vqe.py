"""VQE loop: energy functional, parameter-shift gradients, optimisers, diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from qcore import Backend, Hamiltonian
from qcore.optim import adam, cobyla, lbfgs
from qcore.stats import bootstrap_ci

from .ansatz import Ansatz, hardware_efficient


# ------------------------------------------------------------------ energy
class EnergyFn:
    """E(theta) = <psi(theta)|H|psi(theta)>.

    Counts evaluations and remembers the lowest energy seen together with the
    parameters that produced it, so a reported energy and its theta always
    belong to the same circuit (COBYLA and Adam are not monotone, and their
    final iterate is often worse than their best one).
    """

    def __init__(self, backend: Backend, H: Hamiltonian, ansatz: Ansatz, shots: int | None = None):
        self.backend, self.H, self.ansatz, self.shots = backend, H, ansatz, shots
        self.nfev = 0
        self.best_f = float("inf")
        self.best_x: np.ndarray | None = None

    def __call__(self, theta) -> float:
        value = self.probe(theta)
        if value < self.best_f:
            self.best_f = value
            self.best_x = np.array(theta, dtype=float, copy=True)
        return value

    def probe(self, theta) -> float:
        """Evaluate and count, but do not treat the point as a candidate solution.

        Used for gradient shifts: those points are far off the optimiser's
        trajectory and crediting the run with the best of them would be a free
        lunch no real optimiser gets.
        """
        self.nfev += 1
        return float(self.backend.expval(self.ansatz(theta), self.H, shots=self.shots))

    def reset(self) -> "EnergyFn":
        self.nfev = 0
        self.best_f, self.best_x = float("inf"), None
        return self


def energy_fn(backend: Backend, H: Hamiltonian, ansatz: Ansatz, shots: int | None = None) -> EnergyFn:
    return EnergyFn(backend, H, ansatz, shots)


# --------------------------------------------------- generalised parameter shift
def shift_rule_points(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Shifts and coefficients of the 2R-term rule for R equidistant frequencies.

    Wierichs, Izaac, Wang, Lin, Quantum 6, 677 (2022), arXiv:2107.12390, Eq. (20):
        f'(0) = sum_{mu=1}^{2R} (-1)^{mu-1} f(x_mu) / (4 R sin^2(x_mu / 2)),
        x_mu = (2 mu - 1) pi / (2 R).
    R = 1 reduces to the familiar [f(pi/2) - f(-pi/2)] / 2.
    """
    R = int(order)
    mu = np.arange(1, 2 * R + 1)
    x = (2 * mu - 1) * np.pi / (2 * R)
    y = (-1.0) ** (mu - 1) / (4 * R * np.sin(x / 2) ** 2)
    return x, y


def parameter_shift_grad(f: Callable[[np.ndarray], float], orders) -> Callable[[np.ndarray], np.ndarray]:
    """Exact analytic gradient of an ansatz whose parameter i has `orders[i]` frequencies."""
    orders = np.asarray(orders, dtype=int)
    rules = {o: shift_rule_points(o) for o in set(orders.tolist())}
    f = getattr(f, "probe", f)          # shifted points are probes, not candidate solutions

    def grad(theta) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        out = np.zeros_like(theta)
        for i in range(theta.size):
            x, y = rules[int(orders[i])]
            acc = 0.0
            for shift, coef in zip(x, y):
                shifted = theta.copy()
                shifted[i] += shift
                acc += coef * f(shifted)
            out[i] = acc
        return out

    return grad


# ------------------------------------------------------------------- optimisers
@dataclass
class VQERun:
    optimizer: str
    init: str
    energy: float
    theta: np.ndarray
    nfev: int
    history: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        return {"optimizer": self.optimizer, "init": self.init, "energy": self.energy,
                "nfev": self.nfev, "history": [float(v) for v in self.history]}


def _result(name: str, init_name: str, f: EnergyFn, history) -> VQERun:
    """Package a run: the reported energy is the best *visited* point, with its theta."""
    return VQERun(name, init_name, f.best_f, f.best_x, f.nfev, _running_min(history))


def run_cobyla(backend: Backend, H: Hamiltonian, ansatz: Ansatz, x0: np.ndarray,
               init_name: str = "zero", maxiter: int = 400, rhobeg: float = 0.5) -> VQERun:
    f = energy_fn(backend, H, ansatz)
    res = cobyla(f, x0, maxiter=maxiter, rhobeg=rhobeg)
    return _result("cobyla", init_name, f, res.history)


def run_adam(backend: Backend, H: Hamiltonian, ansatz: Ansatz, x0: np.ndarray,
             init_name: str = "zero", maxiter: int = 120, lr: float = 0.1) -> VQERun:
    """Parameter-shift gradient + Adam.  Gradient evaluations are counted in nfev."""
    f = energy_fn(backend, H, ansatz)
    grad = parameter_shift_grad(f, ansatz.shift_orders)
    f(x0)                                   # evaluate the initial point as well
    res = adam(f, grad, x0, lr=lr, maxiter=maxiter)
    return _result("adam+pshift", init_name, f, res.history)


def run_lbfgs(backend: Backend, H: Hamiltonian, ansatz: Ansatz, x0: np.ndarray,
              init_name: str = "zero", maxiter: int = 200) -> VQERun:
    """Quasi-Newton on the exact parameter-shift gradient.

    Used as a *trainability probe*: if L-BFGS reaches an energy that COBYLA and
    Adam miss, the ansatz was expressive enough and the gap is optimisation, not
    representability.
    """
    f = energy_fn(backend, H, ansatz)
    grad = parameter_shift_grad(f, ansatz.shift_orders)
    res = lbfgs(f, x0, grad=grad, maxiter=maxiter)
    return _result("lbfgs+pshift", init_name, f, res.history)


def _running_min(history) -> list[float]:
    out, best = [], float("inf")
    for v in history:
        best = min(best, float(v))
        out.append(best)
    return out


# ------------------------------------------------------------- barren plateaus
def barren_plateau_variance(n_qubits: int, layers: int, backend: Backend, H: Hamiltonian,
                            n_samples: int = 100, seed: int = 0, index: int = 0) -> dict:
    """Var over random theta of dE/dtheta_k for a hardware-efficient ansatz.

    McClean et al., Nat. Commun. 9, 4812 (2018), arXiv:1803.11173: for a random
    initialisation of a sufficiently deep hardware-efficient circuit the gradient
    of any single parameter concentrates around zero with a variance that decays
    exponentially in the qubit count.  theta_k is sampled uniformly from
    [-pi, pi]^P and the derivative is the exact two-term parameter shift.
    """
    ansatz = hardware_efficient(n_qubits, layers, n_electrons=0)
    f = energy_fn(backend, H, ansatz)
    x, y = shift_rule_points(1)
    rng = np.random.default_rng(seed)
    grads = []
    for _ in range(n_samples):
        theta = rng.uniform(-np.pi, np.pi, size=ansatz.n_params)
        acc = 0.0
        for shift, coef in zip(x, y):
            shifted = theta.copy()
            shifted[index] += shift
            acc += coef * f(shifted)
        grads.append(acc)
    g = np.asarray(grads)
    _, lo, hi = bootstrap_ci(g, stat=np.var, n_boot=1000, seed=seed)
    return {"n_qubits": n_qubits, "layers": layers, "n_params": ansatz.n_params,
            "param_index": index, "n_samples": n_samples, "nfev": f.nfev,
            "depth": ansatz(np.zeros(ansatz.n_params)).depth,
            "var": float(np.var(g)), "var_ci_lo": float(lo), "var_ci_hi": float(hi),
            "mean": float(np.mean(g)), "absmax": float(np.max(np.abs(g)))}


def zz_hamiltonian(n_qubits: int) -> Hamiltonian:
    """H = Z_0 Z_1, the local observable used by McClean et al."""
    paulis = ["I"] * n_qubits
    paulis[0] = paulis[1] = "Z"
    return Hamiltonian([(1.0, "".join(paulis))], n_qubits)


def global_z_hamiltonian(n_qubits: int) -> Hamiltonian:
    """H = Z_0 Z_1 ... Z_{n-1}: a *global* observable (Cerezo et al., arXiv:2001.00550)."""
    return Hamiltonian([(1.0, "Z" * n_qubits)], n_qubits)


def random_two_local_hamiltonian(n_qubits: int, seed: int = 0) -> Hamiltonian:
    """Random 2-local Ising-type observable: sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j.

    Coefficients are N(0, 1) and the whole operator is normalised to unit
    Frobenius weight (sum of squared coefficients = 1) so that variances are
    comparable across n.
    """
    rng = np.random.default_rng(seed)
    terms: list[tuple[float, str]] = []
    for i in range(n_qubits):
        s = ["I"] * n_qubits
        s[i] = "Z"
        terms.append((float(rng.normal()), "".join(s)))
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            s = ["I"] * n_qubits
            s[i] = s[j] = "Z"
            terms.append((float(rng.normal()), "".join(s)))
    norm = np.sqrt(sum(c * c for c, _ in terms))
    return Hamiltonian([(c / norm, p) for c, p in terms], n_qubits)


def barren_plateau_observables(n_qubits: int, seed: int = 0) -> dict[str, Hamiltonian]:
    return {"local_ZZ": zz_hamiltonian(n_qubits),
            "random_2local": random_two_local_hamiltonian(n_qubits, seed),
            "global_Z": global_z_hamiltonian(n_qubits)}


# ---------------------------------------------------------------- shot noise
def shot_noise_check(backend: Backend, H: Hamiltonian, ansatz: Ansatz, theta: np.ndarray,
                     shot_counts=(1000, 10000), repeats: int = 20) -> dict:
    """Re-evaluate a converged energy with a finite shot budget.

    `Backend.expval(..., shots=k)` rotates each qubit-wise-commuting group into
    the Z basis and samples it, so `k` shots are spent *per group*.
    """
    exact = float(backend.expval(ansatz(theta), H))
    n_groups = len(H.group_commuting())
    out = {"exact": exact, "n_groups": n_groups, "repeats": repeats, "shots": {}}
    for shots in shot_counts:
        samples = np.array([backend.expval(ansatz(theta), H, shots=shots) for _ in range(repeats)])
        out["shots"][str(shots)] = {
            "mean": float(samples.mean()), "std": float(samples.std(ddof=1)),
            "bias_mHa": float((samples.mean() - exact) * 1000.0),
            "rmse_mHa": float(np.sqrt(np.mean((samples - exact) ** 2)) * 1000.0),
            "total_shots": int(shots * n_groups),
        }
    return out
