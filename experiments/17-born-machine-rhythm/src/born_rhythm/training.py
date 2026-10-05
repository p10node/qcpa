"""PennyLane-based training of QCBM / IQP Born machines by exact MMD^2 minimisation.

This module is the *one place* in the experiment that talks to a framework
(PennyLane) directly rather than going through ``qcore.get_backend``:
qcore's ``Backend`` protocol exposes sampling and expectation values but has
no autodiff hook, and the Liu & Wang exact-probability MMD loss needs the
gradient of the full ``2**n_qubits``-outcome probability vector w.r.t.
circuit parameters (``qml.probs()`` + backprop through ``default.qubit``).
Everything else in this package (final sampling, the IR-vs-PennyLane
consistency test) goes through qcore. See README S3/S6.
"""
from __future__ import annotations

import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from . import circuits, kernel


def make_qnode(ansatz: str, n_qubits: int, n_layers: int, device_name: str = "default.qubit"):
    dev = qml.device(device_name, wires=n_qubits)
    build = circuits.ANSATZE[ansatz]["pennylane"]

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(theta):
        build(theta, n_qubits, n_layers)
        return qml.probs(wires=range(n_qubits))

    return circuit


def train(ansatz: str, n_qubits: int, n_layers: int, data_terms, *, steps: int = 300, lr: float = 0.1,
          seed: int = 0, device_name: str = "default.qubit", log_every: int = 20, log_prefix: str = ""):
    """Adam-train (via ``qml.AdamOptimizer``, backprop autodiff) a QCBM/IQP against
    `data_terms` (from ``kernel.precompute_data_terms``). Returns
    (theta_opt: np.ndarray, history: list[float], wall_clock_s: float)."""
    rng = np.random.default_rng(seed)
    n_params = circuits.ANSATZE[ansatz]["n_params"](n_qubits, n_layers)
    theta = pnp.array(rng.uniform(0, 2 * np.pi, n_params), requires_grad=True)

    qnode = make_qnode(ansatz, n_qubits, n_layers, device_name)
    opt = qml.AdamOptimizer(stepsize=lr)

    def loss_fn(t):
        p = qnode(t)
        return kernel.mmd2_from_data_terms(p, data_terms, n_qubits, pnp)

    history: list[float] = []
    t0 = time.perf_counter()
    for step in range(steps):
        theta, loss = opt.step_and_cost(loss_fn, theta)
        history.append(float(loss))
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"  {log_prefix}{ansatz} n={n_qubits} L={n_layers} step {step:4d}/{steps}  "
                  f"MMD^2={float(loss):.5f}  ({time.perf_counter() - t0:.1f}s)", flush=True)
    wall = time.perf_counter() - t0
    return np.asarray(theta, dtype=float), history, wall


def probabilities(ansatz: str, theta: np.ndarray, n_qubits: int, n_layers: int) -> np.ndarray:
    """Exact p_theta as a plain numpy array, via the qcore IR + qcore's `numpy` backend
    (contract rule: backend chosen via qcore.get_backend, no direct simulator import here)."""
    from qcore import get_backend
    ir = circuits.ANSATZE[ansatz]["ir"](theta, n_qubits, n_layers)
    return get_backend("numpy").probabilities(ir)


def sample(ansatz: str, theta: np.ndarray, n_qubits: int, n_layers: int, n_samples: int, seed: int = 0) -> list[str]:
    """Draw computational-basis samples from p_theta via qcore's numpy backend."""
    from qcore import get_backend
    ir = circuits.ANSATZE[ansatz]["ir"](theta, n_qubits, n_layers).measure_all()
    res = get_backend("numpy", seed=seed).run(ir, shots=n_samples)
    out: list[str] = []
    for bits, count in res.counts.items():
        out.extend([bits] * count)
    return out
