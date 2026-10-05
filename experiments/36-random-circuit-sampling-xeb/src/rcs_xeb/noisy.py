"""Exact noisy output distributions from qcore's density-matrix backend (the only mixed-state backend, n <= 11).

Noise: `NoiseModel.depolarizing_model(p1, p2 = 10 p1)` — after every single-qubit gate a 1-qubit depolarising
channel with probability p1, after every CZ a 2-qubit depolarising channel with probability p2
(rho -> (1-p) rho + p I/d on the gate's qubits). No readout error. Samples are drawn from the exact diagonal
(equivalent to `DensityMatrixBackend.run`, which samples the same diagonal, but without re-simulating).
"""
from __future__ import annotations

import numpy as np
from qcore import Circuit, NoiseModel, get_backend


def noisy_probabilities(circuit: Circuit, p1: float, p2: float | None = None, seed: int | None = None) -> np.ndarray:
    p2 = 10 * p1 if p2 is None else p2
    be = get_backend("density", seed=seed, noise=NoiseModel.depolarizing_model(p1, p2))
    p = be.probabilities(circuit)
    return p / p.sum()


_P1 = ["x", "y", "z"]


def pauli_trajectory_xeb(be, spec, p1: float, T: int, rng: np.random.Generator, p_ideal: np.ndarray,
                         p2: float | None = None) -> dict:
    """Unbiased Monte-Carlo estimate of the *exact* expected noisy XEB for the same depolarising model as the density
    backend, at sizes the density matrix cannot reach. Unravelling: after a k-qubit gate, with probability
    p (1 - 4^-k) apply a uniformly random non-identity k-qubit Pauli (this is exactly
    rho -> (1-p) rho + p I/2^k on those qubits). Each trajectory is a pure-state circuit; the estimator is the mean over
    trajectories of 2^n <p_ideal, |psi_traj|^2> - 1 (error-free trajectories contribute the ideal value exactly)."""
    p2 = 10 * p1 if p2 is None else p2
    c = spec.circuit(measure=False)
    gates = c.gates
    n = spec.n
    pe = np.array([p1 * 0.75 if len(g.qubits) == 1 else p2 * 15 / 16 for g in gates])
    xid = float(len(p_ideal) * np.dot(p_ideal, p_ideal) - 1.0)
    vals, sims = [], 0
    for _ in range(T):
        err = rng.random(len(gates)) < pe
        if not err.any():
            vals.append(xid)
            continue
        tc = Circuit(n)
        for g, e in zip(gates, err):
            tc.add(g.name, *g.qubits, params=g.params)
            if not e:
                continue
            if len(g.qubits) == 1:
                tc.add(_P1[rng.integers(0, 3)], g.qubits[0])
            else:
                k = int(rng.integers(1, 16))
                a, b = divmod(k, 4)
                if a:
                    tc.add(_P1[a - 1], g.qubits[0])
                if b:
                    tc.add(_P1[b - 1], g.qubits[1])
        psi = be.statevector(tc)
        q = np.abs(psi) ** 2
        vals.append(float(len(p_ideal) * np.dot(p_ideal, q / q.sum()) - 1.0))
        sims += 1
    v = np.array(vals)
    return {"xeb": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "T": T, "sims": sims}
