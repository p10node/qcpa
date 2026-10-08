"""Device stand-ins for the laptop side: a calibration-derived digital error model of the exact ISA circuit, and Aer
noise trajectories of that circuit through the fake backend's noise model.

* `calibration_fidelity(isa, backend)`: F = prod over ISA gates of (1 - e_gate) from backend.target (CZ on its coupler,
  sx / x per qubit); readout is returned separately per measured qubit. No idle / T1 / crosstalk / leakage term, so F
  is an optimistic upper bound of the no-error probability.
* `aer_trajectory_samples(isa, backend, ...)`: the 20-qubit circuit (23 with ancillas) is too slow for per-shot noisy
  Aer (~4 s per shot on the shared laptop), so each Aer run is ONE noise trajectory (shots = 1, statevector method,
  the fake backend's full calibration noise model: depolarising + thermal relaxation on every gate) whose outcome
  probabilities over the measured qubits are saved; `shots_per_traj` samples are drawn from each trajectory and the
  backend's per-qubit readout error is applied to every sample. The marginal distribution equals the per-shot noisy
  one; samples within a trajectory share their gate-error realisation, which under-represents the error diversity at
  equal shots (documented in README §4).
"""
from __future__ import annotations

import time

import numpy as np


def _err(target, name, qargs):
    if name not in target.operation_names:
        return None
    props = target[name].get(tuple(qargs))
    if props is None and len(qargs) == 2:
        props = target[name].get(tuple(reversed(qargs)))
    return None if props is None else props.error


def calibration_fidelity(isa, backend) -> dict:
    t = backend.target
    logF = 0.0
    n = {"2q": 0, "1q": 0}
    missing = 0
    for inst in isa.data:
        op = inst.operation
        if op.name in ("barrier", "measure", "rz", "delay", "reset") or op.num_qubits == 0:
            continue
        qs = [isa.find_bit(q).index for q in inst.qubits]
        e = _err(t, op.name, qs)
        if e is None:
            missing += 1
            continue
        logF += np.log1p(-min(e, 0.999999))
        n["2q" if op.num_qubits == 2 else "1q"] += 1
    meas = {}
    for inst in isa.data:
        if inst.operation.name == "measure":
            q = isa.find_bit(inst.qubits[0]).index
            c = isa.find_bit(inst.clbits[0])
            reg, idx = c.registers[0]
            meas[(reg.name, idx)] = (q, _err(t, "measure", [q]) or 0.0)
    return {"F_gates": float(np.exp(logF)), "n_gates_scored": n, "n_gates_missing_error": missing, "measure": meas}


def per_trajectory_sector(bits: np.ndarray, traj: np.ndarray, norb: int, nelec) -> dict:
    """Right-sector fraction per noise trajectory, and its between-trajectory mean +- SE (the honest uncertainty of a
    trajectory-sampled estimate: samples within a trajectory share their gate errors)."""
    ok = (bits[:, :norb].sum(1) == nelec[0]) & (bits[:, norb:].sum(1) == nelec[1])
    fr = np.array([ok[traj == k].mean() for k in np.unique(traj)])
    return {"per_trajectory": fr.tolist(), "mean": float(fr.mean()),
            "se_between_trajectories": float(fr.std(ddof=1) / np.sqrt(len(fr))) if len(fr) > 1 else None}


def readout_vector(cal: dict, reg: str, nbits: int) -> np.ndarray:
    return np.array([cal["measure"][(reg, i)][1] for i in range(nbits)])


def _strip_measure(isa):
    """ISA circuit without final measurements; returns it and [(register, bit index, physical qubit)] in clbit order."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(*isa.qregs, global_phase=isa.global_phase)
    meas = []
    for inst in isa.data:
        if inst.operation.name == "measure":
            q = isa.find_bit(inst.qubits[0]).index
            reg, idx = isa.find_bit(inst.clbits[0]).registers[0]
            meas.append((reg.name, idx, q))
            continue
        if inst.operation.name == "barrier":
            continue
        qc.append(inst.operation, [qc.qubits[isa.find_bit(q).index] for q in inst.qubits])
    return qc, meas


def aer_trajectory_samples(isa, backend, n_traj: int, shots_per_traj: int, seed: int, reg: str = "orb",
                           noise_model=None) -> dict:
    """Samples of register `reg` (qcore column order = clbit order) plus the ancilla register flags.
    Returns {"bits": (n_traj*shots, nbits) bool, "anc": (.., n_anc) bool or None, "seconds", "n_traj", ...}."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    t0 = time.perf_counter()
    qc, meas = _strip_measure(isa)
    qubits = [q for _, _, q in meas]
    qc.save_probabilities(qubits, label="p")
    nm = noise_model or NoiseModel.from_backend(backend)
    sim = AerSimulator(method="statevector", noise_model=nm)
    ro = np.array([_err(backend.target, "measure", [q]) or 0.0 for q in qubits])
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_traj):
        res = sim.run(qc, shots=1, seed_simulator=int(rng.integers(2**31))).result()
        p = np.asarray(res.data(0)["p"], dtype=float)
        p = np.clip(p, 0, None)
        p /= p.sum()
        idx = rng.choice(len(p), size=shots_per_traj, p=p)
        # save_probabilities index bit j = qubits[j] (little-endian)
        b = ((idx[:, None] >> np.arange(len(qubits))[None, :]) & 1).astype(bool)
        b ^= rng.random(b.shape) < ro[None, :]
        rows.append(b)
    B = np.concatenate(rows)
    cols = {}
    for j, (r, i, _) in enumerate(meas):
        cols.setdefault(r, {})[i] = j
    out = {"n_traj": n_traj, "shots_per_traj": shots_per_traj, "seconds": time.perf_counter() - t0,
           "bits": B[:, [cols[reg][i] for i in range(len(cols[reg]))]],
           "traj": np.repeat(np.arange(n_traj), shots_per_traj)}
    other = [r for r in cols if r != reg]
    out["anc"] = B[:, [cols[other[0]][i] for i in range(len(cols[other[0]]))]] if other else None
    return out


def sample_vidal_mps(gammas, lambdas, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Exact sequential sampling (left to right) of all sites of an Aer MPS in Vidal form: B_k^s = Gamma_k^s diag(lambda_k)
    is right-normalised, so p(s_k | s_<k) = |v Gamma_k^s lambda_k|^2 / |v|^2 for the running left vector v.
    Returns (shots, n_sites) bool, column k = qubit k."""
    n = len(gammas)
    V = np.ones((shots, 1), dtype=complex)
    out = np.zeros((shots, n), dtype=bool)
    for k in range(n):
        g0, g1 = np.asarray(gammas[k][0]), np.asarray(gammas[k][1])
        lam = np.asarray(lambdas[k]) if k < n - 1 else np.ones(g0.shape[1])
        W0 = (V @ g0) * lam[None, :]
        W1 = (V @ g1) * lam[None, :]
        n0 = np.einsum("ij,ij->i", W0, W0.conj()).real
        n1 = np.einsum("ij,ij->i", W1, W1.conj()).real
        p1 = n1 / np.maximum(n0 + n1, 1e-300)
        s = rng.random(shots) < p1
        out[:, k] = s
        W = np.where(s[:, None], W1, W0)
        V = W / np.sqrt(np.maximum(np.where(s, n1, n0), 1e-300))[:, None]
    return out


def aer_mps_trajectory_samples(isa, backend, n_traj: int, shots_per_traj: int, seed: int, chi: int = 32,
                               reg: str = "orb", noise_model=None) -> dict:
    """Like `aer_trajectory_samples`, for circuits too wide for a statevector (the 35-qubit 16o circuit): each Aer run is
    one noise trajectory of the full-width circuit with the matrix_product_state method (bond dimension capped at
    `chi`, so truncation adds its own error), the final MPS is saved and `shots_per_traj` bitstrings are drawn from it
    exactly (`sample_vidal_mps`), then readout error is applied per sample."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    t0 = time.perf_counter()
    qc, meas = _strip_measure(isa)
    qc.save_matrix_product_state(label="mps")
    nm = noise_model or NoiseModel.from_backend(backend)
    sim = AerSimulator(method="matrix_product_state", noise_model=nm, matrix_product_state_max_bond_dimension=chi)
    qubits = [q for _, _, q in meas]
    ro = np.array([_err(backend.target, "measure", [q]) or 0.0 for q in qubits])
    rng = np.random.default_rng(seed)
    rows, max_bond = [], 0
    for _ in range(n_traj):
        res = sim.run(qc, shots=1, seed_simulator=int(rng.integers(2**31))).result()
        G, L = res.data(0)["mps"]
        max_bond = max(max_bond, max((len(x) for x in L), default=1))
        b = sample_vidal_mps(G, L, shots_per_traj, rng)[:, qubits]
        b ^= rng.random(b.shape) < ro[None, :]
        rows.append(b)
    B = np.concatenate(rows)
    cols = {}
    for j, (r, i, _) in enumerate(meas):
        cols.setdefault(r, {})[i] = j
    out = {"n_traj": n_traj, "shots_per_traj": shots_per_traj, "chi": chi, "max_bond_seen": int(max_bond),
           "seconds": time.perf_counter() - t0, "bits": B[:, [cols[reg][i] for i in range(len(cols[reg]))]],
           "traj": np.repeat(np.arange(n_traj), shots_per_traj)}
    other = [r for r in cols if r != reg]
    out["anc"] = B[:, [cols[other[0]][i] for i in range(len(cols[other[0]]))]] if other else None
    return out
