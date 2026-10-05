"""Noisy arms.
(1) Exact density-matrix evolution under depolarising noise after every gate (p1 after 1-qubit gates, p2 = 10 p1
    after 2-qubit gates) for n ≤ 10, via a subclass of qcore's density backend that reuses the faster kernels of
    experiment 34 (`density_fast.py` there: diagonal gates elementwise, 1-qubit gates as slice combinations,
    depolarising as ρ ← (1 − p) ρ + p Tr_S ρ ⊗ I/2^k). qcore itself is not modified; equality with the stock
    backend is asserted in tests/test_encoding.py.
(2) Zero-noise extrapolation by global unitary folding C → C (C†C)^k (Giurgica-Tiron et al., arXiv:2005.10921;
    Temme, Bravyi & Gambetta, PRL 119, 180509 (2017)) with linear and Richardson weights.
(3) Pauli-trajectory Monte Carlo on a statevector backend for n > 10: after every gate a non-identity Pauli is
    inserted with probability p (1 − 4^−k), uniformly over the 4^k − 1 choices, which is qcore's
    `depolarizing(p, k)` channel ρ → (1 − p) ρ + p I/2^k in expectation. Readout error is not modelled (the
    quantities are expectation values, which a readout-inverted estimator recovers up to shot noise)."""
from __future__ import annotations

import math

import numpy as np
from qcore import Circuit, Hamiltonian, NoiseModel
from qcore.ir import Gate, gate_matrix
from qcore.noise import depolarizing
from qcore.providers.density import DensityMatrixBackend, _apply_unitary, _apply_kraus, _projectors

from .circuits import repeat
from .exact import observables
from .lattices import Lattice

DIAGONAL_GATES = {"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "cz", "cp", "crz", "rzz"}


def noise_model(p1: float, p2_factor: float = 10.0) -> NoiseModel | None:
    return None if p1 == 0 else NoiseModel.depolarizing_model(p1, min(1.0, p2_factor * p1), 0.0)


def _depol_p(kraus, k: int) -> float | None:
    if kraus is None:
        return None
    d4 = 4 ** k
    if len(kraus) != d4 or kraus[0].shape != (2 ** k, 2 ** k):
        return None
    p = float((1 - abs(kraus[0][0, 0]) ** 2) * d4 / (d4 - 1))
    p = min(max(p, 0.0), 1.0)
    ref = depolarizing(p, k)
    return p if all(np.allclose(a, b, atol=1e-12) for a, b in zip(kraus, ref)) else None


class FastDensityBackend(DensityMatrixBackend):
    name = "density"

    def __init__(self, seed: int | None = None, noise: NoiseModel | None = None):
        super().__init__(seed=seed, noise=noise)
        self._p1 = self._p2 = None
        if noise is not None and not noise.per_gate:
            self._p1 = _depol_p(noise.one_qubit, 1)
            self._p2 = _depol_p(noise.two_qubit, 2)

    @staticmethod
    def _diag_phase(g: Gate, n: int) -> np.ndarray:
        dloc = np.diag(gate_matrix(g))
        idx = np.arange(2 ** n)
        loc = np.zeros(2 ** n, dtype=np.int64)
        for q in g.qubits:
            loc = (loc << 1) | ((idx >> (n - 1 - q)) & 1)
        return dloc[loc]

    @staticmethod
    def _apply_1q(rho: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
        A, B, N = 2 ** q, 2 ** (n - q - 1), 2 ** n
        t = rho.reshape(A, 2, B * N)
        a0, a1 = t[:, 0], t[:, 1]
        out = np.empty_like(t)
        out[:, 0] = U[0, 0] * a0 + U[0, 1] * a1
        out[:, 1] = U[1, 0] * a0 + U[1, 1] * a1
        t = out.reshape(N * A, 2, B)
        b0, b1 = t[:, 0], t[:, 1]
        Uc = U.conj()
        out2 = np.empty_like(t)
        out2[:, 0] = b0 * Uc[0, 0] + b1 * Uc[0, 1]
        out2[:, 1] = b0 * Uc[1, 0] + b1 * Uc[1, 1]
        return out2.reshape(N, N)

    @staticmethod
    def _depol_1q(rho: np.ndarray, p: float, q: int, n: int) -> np.ndarray:
        rho = np.ascontiguousarray(rho)
        A, B = 2 ** q, 2 ** (n - q - 1)
        t = rho.reshape(A, 2, B, A, 2, B)
        tr = t[:, 0, :, :, 0, :] + t[:, 1, :, :, 1, :]
        t *= (1 - p)
        t[:, 0, :, :, 0, :] += (p / 2) * tr
        t[:, 1, :, :, 1, :] += (p / 2) * tr
        return rho

    @staticmethod
    def _depol_2q(rho: np.ndarray, p: float, qa: int, qb: int, n: int) -> np.ndarray:
        rho = np.ascontiguousarray(rho)
        a, b = sorted((qa, qb))
        A, B, C = 2 ** a, 2 ** (b - a - 1), 2 ** (n - b - 1)
        t = rho.reshape(A, 2, B, 2, C, A, 2, B, 2, C)
        tr = sum(t[:, i, :, j, :, :, i, :, j, :] for i in (0, 1) for j in (0, 1))
        t *= (1 - p)
        for i in (0, 1):
            for j in (0, 1):
                t[:, i, :, j, :, :, i, :, j, :] += (p / 4) * tr
        return rho

    def density_matrix(self, circuit: Circuit, collapse: bool = True) -> np.ndarray:
        n = circuit.n_qubits
        if n > self.max_qubits:
            raise ValueError(f"density backend limited to {self.max_qubits} qubits")
        rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
        rho[0, 0] = 1.0
        for g in circuit.gates:
            if g.name == "id":
                continue
            if g.name == "measure":
                if collapse:
                    p0, p1 = _projectors(g.qubits[0], n)
                    rho = rho * (np.outer(p0, p0) | np.outer(p1, p1))
                continue
            if g.name == "reset":
                p0, p1 = _projectors(g.qubits[0], n)
                new = np.zeros_like(rho)
                new[np.ix_(p0, p0)] = rho[np.ix_(p0, p0)] + rho[np.ix_(p1, p1)]
                rho = new
                continue
            if g.name in DIAGONAL_GATES:
                d = self._diag_phase(g, n)
                rho *= d[:, None]
                rho *= d.conj()[None, :]
            elif len(g.qubits) == 1:
                rho = self._apply_1q(rho, gate_matrix(g), g.qubits[0], n)
            else:
                rho = _apply_unitary(rho, gate_matrix(g), g.qubits, n)
            if self.noise is not None:
                kr = self.noise.channel_for(g)
                if kr:
                    k = len(g.qubits)
                    if k == 1 and self._p1 is not None:
                        rho = self._depol_1q(rho, self._p1, g.qubits[0], n)
                    elif k == 2 and self._p2 is not None:
                        rho = self._depol_2q(rho, self._p2, g.qubits[0], g.qubits[1], n)
                    else:
                        rho = _apply_kraus(rho, kr, g.qubits, n)
        return rho

    def purity(self, circuit: Circuit) -> float:
        rho = self.density_matrix(circuit)
        return float(np.vdot(rho, rho).real)

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        if shots is None and H.is_diagonal:
            p = np.real(np.diag(self.density_matrix(circuit.without_measurements())))
            return float(p @ H.diagonal())
        return super().expval(circuit, H, shots)


# ---------------------------------------------------------------- folding / ZNE
SELF_INVERSE = {"id", "h", "x", "y", "z", "cx", "cz", "cy", "swap", "ccx", "cswap"}
NEGATE_ANGLE = {"rx", "ry", "rz", "p", "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz"}
DAGGER = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}


def inverse_gate(g: Gate) -> Gate:
    if g.name in SELF_INVERSE:
        return g
    if g.name in NEGATE_ANGLE:
        return Gate(g.name, g.qubits, (-g.params[0],))
    if g.name in DAGGER:
        return Gate(DAGGER[g.name], g.qubits)
    if g.name == "sx":
        return Gate("rx", g.qubits, (-math.pi / 2,))
    if g.name == "u3":
        th, ph, la = g.params
        return Gate("u3", g.qubits, (-th, -la, -ph))
    raise ValueError(f"cannot invert {g.name!r}")


def fold_global(c: Circuit, scale: int) -> Circuit:
    """C → C (C†C)^k with scale = 2k + 1."""
    if scale < 1 or scale % 2 == 0:
        raise ValueError("scale factor must be an odd positive integer")
    k = (scale - 1) // 2
    body = list(c.without_measurements().gates)
    inv = [inverse_gate(g) for g in reversed(body)]
    return Circuit(c.n_qubits, body + (inv + body) * k, f"{c.name}_fold{scale}")


def zne_weights(scales, method: str) -> np.ndarray:
    s = np.asarray(scales, float)
    if method == "richardson":
        return np.array([np.prod([(0 - sj) / (si - sj) for j, sj in enumerate(s) if j != i]) for i, si in enumerate(s)])
    if method == "linear":
        X = np.vstack([np.ones_like(s), s]).T
        return np.linalg.pinv(X)[0]
    raise ValueError(method)


def zne(values, scales, method: str) -> float:
    return float(zne_weights(scales, method) @ np.asarray(values, float))


# ---------------------------------------------------------------- Pauli trajectories (statevector)
def trajectory_observables(circuit: Circuit, lat: Lattice, p1: float, p2: float, n_traj: int, be,
                           rng: np.random.Generator) -> dict:
    """Mean and standard error over `n_traj` Pauli trajectories of ⟨Z_bulk⟩, ⟨Z_i Z_j⟩ on the bulk edge and the
    magnetisation, each computed exactly from the trajectory's statevector."""
    n = lat.n
    vals = np.empty((n_traj, 3))
    n_inserted = 0
    for t in range(n_traj):
        gates = []
        for g in circuit.gates:
            gates.append(g)
            k = len(g.qubits)
            p = p1 if k == 1 else p2
            if p > 0 and rng.random() < p * (1.0 - 4.0 ** (-k)):
                code = int(rng.integers(1, 4 ** k))
                for qi, q in enumerate(g.qubits):
                    pq = (code >> (2 * qi)) & 3
                    if pq:
                        gates.append(Gate(("x", "y", "z")[pq - 1], (q,)))
                        n_inserted += 1
        o = observables(be.statevector(Circuit(n, gates)), lat)
        vals[t] = (o["z_bulk"], o["zz_bulk"], o["m"])
    mean = vals.mean(axis=0)
    se = vals.std(axis=0, ddof=1) / math.sqrt(n_traj) if n_traj > 1 else np.zeros(3)
    return {"z_bulk": float(mean[0]), "zz_bulk": float(mean[1]), "m": float(mean[2]),
            "se_z_bulk": float(se[0]), "se_zz_bulk": float(se[1]), "se_m": float(se[2]),
            "n_traj": n_traj, "mean_paulis_per_trajectory": n_inserted / n_traj}


def trajectory_observables_multi(step: Circuit, lat: Lattice, depths: list[int], p1: float, p2: float, n_traj: int,
                                 be, rng: np.random.Generator) -> dict:
    """Same estimator as `trajectory_observables`, but one trajectory of max(depths) Floquet steps serves every depth:
    the statevector is snapshotted after each requested step. This needs mid-circuit `save_statevector`, which the
    qcore IR does not have, so when the backend is qcore's Aer adapter its `AerSimulator` is driven directly
    (documented in README §3); any other backend falls back to one circuit per depth."""
    sim = getattr(be, "sim", None)
    if sim is None:
        return {str(d): trajectory_observables(repeat(step, d), lat, p1, p2, n_traj, be, rng) for d in depths}
    from qiskit import QuantumCircuit
    from qcore.providers.aer import _MAP
    from qcore.backend import little_to_big_endian
    n, D = lat.n, max(depths)
    vals = {d: np.empty((n_traj, 3)) for d in depths}
    n_inserted = 0
    for t in range(n_traj):
        qc = QuantumCircuit(n)
        for s in range(1, D + 1):
            for g in step.gates:
                getattr(qc, _MAP[g.name])(*g.params, *g.qubits)
                k = len(g.qubits)
                p = p1 if k == 1 else p2
                if p > 0 and rng.random() < p * (1.0 - 4.0 ** (-k)):
                    code = int(rng.integers(1, 4 ** k))
                    for qi, q in enumerate(g.qubits):
                        pq = (code >> (2 * qi)) & 3
                        if pq:
                            getattr(qc, ("x", "y", "z")[pq - 1])(q)
                            n_inserted += 1
            if s in depths:
                qc.save_statevector(label=f"s{s}")
        data = sim.run(qc).result().data(0)
        for d in depths:
            psi = little_to_big_endian(np.asarray(data[f"s{d}"]), n)
            o = observables(psi, lat)
            vals[d][t] = (o["z_bulk"], o["zz_bulk"], o["m"])
    out = {}
    for d in depths:
        v = vals[d]
        mean = v.mean(axis=0)
        se = v.std(axis=0, ddof=1) / math.sqrt(n_traj) if n_traj > 1 else np.zeros(3)
        out[str(d)] = {"z_bulk": float(mean[0]), "zz_bulk": float(mean[1]), "m": float(mean[2]),
                       "se_z_bulk": float(se[0]), "se_zz_bulk": float(se[1]), "se_m": float(se[2]),
                       "n_traj": n_traj, "mean_paulis_per_trajectory": n_inserted / n_traj}
    return out
