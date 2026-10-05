"""Pure-NumPy density-matrix simulator: noise channels, mid-circuit measurement and reset.

The only backend in qcore that is not a pure-state simulator. Conventions match `backend.py`:
qubit 0 is the most significant index, so rho[i, j] is indexed by big-endian bitstrings.
Practical limit ~10 qubits (4^10 = 10^6 complex entries).
"""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult
from ..hamiltonian import Hamiltonian
from ..ir import Circuit, gate_matrix
from ..noise import NoiseModel


def _apply_unitary(rho: np.ndarray, U: np.ndarray, qubits, n: int) -> np.ndarray:
    """rho -> U rho U^dagger with U acting on `qubits` (big-endian within U)."""
    k = len(qubits)
    t = rho.reshape([2] * (2 * n))
    U4 = U.reshape([2] * (2 * k))
    # left multiply: contract U's input legs with rho's row axes
    t = np.tensordot(U4, t, axes=(list(range(k, 2 * k)), list(qubits)))
    t = np.moveaxis(t, list(range(k)), list(qubits))
    # right multiply by U^dagger: column axes are offset by n
    cols = [n + q for q in qubits]
    t = np.tensordot(t, U4.conj(), axes=(cols, list(range(k, 2 * k))))
    t = np.moveaxis(t, list(range(-k, 0)), cols)
    return t.reshape(2 ** n, 2 ** n)


def _apply_kraus(rho: np.ndarray, kraus, qubits, n: int) -> np.ndarray:
    out = np.zeros_like(rho)
    for K in kraus:
        out += _apply_unitary(rho, K, qubits, n)
    return out


def _projectors(q: int, n: int):
    """Diagonal 0/1 masks for qubit q over the 2^n basis (big-endian)."""
    idx = np.arange(2 ** n)
    bit = (idx >> (n - 1 - q)) & 1
    return (bit == 0), (bit == 1)


class DensityMatrixBackend(Backend):
    """Density-matrix simulator with optional noise.

    >>> be = DensityMatrixBackend(noise=NoiseModel.depolarizing_model(0.01))
    >>> be.run(Circuit(2).h(0).cx(0, 1).measure_all(), shots=1000).counts
    """
    name = "density"
    max_qubits = 11

    def __init__(self, seed: int | None = None, noise: NoiseModel | None = None):
        super().__init__(seed)
        self.noise = noise
        if noise is not None:
            self.name = "density+noise"

    # ------------------------------------------------------------------ core
    def density_matrix(self, circuit: Circuit, collapse: bool = True) -> np.ndarray:
        """Evolve rho through the circuit. `measure` and `reset` are applied as channels
        (dephasing / re-preparation), i.e. the returned rho is the ensemble average over outcomes."""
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
                    keep = np.outer(p0, p0) | np.outer(p1, p1)
                    rho = rho * keep                       # decohere the measured qubit
                continue
            if g.name == "reset":
                p0, p1 = _projectors(g.qubits[0], n)
                new = np.zeros_like(rho)
                new[np.ix_(p0, p0)] = rho[np.ix_(p0, p0)] + rho[np.ix_(p1, p1)]
                rho = new
                continue
            rho = _apply_unitary(rho, gate_matrix(g), g.qubits, n)
            if self.noise is not None:
                kr = self.noise.channel_for(g)
                if kr:
                    rho = _apply_kraus(rho, kr, g.qubits, n)
        return rho

    def statevector(self, circuit: Circuit) -> np.ndarray:
        """Only defined for a pure result: the dominant eigenvector of rho, with the global phase
        fixed so that its largest-magnitude amplitude is real and positive. Pure-state backends do
        not fix the phase, so compare up to a global phase (as the cross-backend tests do)."""
        rho = self.density_matrix(circuit.without_measurements())
        w, v = np.linalg.eigh(rho)
        if abs(w[-1] - 1.0) > 1e-8:
            raise ValueError(f"state is mixed (purity {float(np.real(np.trace(rho @ rho))):.4f}); "
                             "use density_matrix(), probabilities() or expval()")
        psi = v[:, -1]
        k = int(np.argmax(np.abs(psi)))
        return psi * np.exp(-1j * np.angle(psi[k]))        # fix the global phase

    def probabilities(self, circuit: Circuit) -> np.ndarray:
        rho = self.density_matrix(circuit)
        p = np.real(np.diag(rho))
        return np.clip(p, 0, None)

    def purity(self, circuit: Circuit) -> float:
        rho = self.density_matrix(circuit)
        return float(np.real(np.trace(rho @ rho)))

    def reduced(self, circuit: Circuit, qubits: list[int]) -> np.ndarray:
        """Reduced density matrix on `qubits` (order preserved)."""
        n = circuit.n_qubits
        rho = self.density_matrix(circuit).reshape([2] * (2 * n))
        keep = list(qubits)
        traced = [q for q in range(n) if q not in keep]
        for q in sorted(traced, reverse=True):
            rho = np.trace(rho, axis1=q, axis2=n + q)
            n -= 1
            keep = [k - 1 if k > q else k for k in keep]
        m = len(keep)
        rho = rho.reshape(2 ** m, 2 ** m)
        return rho

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        n = circuit.n_qubits
        meas = circuit.measured_qubits or list(range(n))
        p = self.probabilities(circuit)
        p = p / p.sum()
        idx = self.rng.choice(len(p), size=shots, p=p)
        bits = ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.uint8)
        if self.noise is not None:
            p01, p10 = self.noise.readout_probs
            if p01 or p10:
                flip = np.where(bits == 0, p01, p10)
                bits = np.where(self.rng.random(bits.shape) < flip, 1 - bits, bits)
        counts: dict[str, int] = {}
        for row in bits[:, meas]:
            key = "".join(str(int(b)) for b in row)
            counts[key] = counts.get(key, 0) + 1
        return RunResult(counts, shots, self.name, time.perf_counter() - t0,
                         meta={"noise": self.noise is not None})

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        if shots is not None:
            return super().expval(circuit, H, shots)
        rho = self.density_matrix(circuit.without_measurements())
        return float(np.real(np.trace(H.to_matrix() @ rho)))
