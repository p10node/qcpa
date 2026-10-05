"""Exact, faster evolution for qcore's density-matrix backend (subclass; qcore itself is not modified).

qcore's `DensityMatrixBackend` applies every gate and every Kraus operator with a generic tensordot + moveaxis
(a noisy 2-qubit depolarising gate = 16 Kraus conjugations, ~0.25 s at 10 qubits). The full sweep here needs
~10^5 noisy gate applications, so this subclass keeps the same semantics, conventions and API
(`density_matrix`, `probabilities`, `purity`, `expval`) and only changes *how* three things are computed:

* diagonal gates (rz, rzz, p, z, s, t, cz, cp, crz, ...): rho <- rho * (d d^*), elementwise;
* 1-qubit gates: rho <- U rho U^dagger as a 2x2 linear combination of slices;
* depolarising channels (qcore's `depolarizing(p, k)` Kraus set, detected by comparing Kraus operators):
  rho <- (1 - p) rho + p Tr_S(rho) (x) I_S / 2^k, which equals the Kraus sum over all 4^k Paulis.

Any other gate or channel falls back to qcore's own `_apply_unitary` / `_apply_kraus`. Equality with the stock
backend to 1e-12 is asserted in tests/test_density_fast.py and re-checked at runtime by run.py."""
from __future__ import annotations
import numpy as np

from qcore import Circuit, Hamiltonian, NoiseModel
from qcore.ir import gate_matrix, Gate
from qcore.noise import depolarizing
from qcore.providers.density import DensityMatrixBackend, _apply_unitary, _apply_kraus, _projectors

DIAGONAL_GATES = {"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "cz", "cp", "crz", "rzz"}


def _depol_p(kraus, k: int) -> float | None:
    """Return p if `kraus` is qcore's depolarizing(p, k) (same operators, same order), else None."""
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

    # ------------------------------------------------------------------ kernels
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
        t = rho.reshape(A, 2, B * N)                       # row index split at qubit q
        a0, a1 = t[:, 0], t[:, 1]
        out = np.empty_like(t)
        out[:, 0] = U[0, 0] * a0 + U[0, 1] * a1
        out[:, 1] = U[1, 0] * a0 + U[1, 1] * a1
        t = out.reshape(N * A, 2, B)                       # column index split at qubit q
        b0, b1 = t[:, 0], t[:, 1]
        Uc = U.conj()
        out2 = np.empty_like(t)
        out2[:, 0] = b0 * Uc[0, 0] + b1 * Uc[0, 1]
        out2[:, 1] = b0 * Uc[1, 0] + b1 * Uc[1, 1]
        return out2.reshape(N, N)

    @staticmethod
    def _depol_1q(rho: np.ndarray, p: float, q: int, n: int) -> np.ndarray:
        rho = np.ascontiguousarray(rho)                     # reshape must be a view for the in-place update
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

    # ------------------------------------------------------------------ core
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
        return float(np.vdot(rho, rho).real)                # Tr(rho^2) = sum |rho_ij|^2 for Hermitian rho

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        if shots is None and H.is_diagonal:
            p = np.real(np.diag(self.density_matrix(circuit.without_measurements())))
            return float(p @ H.diagonal())
        return super().expval(circuit, H, shots)


def make_density_backend(impl: str, noise: NoiseModel | None, seed: int | None = None):
    """impl = 'fast' (this subclass) or 'qcore' (stock `qcore.get_backend('density')`)."""
    if impl == "qcore":
        from qcore import get_backend
        return get_backend("density", noise=noise, seed=seed)
    return FastDensityBackend(seed=seed, noise=noise)
