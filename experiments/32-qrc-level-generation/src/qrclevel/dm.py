"""Tiny density-matrix simulator for <= 8 qubits, built on ``qcore.ir.gate_matrix``.

Why this exists: the qcore ``Backend`` protocol exposes ``statevector`` / ``expval`` /
``run`` for a *whole* circuit starting from |0...0>. Quantum reservoir computing needs
(a) a state that persists across time steps, (b) a mid-stream single-qubit reset that
leaves the rest of the register entangled-but-mixed, and (c) von Neumann entropies of
reduced states. Those are density-matrix features qcore does not provide, so they live
here (contract rule 3). Every unitary still comes from ``qcore.ir.gate_matrix``, so the
gate conventions are identical to the backends, and ``tests/test_dm.py`` checks this
simulator against ``get_backend(...).statevector`` for pure-state circuits.

Conventions: big-endian, qubit 0 is the most significant bit, matching
``qcore.backend`` (``amplitude(bitstring s) = psi[int(s, 2)]``).
"""
from __future__ import annotations

import numpy as np

from qcore.ir import Circuit, Gate, gate_matrix

MAX_QUBITS = 8

_PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_KET0 = np.array([[1, 0], [0, 0]], dtype=complex)


# ------------------------------------------------------------------ free functions
def apply_unitary(rho: np.ndarray, U: np.ndarray, qubits: tuple[int, ...], n: int) -> np.ndarray:
    """rho -> U rho U^dagger, with U big-endian over ``qubits`` (first = most significant)."""
    k = len(qubits)
    T = rho.reshape([2] * (2 * n))
    Ut = U.reshape([2] * (2 * k))
    row = list(qubits)
    col = [n + q for q in qubits]
    # (U rho)_{r,c'} = sum_{r'} U_{r,r'} rho_{r',c'}
    T = np.tensordot(Ut, T, axes=(list(range(k, 2 * k)), row))
    T = np.moveaxis(T, range(k), row)
    # (. U^dag)_{r,c} = sum_{c'} (.)_{r,c'} conj(U_{c,c'})
    T = np.tensordot(Ut.conj(), T, axes=(list(range(k, 2 * k)), col))
    T = np.moveaxis(T, range(k), col)
    return T.reshape(2 ** n, 2 ** n)


def partial_trace(rho: np.ndarray, n: int, keep: list[int] | tuple[int, ...]) -> np.ndarray:
    """Reduced density matrix on ``keep`` (sorted ascending), tracing out the rest."""
    keep = sorted(int(q) for q in keep)
    if not keep:
        return np.array([[np.trace(rho)]], dtype=complex)
    T = rho.reshape([2] * (2 * n))
    letters = [chr(97 + i) for i in range(2 * n)]
    sub_row = letters[:n]
    sub_col = [letters[n + i] if i in keep else sub_row[i] for i in range(n)]
    lhs = "".join(sub_row) + "".join(sub_col)
    rhs = "".join(sub_row[i] for i in keep) + "".join(letters[n + i] for i in keep)
    out = np.einsum(f"{lhs}->{rhs}", T)
    d = 2 ** len(keep)
    return out.reshape(d, d)


def apply_1q(rho: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    """Fast path of :func:`apply_unitary` for a single qubit (block reshape, no 2n-leg tensor)."""
    A, B = 2 ** q, 2 ** (n - 1 - q)
    T = rho.reshape(A, 2, B, A, 2, B)
    T = np.moveaxis(np.tensordot(U, T, axes=([1], [1])), 0, 1)
    T = np.moveaxis(np.tensordot(U.conj(), T, axes=([1], [4])), 0, 4)
    return T.reshape(2 ** n, 2 ** n)


def trace_prefix(rho: np.ndarray, n: int, k: int) -> np.ndarray:
    """Reduced state of the first ``k`` qubits (contiguous prefix => one 4-leg einsum)."""
    A, B = 2 ** k, 2 ** (n - k)
    return np.einsum("abcb->ac", rho.reshape(A, B, A, B))


def circuit_unitary(circuit: Circuit) -> np.ndarray:
    """Dense 2^n x 2^n unitary of a measurement-free circuit (big-endian)."""
    n = circuit.n_qubits
    U = np.eye(2 ** n, dtype=complex)
    for g in circuit.gates:
        if g.name in ("measure", "reset", "id"):
            if g.name != "id":
                raise ValueError(f"{g.name} is not unitary; cannot fold into a matrix")
            continue
        U = _embed(gate_matrix(g), g.qubits, n) @ U
    return U


def _embed(U: np.ndarray, qubits: tuple[int, ...], n: int) -> np.ndarray:
    """Embed a k-qubit big-endian unitary into the full 2^n x 2^n space."""
    k = len(qubits)
    full = np.kron(U, np.eye(2 ** (n - k), dtype=complex))       # acts on [qubits] + rest
    order = list(qubits) + [q for q in range(n) if q not in qubits]
    perm = [order.index(q) for q in range(n)]
    T = full.reshape([2] * (2 * n))
    T = T.transpose(perm + [n + p for p in perm])
    return T.reshape(2 ** n, 2 ** n)


def von_neumann_entropy(rho: np.ndarray, base: float = 2.0, tol: float = 1e-12) -> float:
    """S(rho) = -Tr rho log rho, in bits by default."""
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > tol]
    if ev.size == 0:
        return 0.0
    return float(-np.sum(ev * (np.log(ev) / np.log(base))))


# ------------------------------------------------------------------ state object
class DensityMatrix:
    """Mutable density matrix of ``n`` qubits (n <= 8, i.e. at most 256x256)."""

    def __init__(self, n: int, rho: np.ndarray | None = None):
        if not (1 <= n <= MAX_QUBITS):
            raise ValueError(f"n must be in 1..{MAX_QUBITS}, got {n}")
        self.n = int(n)
        if rho is None:
            rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
            rho[0, 0] = 1.0
        self.rho = np.asarray(rho, dtype=complex)

    # -------------------------------------------------------------- factories
    @classmethod
    def zero(cls, n: int) -> "DensityMatrix":
        return cls(n)

    @classmethod
    def from_statevector(cls, psi: np.ndarray) -> "DensityMatrix":
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        n = int(round(np.log2(psi.size)))
        return cls(n, np.outer(psi, psi.conj()))

    def copy(self) -> "DensityMatrix":
        return DensityMatrix(self.n, self.rho.copy())

    # -------------------------------------------------------------- evolution
    def apply(self, U: np.ndarray, qubits) -> "DensityMatrix":
        qs = tuple(int(q) for q in qubits)
        U = np.asarray(U, dtype=complex)
        self.rho = (apply_1q(self.rho, U, qs[0], self.n) if len(qs) == 1
                    else apply_unitary(self.rho, U, qs, self.n))
        return self

    def apply_gate(self, g: Gate) -> "DensityMatrix":
        if g.name == "reset":
            return self.reset(g.qubits[0])
        if g.name == "measure":
            return self.dephase(g.qubits[0])
        return self.apply(gate_matrix(g), g.qubits)

    def apply_circuit(self, circuit: Circuit) -> "DensityMatrix":
        for g in circuit.gates:
            self.apply_gate(g)
        return self

    def apply_full(self, U: np.ndarray) -> "DensityMatrix":
        """Fast path: a precomputed full-register unitary, two BLAS matmuls."""
        self.rho = U @ self.rho @ U.conj().T
        return self

    def reset(self, q: int) -> "DensityMatrix":
        """rho -> Tr_q(rho) (x) |0><0|_q, with qubit q put back in its original slot.

        This is the measure-and-reinitialise channel used between reservoir steps: the
        rest of the register keeps the correlations it had (as a mixed state), qubit q
        is re-prepared in |0> ready for the next input encoding.
        """
        q = int(q)
        rest = [i for i in range(self.n) if i != q]
        if not rest:
            self.rho = _KET0.copy()
            return self
        if q == 0:                                     # fast path: |0><0| (x) Tr_0(rho)
            B = 2 ** (self.n - 1)
            rr = np.einsum("abcb->ac", self.rho.reshape(2, B, 2, B).transpose(1, 0, 3, 2))
            out = np.zeros_like(self.rho)
            out[:B, :B] = rr
            self.rho = out
            return self
        rr = partial_trace(self.rho, self.n, rest)
        full = np.kron(_KET0, rr)                      # qubit order: [q] + rest
        order = [q] + rest
        perm = [order.index(i) for i in range(self.n)]
        T = full.reshape([2] * (2 * self.n))
        T = T.transpose(perm + [self.n + p for p in perm])
        self.rho = T.reshape(2 ** self.n, 2 ** self.n)
        return self

    def dephase(self, q: int) -> "DensityMatrix":
        """Unread Z-basis measurement on qubit q (kills its off-diagonal block)."""
        P0 = _embed(_KET0, (q,), self.n)
        P1 = np.eye(2 ** self.n, dtype=complex) - P0
        self.rho = P0 @ self.rho @ P0 + P1 @ self.rho @ P1
        return self

    # -------------------------------------------------------------- readout
    def reduced(self, keep) -> np.ndarray:
        return partial_trace(self.rho, self.n, keep)

    def single_qubit_rdms(self) -> np.ndarray:
        """Array of shape (n, 2, 2) with the reduced state of every qubit."""
        out = np.empty((self.n, 2, 2), dtype=complex)
        for q in range(self.n):
            A, B = 2 ** q, 2 ** (self.n - 1 - q)
            T = self.rho.reshape(A, 2, B, A, 2, B)
            out[q] = np.einsum("aibajb->ij", T)
        return out

    def pauli_features(self) -> np.ndarray:
        """<X_k>, <Y_k>, <Z_k> for all k, flattened as [X_0..X_{n-1}, Y_0.., Z_0..] (3n)."""
        r = self.single_qubit_rdms()
        x = np.real(r[:, 0, 1] + r[:, 1, 0])
        y = np.real(1j * (r[:, 0, 1] - r[:, 1, 0]))
        z = np.real(r[:, 0, 0] - r[:, 1, 1])
        return np.concatenate([x, y, z])

    def expval_pauli(self, pauli: str) -> float:
        """Tr(rho P) for a full-length Pauli string, index 0 = qubit 0 (qcore convention)."""
        if len(pauli) != self.n:
            raise ValueError("pauli string length must equal n")
        op = np.array([[1.0 + 0j]])
        for c in pauli:
            op = np.kron(op, np.eye(2, dtype=complex) if c == "I" else _PAULI[c])
        return float(np.real(np.trace(self.rho @ op)))

    def half_chain_entropy(self) -> float:
        """von Neumann entropy (bits) of the first floor(n/2) qubits.

        For a pure global state this is exactly the half-chain entanglement entropy.
        After a reset the global state is mixed, so it is the entropy of the reduced
        state -- an upper bound on the half-chain entanglement that is the quantity a
        matrix-product-state simulation would have to carry.
        """
        return von_neumann_entropy(trace_prefix(self.rho, self.n, self.n // 2))

    def purity(self) -> float:
        return float(np.sum(np.abs(self.rho) ** 2))      # Tr(rho^2) for Hermitian rho

    def statevector(self) -> np.ndarray:
        """Dominant eigenvector; exact state iff rho is pure (purity 1). Phase-fixed."""
        w, v = np.linalg.eigh(self.rho)
        psi = v[:, -1] * np.sqrt(max(w[-1], 0.0))
        k = int(np.argmax(np.abs(psi)))
        if abs(psi[k]) > 1e-12:
            psi = psi * np.exp(-1j * np.angle(psi[k]))
        return psi

    def __repr__(self) -> str:
        return f"DensityMatrix(n={self.n}, purity={self.purity():.4f})"
