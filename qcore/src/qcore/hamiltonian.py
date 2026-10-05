"""Pauli-sum Hamiltonians + graph/QUBO helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
import itertools

import numpy as np

_P = {"I": np.eye(2, dtype=complex),
      "X": np.array([[0, 1], [1, 0]], dtype=complex),
      "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
      "Z": np.array([[1, 0], [0, -1]], dtype=complex)}


@dataclass(frozen=True, slots=True)
class PauliTerm:
    coef: float
    paulis: str  # e.g. "ZZIX", index 0 = qubit 0 (little-endian string, readable left-to-right)

    def __post_init__(self):
        if any(c not in "IXYZ" for c in self.paulis):
            raise ValueError(f"bad pauli string {self.paulis}")

    @property
    def n_qubits(self) -> int:
        return len(self.paulis)

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.paulis) if c != "I")

    @property
    def is_diagonal(self) -> bool:
        return all(c in "IZ" for c in self.paulis)


class Hamiltonian:
    def __init__(self, terms: Iterable[PauliTerm | tuple[float, str]], n_qubits: int | None = None):
        self.terms: list[PauliTerm] = [t if isinstance(t, PauliTerm) else PauliTerm(*t) for t in terms]
        if not self.terms and n_qubits is None:
            raise ValueError("empty Hamiltonian needs n_qubits")
        self.n_qubits = n_qubits or max(t.n_qubits for t in self.terms)
        for t in self.terms:
            if t.n_qubits != self.n_qubits:
                raise ValueError("inconsistent term lengths")

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_dict(cls, d: Mapping[str, float], n_qubits: int | None = None) -> "Hamiltonian":
        return cls([(float(v), k) for k, v in d.items()], n_qubits)

    @classmethod
    def ising(cls, n: int, h: Mapping[int, float], J: Mapping[tuple[int, int], float], offset: float = 0.0) -> "Hamiltonian":
        """H = sum_i h_i Z_i + sum_ij J_ij Z_i Z_j + offset"""
        terms = []
        if offset:
            terms.append(PauliTerm(offset, "I" * n))
        for i, hi in h.items():
            if hi:
                s = ["I"] * n; s[i] = "Z"; terms.append(PauliTerm(hi, "".join(s)))
        for (i, j), Jij in J.items():
            if Jij:
                s = ["I"] * n; s[i] = "Z"; s[j] = "Z"; terms.append(PauliTerm(Jij, "".join(s)))
        return cls(terms, n)

    @classmethod
    def maxcut(cls, graph, weight: str = "weight") -> "Hamiltonian":
        """Cost Hamiltonian C = sum_{(i,j)} w_ij (1 - Z_i Z_j)/2. Minimising -C maximises cut.
        Returns H such that ground state of H gives max cut (H = -C)."""
        import networkx as nx  # noqa
        nodes = list(graph.nodes)
        idx = {v: k for k, v in enumerate(nodes)}
        n = len(nodes)
        J, off = {}, 0.0
        for u, v, d in graph.edges(data=True):
            w = float(d.get(weight, 1.0))
            J[(idx[u], idx[v])] = J.get((idx[u], idx[v]), 0.0) + w / 2
            off -= w / 2
        return cls.ising(n, {}, J, off)

    @classmethod
    def from_qubo(cls, Q: np.ndarray, offset: float = 0.0) -> "Hamiltonian":
        """x^T Q x with x in {0,1}^n  ->  Ising via x = (1 - Z)/2."""
        Q = np.asarray(Q, dtype=float)
        n = Q.shape[0]
        h: dict[int, float] = {}
        J: dict[tuple[int, int], float] = {}
        const = offset
        for i in range(n):
            for j in range(n):
                q = Q[i, j]
                if q == 0:
                    continue
                if i == j:
                    # x_i = (1 - Z_i)/2
                    const += q / 2
                    h[i] = h.get(i, 0.0) - q / 2
                else:
                    # x_i x_j = (1 - Z_i - Z_j + Z_i Z_j)/4
                    const += q / 4
                    h[i] = h.get(i, 0.0) - q / 4
                    h[j] = h.get(j, 0.0) - q / 4
                    a, b = (i, j) if i < j else (j, i)
                    J[(a, b)] = J.get((a, b), 0.0) + q / 4
        return cls.ising(n, h, J, const)

    # ----------------------------------------------------------- ops
    def __add__(self, other: "Hamiltonian") -> "Hamiltonian":
        return Hamiltonian(self.terms + other.terms, self.n_qubits)

    def __mul__(self, k: float) -> "Hamiltonian":
        return Hamiltonian([PauliTerm(t.coef * k, t.paulis) for t in self.terms], self.n_qubits)

    __rmul__ = __mul__

    def simplify(self, tol: float = 1e-12) -> "Hamiltonian":
        acc: dict[str, float] = {}
        for t in self.terms:
            acc[t.paulis] = acc.get(t.paulis, 0.0) + t.coef
        return Hamiltonian([(v, k) for k, v in acc.items() if abs(v) > tol], self.n_qubits)

    @property
    def is_diagonal(self) -> bool:
        return all(t.is_diagonal for t in self.terms)

    @property
    def offset(self) -> float:
        return sum(t.coef for t in self.terms if set(t.paulis) == {"I"})

    def to_matrix(self) -> np.ndarray:
        """Dense matrix, big-endian (qubit 0 = most significant bit). Only for n <= ~14."""
        dim = 2 ** self.n_qubits
        M = np.zeros((dim, dim), dtype=complex)
        for t in self.terms:
            op = np.array([[1.0]], dtype=complex)
            for c in t.paulis:
                op = np.kron(op, _P[c])
            M += t.coef * op
        return M

    def diagonal(self) -> np.ndarray:
        """Fast diagonal (energies of computational basis states) if diagonal Hamiltonian. big-endian."""
        if not self.is_diagonal:
            raise ValueError("Hamiltonian is not diagonal")
        n = self.n_qubits
        idx = np.arange(2 ** n)
        z = np.array([1 - 2 * ((idx >> (n - 1 - q)) & 1) for q in range(n)])  # z[q, basis]
        E = np.zeros(2 ** n)
        for t in self.terms:
            v = np.full(2 ** n, t.coef, dtype=float)
            for q, c in enumerate(t.paulis):
                if c == "Z":
                    v = v * z[q]
            E += v
        return E

    def energy_of_bitstring(self, bits: str) -> float:
        """bits[q] = value of qubit q ('0'/'1'). Diagonal Hamiltonians only."""
        if not self.is_diagonal:
            raise ValueError("Hamiltonian is not diagonal")
        e = 0.0
        for t in self.terms:
            v = t.coef
            for q, c in enumerate(t.paulis):
                if c == "Z" and bits[q] == "1":
                    v = -v
            e += v
        return e

    def ground_state_bruteforce(self) -> tuple[float, str]:
        E = self.diagonal()
        k = int(np.argmin(E))
        return float(E[k]), format(k, f"0{self.n_qubits}b")

    def eigmin(self) -> float:
        if self.is_diagonal:
            return float(self.diagonal().min())
        return float(np.linalg.eigvalsh(self.to_matrix())[0])

    def group_commuting(self) -> list[list[PauliTerm]]:
        """Greedy grouping into qubit-wise commuting sets (for shot-based expval)."""
        groups: list[list[PauliTerm]] = []
        for t in self.terms:
            for g in groups:
                if all(_qwc(t.paulis, u.paulis) for u in g):
                    g.append(t); break
            else:
                groups.append([t])
        return groups

    def __len__(self):
        return len(self.terms)

    def __repr__(self):
        return f"Hamiltonian(n={self.n_qubits}, terms={len(self.terms)})"


def _qwc(a: str, b: str) -> bool:
    return all(x == "I" or y == "I" or x == y for x, y in zip(a, b))
