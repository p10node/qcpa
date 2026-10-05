"""Backend protocol. Conventions (IMPORTANT, every adapter must obey):

* Bitstrings are *qubit-ordered*: ``s[q]`` is the outcome of qubit ``q`` (s[0] = qubit 0).
* Statevectors are *big-endian*: qubit 0 is the most significant bit, so
  ``amplitude(bitstring s) = psi[int(s, 2)]``. (Qiskit / Qulacs are little-endian and get permuted.)
* ``run`` only supports terminal measurements. Unmeasured circuits are treated as measure_all.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping
import time

import numpy as np

from .ir import Circuit
from .hamiltonian import Hamiltonian, PauliTerm


@dataclass
class RunResult:
    counts: dict[str, int]
    shots: int
    backend: str
    elapsed: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def probabilities(self) -> dict[str, float]:
        return {k: v / self.shots for k, v in self.counts.items()}

    def most_common(self, k: int = 1) -> list[tuple[str, int]]:
        return sorted(self.counts.items(), key=lambda kv: -kv[1])[:k]

    def expectation(self, H: Hamiltonian) -> float:
        """Energy estimate for a *diagonal* H from Z-basis counts."""
        return sum(H.energy_of_bitstring(b) * c for b, c in self.counts.items()) / self.shots

    def marginal(self, qubits: list[int]) -> dict[str, int]:
        out: dict[str, int] = {}
        for b, c in self.counts.items():
            k = "".join(b[q] for q in qubits)
            out[k] = out.get(k, 0) + c
        return out


class Backend(ABC):
    name: str = "abstract"
    supports_statevector: bool = True
    supports_nonclifford: bool = True
    max_qubits: int = 30

    def __init__(self, seed: int | None = None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    # -------------------------------------------------------------- required
    @abstractmethod
    def statevector(self, circuit: Circuit) -> np.ndarray:
        """Big-endian complex vector of length 2**n for circuit without measurements."""

    # -------------------------------------------------------------- default impls (override for speed)
    def probabilities(self, circuit: Circuit) -> np.ndarray:
        psi = self.statevector(circuit.without_measurements())
        return np.abs(psi) ** 2

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        """Sample terminal measurements. Default: sample from exact probabilities."""
        t0 = time.perf_counter()
        meas = circuit.measured_qubits or list(range(circuit.n_qubits))
        p = self.probabilities(circuit)
        p = p / p.sum()
        idx = self.rng.choice(len(p), size=shots, p=p)
        n = circuit.n_qubits
        counts: dict[str, int] = {}
        for i, c in zip(*np.unique(idx, return_counts=True)):
            full = format(int(i), f"0{n}b")
            key = "".join(full[q] for q in meas)
            counts[key] = counts.get(key, 0) + int(c)
        return RunResult(counts, shots, self.name, time.perf_counter() - t0)

    def expval(self, circuit: Circuit, H: Hamiltonian, shots: int | None = None) -> float:
        """<psi|H|psi>. shots=None -> exact from statevector; else shot-based with basis rotation."""
        circuit = circuit.without_measurements()
        if shots is None:
            psi = self.statevector(circuit)
            return float(np.real(expval_statevector(psi, H)))
        total = H.offset
        for group in H.group_commuting():
            group = [t for t in group if set(t.paulis) != {"I"}]
            if not group:
                continue
            rot = circuit.copy()
            basis = _group_basis(group)
            for q, c in enumerate(basis):
                if c == "X":
                    rot.h(q)
                elif c == "Y":
                    rot.sdg(q); rot.h(q)
            rot.measure_all()
            res = self.run(rot, shots)
            for t in group:
                e = 0.0
                for b, cnt in res.counts.items():
                    sign = 1
                    for q in t.support:
                        if b[q] == "1":
                            sign = -sign
                    e += sign * cnt
                total += t.coef * e / shots
        return float(total)

    def expvals(self, circuit: Circuit, Hs: list[Hamiltonian]) -> list[float]:
        psi = self.statevector(circuit.without_measurements())
        return [float(np.real(expval_statevector(psi, H))) for H in Hs]

    def __repr__(self):
        return f"<Backend {self.name}>"


# ------------------------------------------------------------------ helpers shared by adapters
def _group_basis(group: list[PauliTerm]) -> str:
    n = group[0].n_qubits
    basis = ["I"] * n
    for t in group:
        for q, c in enumerate(t.paulis):
            if c != "I":
                basis[q] = c
    return "".join(basis)


def apply_pauli_string(psi: np.ndarray, paulis: str) -> np.ndarray:
    """Apply tensor-product Pauli to big-endian statevector without building matrices."""
    n = len(paulis)
    t = psi.reshape([2] * n)
    for q, c in enumerate(paulis):
        if c == "I":
            continue
        t = np.moveaxis(t, q, 0)
        if c == "X":
            t = t[::-1]
        elif c == "Z":
            t = t * np.array([1, -1]).reshape([2] + [1] * (n - 1))
        elif c == "Y":
            t = t[::-1] * np.array([-1j, 1j]).reshape([2] + [1] * (n - 1))
        t = np.moveaxis(t, 0, q)
    return t.reshape(-1)


def expval_statevector(psi: np.ndarray, H: Hamiltonian) -> complex:
    if H.is_diagonal:
        return complex(np.dot(np.abs(psi) ** 2, H.diagonal()))
    acc = 0j
    for t in H.terms:
        acc += t.coef * np.vdot(psi, apply_pauli_string(psi, t.paulis))
    return acc


def little_to_big_endian(psi: np.ndarray, n: int) -> np.ndarray:
    """Reverse qubit order of a statevector (Qiskit/Qulacs -> our convention). Involutive."""
    return psi.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


def counts_reverse_keys(counts: Mapping[str, int]) -> dict[str, int]:
    return {k[::-1]: v for k, v in counts.items()}
