"""Quantum SimHash: hash bit h_P(x) = sign(<psi(x)|P|psi(x)>) for a random Pauli string P of
fixed weight w, computed exactly via `qcore` statevectors (`backend.expvals`, batched)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from qcore import Circuit, Hamiltonian
from qcore.backend import Backend

PAULI_LETTERS = ("X", "Y", "Z")


def random_pauli_strings(n_qubits: int, n_hashes: int, weight: int, rng: np.random.Generator) -> list[str]:
    """`n_hashes` iid random Pauli strings on `n_qubits`, each with exactly `weight`
    non-identity positions (uniform without replacement) and letters uniform in {X, Y, Z}."""
    if not (1 <= weight <= n_qubits):
        raise ValueError(f"weight={weight} must be in [1, n_qubits={n_qubits}]")
    strings = []
    for _ in range(n_hashes):
        support = rng.choice(n_qubits, size=weight, replace=False)
        letters = rng.choice(PAULI_LETTERS, size=weight)
        s = ["I"] * n_qubits
        for q, l in zip(support, letters):
            s[q] = l
        strings.append("".join(s))
    return strings


def paulis_to_hamiltonians(strings: Sequence[str]) -> list[Hamiltonian]:
    return [Hamiltonian([(1.0, s)]) for s in strings]


def sign_bits(values: np.ndarray) -> np.ndarray:
    """bit = 1 if value >= 0 else 0 (deterministic tie rule for exact zeros, e.g. |0...0>)."""
    return (np.asarray(values) >= 0.0).astype(np.int8)


def expvals_batched(backend: Backend, circuit: Circuit, Hs: Sequence[Hamiltonian], batch_size: int = 256) -> np.ndarray:
    """`backend.expvals` in chunks of <= `batch_size` observables per statevector (spec budget:
    K <= 256 observables per point per call)."""
    out: list[float] = []
    Hs = list(Hs)
    for i in range(0, len(Hs), batch_size):
        out.extend(backend.expvals(circuit, Hs[i:i + batch_size]))
    return np.asarray(out, dtype=float)


def quantum_hash_matrix(
    backend: Backend,
    feature_map: Callable[..., Circuit],
    angles: np.ndarray,
    reps: int,
    pauli_strings: Sequence[str],
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Hash bits + raw expectation values for every row of `angles` (N, n_qubits).
    Returns (bits (N, n_hashes) int8, vals (N, n_hashes) float)."""
    Hs = paulis_to_hamiltonians(pauli_strings)
    n = len(pauli_strings)
    N = len(angles)
    bits = np.zeros((N, n), dtype=np.int8)
    vals = np.zeros((N, n), dtype=float)
    for i in range(N):
        c = feature_map(angles[i], reps=reps)
        v = expvals_batched(backend, c, Hs, batch_size=batch_size)
        vals[i] = v
        bits[i] = sign_bits(v)
    return bits, vals


def quantum_hash_point(
    backend: Backend, feature_map: Callable[..., Circuit], x: np.ndarray, reps: int, pauli_strings: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    c = feature_map(x, reps=reps)
    v = expvals_batched(backend, c, paulis_to_hamiltonians(pauli_strings))
    return sign_bits(v), v
