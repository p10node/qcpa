"""Fidelity kernel and projected quantum kernel, both built from batched statevectors /
single-qubit expectation values (one `backend.expvals` call per circuit, not 3n calls)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

from qcore import Circuit, Hamiltonian
from qcore.backend import Backend


def build_circuits(X: np.ndarray, feature_map: Callable[..., Circuit], reps: int, bandwidth: float) -> list[Circuit]:
    return [feature_map(x, reps=reps, bandwidth=bandwidth) for x in X]


def statevectors(backend: Backend, circuits: list[Circuit]) -> np.ndarray:
    return np.array([backend.statevector(c) for c in circuits])


def fidelity_kernel(psi_a: np.ndarray, psi_b: np.ndarray) -> np.ndarray:
    """K[i, j] = |<psi_a_i | psi_b_j>|^2, built from one matmul (Psi_a Psi_b^dagger)."""
    overlaps = psi_a @ psi_b.conj().T
    K = np.abs(overlaps) ** 2
    return np.real(K)


def single_qubit_paulis(n_qubits: int) -> list[Hamiltonian]:
    """3n single-qubit Hamiltonians X_k, Y_k, Z_k (k=0..n-1), ordered [X0,Y0,Z0,X1,Y1,Z1,...]."""
    Hs = []
    for k in range(n_qubits):
        for P in "XYZ":
            s = ["I"] * n_qubits
            s[k] = P
            Hs.append(Hamiltonian([(1.0, "".join(s))]))
    return Hs


def projected_features(backend: Backend, circuits: list[Circuit], n_qubits: int) -> np.ndarray:
    """Per-sample reduced single-qubit Bloch vectors, shape (n_samples, 3n): columns
    [<X0>,<Y0>,<Z0>,<X1>,<Y1>,<Z1>,...]."""
    Hs = single_qubit_paulis(n_qubits)
    return np.array([backend.expvals(c, Hs) for c in circuits])


def projected_kernel(feats_a: np.ndarray, feats_b: np.ndarray, gamma_p: float) -> np.ndarray:
    """K_pq(x,y) = exp(-gamma_p * sum_k ||rho_k(x)-rho_k(y)||_F^2).

    For single-qubit density matrices rho = (I + r.sigma)/2, ||rho(x)-rho(y)||_F^2 = 0.5*||r_x-r_y||^2
    (trace orthogonality of Paulis), so summed over qubits this is exactly 0.5 times the squared
    Euclidean distance between the (3n)-dim Bloch-vector feature vectors -- an RBF kernel in that space.
    """
    d2 = euclidean_distances(feats_a, feats_b, squared=True)
    return np.exp(-gamma_p * 0.5 * d2)


def median_heuristic_gamma(X: np.ndarray) -> float:
    """Classical RBF-kernel bandwidth via the median pairwise squared-distance heuristic."""
    d2 = euclidean_distances(X, X, squared=True)
    iu = np.triu_indices_from(d2, k=1)
    med = np.median(d2[iu])
    med = med if med > 0 else 1.0
    return float(1.0 / med)
