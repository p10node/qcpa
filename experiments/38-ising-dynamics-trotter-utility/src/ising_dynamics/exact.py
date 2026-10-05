"""Exact references: continuous-time evolution exp(−iHt)|0…0⟩ by `scipy.sparse.linalg.expm_multiply` on the sparse
TFIM Hamiltonian (n ≤ 16 here), statevectors of the circuits from a qcore backend, Z-basis observables from the
probability vector, fidelities and Schmidt spectra across a cut (entanglement entropy and the exact lower bound
χ_ε on the bond dimension any MPS needs for fidelity ≥ 1 − ε at that cut).

Conventions: big-endian statevectors (qubit 0 = most significant bit), as everywhere in qcore."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .lattices import Lattice

_X = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))


def _z_diag(n: int, qubits) -> np.ndarray:
    idx = np.arange(2 ** n)
    d = np.ones(2 ** n)
    for q in qubits:
        d *= 1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1)
    return d


def _x_on(n: int, q: int) -> sp.csr_matrix:
    left = sp.identity(2 ** q, format="csr", dtype=complex)
    right = sp.identity(2 ** (n - q - 1), format="csr", dtype=complex)
    return sp.kron(sp.kron(left, _X, format="csr"), right, format="csr")


def tfim_sparse(lat: Lattice, J: float, h: float) -> sp.csr_matrix:
    n = lat.n
    diag = np.zeros(2 ** n)
    for i, j in lat.edges:
        diag -= J * _z_diag(n, (i, j))
    H = sp.diags(diag.astype(complex), format="csr")
    for q in range(n):
        H = H - h * _x_on(n, q)
    return H.tocsr()


def psi0(n: int) -> np.ndarray:
    v = np.zeros(2 ** n, dtype=complex)
    v[0] = 1.0
    return v


def evolve(H: sp.csr_matrix, psi: np.ndarray, t: float) -> np.ndarray:
    return expm_multiply(-1j * t * H, psi)


# ---------------------------------------------------------------- observables from |psi|^2
def probs(psi: np.ndarray) -> np.ndarray:
    p = np.abs(psi) ** 2
    return p / p.sum()


def all_z(p: np.ndarray, n: int) -> np.ndarray:
    """⟨Z_q⟩ for every qubit from the probability vector."""
    out = np.empty(n)
    for q in range(n):
        t = p.reshape(2 ** q, 2, -1).sum(axis=(0, 2))
        out[q] = t[0] - t[1]
    return out


def zz(p: np.ndarray, n: int, i: int, j: int) -> float:
    return float(p @ _z_diag(n, (i, j)))


def observables(psi: np.ndarray, lat: Lattice) -> dict:
    p = probs(psi)
    z = all_z(p, lat.n)
    return {"z_bulk": float(z[lat.bulk]), "m": float(z.mean()), "zz_bulk": zz(p, lat.n, *lat.bulk_edge)}


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


# ---------------------------------------------------------------- entanglement across a cut
def schmidt_weights(psi: np.ndarray, n: int, cut: int | None = None) -> np.ndarray:
    k = n // 2 if cut is None else cut
    s = np.linalg.svd(psi.reshape(2 ** k, 2 ** (n - k)), compute_uv=False)
    lam = s ** 2
    return lam / lam.sum()


def entropy_bits(lam: np.ndarray) -> float:
    lam = lam[lam > 1e-16]
    return float(-(lam * np.log2(lam)).sum())


def chi_eps(lam: np.ndarray, eps: float) -> int:
    """Smallest number of Schmidt values whose weight is ≥ 1 − ε: an MPS with bond dimension below this at the cut
    cannot have fidelity ≥ 1 − ε with the state (Eckart–Young)."""
    lam = np.sort(lam)[::-1]
    c = np.cumsum(lam)
    return int(np.searchsorted(c, (1.0 - eps) * c[-1]) + 1)
