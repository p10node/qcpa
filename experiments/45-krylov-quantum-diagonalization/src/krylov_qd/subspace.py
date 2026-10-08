"""Projected Hamiltonian in a configuration subspace and its lowest eigenpair (the SKQD / SQD classical step).

For a set S of configurations (after the symmetry filter and canonicalisation of `SpinModel.prepare`), the projected
matrix is H_S[a, b] = ⟨x_a|H|x_b⟩ (TFIM: between flip-symmetric states). Each row costs O(n) matrix elements and one
binary search per element, so assembling it is O(|S| n log |S|). The lowest eigenvalue is a variational upper bound on
the ground energy of the sector: E_S ≥ E_0 for every S, with equality when S contains the ground state's support.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .models import U64, SpinModel


def basis_from(model: SpinModel, configs: np.ndarray, prepared: bool = False) -> np.ndarray:
    x = np.asarray(configs, dtype=U64)
    if not prepared:
        x = model.prepare(x)
    return np.unique(x)


def projected_hamiltonian(model: SpinModel, basis: np.ndarray, symmetric: bool = True) -> sp.csr_matrix:
    """Sparse H restricted to the sorted unique `basis`. symmetric=False ignores the Z2 reduction (TFIM full space)."""
    basis = np.asarray(basis, dtype=U64)
    N = basis.size
    diag = model.diagonal(basis)
    T, C = model.offdiag(basis)
    if symmetric and model.z2:
        T = model.canon(T)
    idx = np.searchsorted(basis, T)
    idx_c = np.minimum(idx, N - 1)
    found = (basis[idx_c] == T) & (C != 0)
    rows = np.broadcast_to(np.arange(N)[:, None], T.shape)[found]
    H = sp.coo_matrix((C[found], (rows, idx_c[found])), shape=(N, N)).tocsr()
    return (H + sp.diags(diag)).tocsr()


def lowest(H: sp.spmatrix, v0: np.ndarray | None = None, tol: float = 1e-10) -> tuple[float, np.ndarray]:
    N = H.shape[0]
    if N <= 600:
        w, V = np.linalg.eigh(H.toarray())
        return float(w[0]), V[:, 0]
    w, V = eigsh(H, k=1, which="SA", v0=v0, tol=tol, ncv=min(N, 32), maxiter=20 * N)
    return float(w[0]), V[:, 0]


def subspace_energy(model: SpinModel, configs: np.ndarray, prepared: bool = False, return_vec: bool = False):
    """Lowest eigenvalue of H projected onto span(configs) (filtered + canonicalised unless prepared=True)."""
    basis = basis_from(model, configs, prepared)
    if basis.size == 0:
        return (np.nan, basis, None) if return_vec else np.nan
    E, v = lowest(projected_hamiltonian(model, basis))
    return (E, basis, v) if return_vec else E


def distinct_in_order(x: np.ndarray) -> np.ndarray:
    """Distinct values of x in order of first appearance."""
    x = np.asarray(x)
    if x.size == 0:
        return x
    _, first = np.unique(x, return_index=True)
    return x[np.sort(first)]


def occupations(model: SpinModel, basis: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """⟨n_q⟩ = P(bit q = 1) of the subspace ground state (TFIM: of the flip-symmetrised state, i.e. 1/2)."""
    p = np.abs(vec) ** 2
    occ = (model.bits(basis).astype(float) * p[:, None]).sum(axis=0) / p.sum()
    return 0.5 * np.ones(model.n) if model.z2 else occ


def recover_configurations(model: SpinModel, raw: np.ndarray, occ: np.ndarray, rng: np.random.Generator,
                           eps: float = 0.01) -> np.ndarray:
    """SQD-style configuration recovery (Robledo-Moreno et al., arXiv:2405.05068) for the U(1) sector: a sample with
    the wrong Hamming weight k gets |k − n_up| bits flipped, chosen without replacement with probability ∝
    |b_q − ⟨n_q⟩| + eps (flip the bits that disagree most with the current occupation estimate). In-sector samples are
    returned unchanged. For a Z2 model there is nothing to recover. It is a heuristic repair — README §5.2 reports it
    separately from the raw filter."""
    x = np.asarray(raw, dtype=U64)
    if model.kind != "xxz":
        return x
    ok = model.sector_ok(x)
    if ok.all():
        return x
    bad = x[~ok]
    B = model.bits(bad).astype(np.int8)
    k = B.sum(axis=1)
    for r in range(B.shape[0]):
        d = int(k[r]) - model.n_up
        cand = np.flatnonzero(B[r] == (1 if d > 0 else 0))
        w = np.abs(B[r, cand] - occ[cand]) + eps
        flip = rng.choice(cand, size=abs(d), replace=False, p=w / w.sum())
        B[r, flip] ^= 1
    out = x.copy()
    out[~ok] = model.from_bits(B)
    return out
