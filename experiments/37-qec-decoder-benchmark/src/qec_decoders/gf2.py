"""Dense GF(2) linear algebra on uint8 numpy arrays (sizes here are <= a few thousand columns).

Used for: CSS code dimension k = n - rank(H_X) - rank(H_Z), logical-operator bases, and the
uniform-random syndrome-consistent correction control (particular solution + uniform kernel
element), which needs a reusable row-reduction of the check matrix.
"""
from __future__ import annotations

import numpy as np


def rref(M: np.ndarray, track: bool = False):
    """Reduced row echelon form over GF(2).

    Returns (R, pivots) where R holds the `rank` non-zero rows, or (R, pivots, T) with the
    m x m transform T such that (T @ M) % 2 has R as its first `rank` rows (and zeros below).
    """
    M = (np.asarray(M) % 2).astype(np.uint8)
    rows, cols = M.shape
    if track:
        A = np.concatenate([M, np.eye(rows, dtype=np.uint8)], axis=1)
    else:
        A = M.copy()
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        if mask.any():
            A[mask] ^= A[r]
        pivots.append(c)
        r += 1
    if track:
        return A[:r, :cols], pivots, A[:, cols:]
    return A[:r], pivots


def rank(M: np.ndarray) -> int:
    return len(rref(M)[1])


def nullspace(M: np.ndarray) -> np.ndarray:
    """Basis (rows) of {x : M x = 0 mod 2}."""
    R, piv = rref(M)
    n = M.shape[1]
    pset = set(piv)
    free = [c for c in range(n) if c not in pset]
    B = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        B[i, f] = 1
        if piv:
            B[i, piv] = R[:, f]
    return B


def logical_basis(H_kernel: np.ndarray, H_row: np.ndarray) -> np.ndarray:
    """Rows spanning ker(H_kernel) modulo rowspace(H_row) (e.g. Z logicals: ker(H_X) / rs(H_Z))."""
    K = nullspace(H_kernel)
    cur = rref(H_row)[0]
    chosen = []
    for v in K:
        cand = np.vstack([cur, v[None, :]])
        R = rref(cand)[0]
        if R.shape[0] > cur.shape[0]:
            cur = R
            chosen.append(v)
    return np.array(chosen, dtype=np.uint8).reshape(len(chosen), H_kernel.shape[1])


class SyndromeSolver:
    """Solve H e = s (mod 2) for batches of syndromes; draw uniformly random solutions.

    A uniformly random element of the solution coset {e0 + k : k in ker H} is obtained by
    choosing the free (non-pivot) variables uniformly at random and back-substituting.
    """

    def __init__(self, H: np.ndarray):
        H = (np.asarray(H) % 2).astype(np.uint8)
        self.m, self.n = H.shape
        R, piv, T = rref(H, track=True)
        self.rank = len(piv)
        self.pivots = np.array(piv, dtype=np.int64)
        pset = set(piv)
        self.free = np.array([c for c in range(self.n) if c not in pset], dtype=np.int64)
        self.T = T.astype(np.float32)                       # m x m
        self.R_free = R[:, self.free].astype(np.float32)    # rank x n_free

    def random_solutions(self, S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        S = np.asarray(S, dtype=np.float32)
        y = (S @ self.T.T) % 2                               # N x m
        if self.rank < self.m and np.any(y[:, self.rank:]):
            raise ValueError("syndrome not in the column space of H")
        N = S.shape[0]
        E = np.zeros((N, self.n), dtype=np.uint8)
        U = rng.integers(0, 2, size=(N, self.free.size), dtype=np.uint8)
        E[:, self.free] = U
        E[:, self.pivots] = ((y[:, : self.rank] + U.astype(np.float32) @ self.R_free.T) % 2).astype(np.uint8)
        return E
