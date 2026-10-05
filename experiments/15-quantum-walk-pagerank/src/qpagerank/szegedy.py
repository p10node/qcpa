"""Szegedy quantum walk on the Google matrix, simulated classically.

Nothing here is a quantum circuit.  The walk operator W = S(2Pi - I) lives on the
N^2-dimensional edge space of an N-node graph; we never build it (except in
`explicit_walk_operator`, used only by the unit tests) and we never decompose it into
gates.  The state is stored as an N x N amplitude array psi[i, j] and W is applied as
O(N^2) (dense) or O(|E|) (sparse) numpy/scipy linear algebra.  This is the
quantum-inspired / simulation regime; see README sections 3 and 6.

Conventions
-----------
A[i, j] > 0            edge i -> j (row = source)
d_i = sum_j A[i, j]    out-degree
P[j, i] = A[i, j]/d_i  column-stochastic transition matrix (column i = where i goes)
G = alpha P + (1-alpha) J/N     Google matrix, also column-stochastic
|psi_i> = |i> (x) sum_j sqrt(G_ji) |j>,  Pi = sum_i |psi_i><psi_i|,  S = swap,
W = S (2 Pi - I).

Acting on psi[i, j]:
  (2 Pi - I):  psi[i, :] <- 2 sqrt(G[:, i]) (sqrt(G[:, i]) . psi[i, :]) - psi[i, :]
  S:           psi <- psi.T
We store R[i, j] := sqrt(G_ji), so row i of R is sqrt(G[:, i]) and the reflection is
  c = (R * psi).sum(axis=1);  psi <- 2 c[:, None] * R - psi.
The swap is applied lazily by flipping an orientation flag, which avoids an N^2 copy
per step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

ALPHA = 0.85
DENSE_MAX_N = 1500          # dense regime cap (N^2 doubles per amplitude array)


# --------------------------------------------------------------------------- matrices
def dense_google_matrix(A, alpha: float = ALPHA, dangling: str = "uniform") -> np.ndarray:
    """Column-stochastic Google matrix G = alpha P + (1-alpha) J/N as a dense array."""
    A = A.toarray() if sp.issparse(A) else np.asarray(A, dtype=float)
    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    d = A.sum(axis=1)
    P = np.zeros((N, N))
    live = d > 0
    if live.any():
        P[:, live] = (A[live] / d[live, None]).T
    dead = np.flatnonzero(~live)
    if dead.size:
        if dangling == "uniform":          # standard Google fix: dangling node -> uniform
            P[:, dead] = 1.0 / N
        elif dangling == "selfloop":       # sparsity-preserving fix (used by the sparse regime)
            P[dead, dead] = 1.0
        else:
            raise ValueError(f"unknown dangling policy {dangling!r}")
    if alpha == 1.0:
        return P
    return alpha * P + (1.0 - alpha) / N


def sparse_transition(A, dangling: str = "selfloop") -> sp.csr_matrix:
    """Column-stochastic P (alpha = 1, no teleportation) kept sparse.

    Teleportation is *not* separable here: sqrt(alpha P_ji + (1-alpha)/N) is not a sum of
    a sparse term and a rank-one term, so the sqrt of a dense G cannot be applied in
    O(|E|).  The sparse regime therefore runs the plain Szegedy walk on P.
    """
    A = sp.csr_matrix(A, dtype=float)
    N = A.shape[0]
    d = np.asarray(A.sum(axis=1)).ravel()
    dead = np.flatnonzero(d == 0)
    if dead.size and dangling != "selfloop":
        raise ValueError("sparse regime only supports dangling='selfloop'")
    inv = np.zeros(N)
    inv[d > 0] = 1.0 / d[d > 0]
    P = (sp.diags(inv) @ A).T.tocsr()
    if dead.size:
        P = (P + sp.csr_matrix((np.ones(dead.size), (dead, dead)), shape=(N, N))).tocsr()
    P.sum_duplicates()
    P.eliminate_zeros()
    return P


def n_dangling(A) -> int:
    d = np.asarray(sp.csr_matrix(A, dtype=float).sum(axis=1)).ravel()
    return int((d == 0).sum())


# --------------------------------------------------------------------------- walkers
@dataclass
class DenseWalk:
    """Szegedy walk driven by a dense column-stochastic matrix (any alpha).  O(N^2)/step."""
    R: np.ndarray
    RT: np.ndarray
    N: int
    work: int

    @classmethod
    def from_matrix(cls, G) -> "DenseWalk":
        G = np.asarray(G, dtype=float)
        if G.shape[0] > DENSE_MAX_N:
            raise ValueError(f"dense regime capped at N={DENSE_MAX_N}, got {G.shape[0]}")
        R = np.ascontiguousarray(np.sqrt(G.T))          # R[i, j] = sqrt(G_ji)
        return cls(R=R, RT=np.ascontiguousarray(R.T), N=G.shape[0], work=G.shape[0] ** 2)

    # state = (phi, transposed); phi is psi if not transposed else psi.T
    def start(self):
        return (self.R / np.sqrt(self.N), False)

    def advance(self, state):
        phi, tr = state
        if not tr:
            c = np.einsum("ij,ij->i", self.R, phi)      # c_i = sqrt(G[:, i]) . psi[i, :]
            phi = (2.0 * c)[:, None] * self.R - phi
        else:
            c = np.einsum("ij,ij->j", self.RT, phi)
            phi = (2.0 * c)[None, :] * self.RT - phi
        return (phi, not tr)                            # flag flip == swap S

    def measure(self, state):
        """I_q(i) = sum_j |psi[j, i]|^2 (marginal of the second register)."""
        phi, tr = state
        sq = phi * phi
        return sq.sum(axis=1) if tr else sq.sum(axis=0)


@dataclass
class SparseWalk:
    """Plain Szegedy walk on a sparse column-stochastic P (alpha = 1).  O(|E|)/step.

    The amplitude support is E union E^T and is invariant under W, so the state is a flat
    array over that fixed pattern; the swap S is a precomputed permutation of it.
    """
    r: np.ndarray            # sqrt(P_ji) laid out on the union pattern (0 where absent)
    ui: np.ndarray           # row index of each pattern entry
    uj: np.ndarray           # column index of each pattern entry
    perm: np.ndarray         # (i, j) -> (j, i)
    N: int
    work: int

    @classmethod
    def from_matrix(cls, P) -> "SparseWalk":
        P = sp.csr_matrix(P, dtype=float)
        P.sum_duplicates()
        N = P.shape[0]
        Rc = sp.coo_matrix(P.T)                          # R[i, j] = P[j, i] = sqrt-able
        rows = Rc.row.astype(np.int64)
        cols = Rc.col.astype(np.int64)
        keys = rows * N + cols
        union = np.unique(np.concatenate([keys, cols * N + rows]))
        r = np.zeros(union.size)
        r[np.searchsorted(union, keys)] = np.sqrt(Rc.data)
        ui = union // N
        uj = union - ui * N
        perm = np.searchsorted(union, uj * N + ui)
        return cls(r=r, ui=ui, uj=uj, perm=perm, N=N, work=int(union.size))

    def start(self):
        return self.r / np.sqrt(self.N)

    def advance(self, psi):
        c = np.bincount(self.ui, weights=self.r * psi, minlength=self.N)
        return (2.0 * c[self.ui] * self.r - psi)[self.perm]

    def measure(self, psi):
        return np.bincount(self.uj, weights=psi * psi, minlength=self.N)


# --------------------------------------------------------------------------- driver
def run_walk(walker, T: int, checkpoints=()) -> dict:
    """Time-average the instantaneous quantum PageRank over t = 1 .. T.

    Returns mean I_q, its standard deviation over time, running means at `checkpoints`,
    and the wall-clock of the walk itself.
    """
    cps = sorted({t for t in checkpoints if 1 <= t <= T})
    state = walker.start()
    N = walker.N
    s = np.zeros(N)
    s2 = np.zeros(N)
    out_cp: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    for t in range(1, T + 1):
        state = walker.advance(state)
        q = walker.measure(state)
        s += q
        s2 += q * q
        if cps and t == cps[0]:
            out_cp[t] = s / t
            cps.pop(0)
    elapsed = time.perf_counter() - t0
    mean = s / T
    std = np.sqrt(np.maximum(s2 / T - mean * mean, 0.0))
    return {"mean": mean, "std": std, "checkpoints": out_cp, "time_s": elapsed,
            "T": T, "steps_per_s": T / elapsed if elapsed > 0 else float("inf")}


def quantum_pagerank_dense(A, alpha: float = ALPHA, T: int = 1000,
                           dangling: str = "uniform", checkpoints=()) -> dict:
    G = dense_google_matrix(A, alpha=alpha, dangling=dangling)
    return run_walk(DenseWalk.from_matrix(G), T, checkpoints)


def quantum_pagerank_sparse(A, T: int = 1000, checkpoints=()) -> dict:
    P = sparse_transition(A, dangling="selfloop")
    return run_walk(SparseWalk.from_matrix(P), T, checkpoints)


# --------------------------------------------------------------------------- tests only
def explicit_walk_operator(G) -> np.ndarray:
    """Build W = S(2 Pi - I) as an N^2 x N^2 matrix.  Only for unitarity checks (N <= 5)."""
    G = np.asarray(G, dtype=float)
    N = G.shape[0]
    R = np.sqrt(G.T)
    Psi = np.zeros((N * N, N))
    for i in range(N):
        Psi[i * N:(i + 1) * N, i] = R[i]        # |psi_i> in the |i>|j> -> i*N+j basis
    Pi = Psi @ Psi.T
    k = np.arange(N * N)
    swap = (k % N) * N + (k // N)
    S = np.zeros((N * N, N * N))
    S[swap, k] = 1.0
    return S @ (2.0 * Pi - np.eye(N * N))
