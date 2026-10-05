"""Matrix-product-operator (MPO / tensor-train) factorisation of a dense weight matrix.

Quantum-inspired, but strictly classical: the only thing borrowed from quantum many-body
physics is the tensor-network toolchain (TT-SVD, Oseledets, SIAM J. Sci. Comput. 33(5), 2011;
MPO representation of operators).  No qubits, no simulator, no qcore backend.

Conventions
-----------
A weight matrix ``W`` has shape ``(m, n)`` and acts as ``y = W @ x`` (``x`` has ``n`` entries).
``out_dims = (m_1, ..., m_d)`` factorises the row (output) index, ``in_dims = (n_1, ..., n_d)``
factorises the column (input) index.  ``W`` is zero-padded to ``(prod(out_dims), prod(in_dims))``
when the true sizes do not factorise exactly.

A core has shape ``(r_{k}, m_k, n_k, r_{k+1})`` with ``r_0 = r_d = 1``:

    W[(m_1..m_d), (n_1..n_d)] = sum_{r_1..r_{d-1}} A^1[1,m_1,n_1,r_1] ... A^d[r_{d-1},m_d,n_d,1]
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

__all__ = [
    "factorise_pow2", "choose_factorisation", "matrix_to_mpo", "mpo_to_matrix",
    "mpo_num_params", "mpo_bond_dims", "mpo_svd_truncation_error", "mpo_flops",
    "mpo_matvec", "MPOLinear", "random_mpo", "mpo_core_grads",
]


# --------------------------------------------------------------------------------------
# index factorisation
# --------------------------------------------------------------------------------------
def factorise_pow2(n: int, d: int) -> tuple[int, ...]:
    """Split ``n`` into ``d`` power-of-two factors, padding ``n`` up to the next power of two.

    The exponent ``e = ceil(log2(n))`` is distributed as evenly as possible, smallest first,
    e.g. ``factorise_pow2(256, 3) -> (4, 8, 8)``, ``factorise_pow2(10, 3) -> (2, 2, 4)``.
    """
    if n < 1 or d < 1:
        raise ValueError("n and d must be >= 1")
    e = max(0, math.ceil(math.log2(n)))
    base, rem = divmod(e, d)
    exps = [base] * d
    for i in range(rem):                       # put the extra factors of 2 at the back
        exps[d - 1 - i] += 1
    return tuple(1 << x for x in exps)


def choose_factorisation(m: int, n: int, d: int | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Default (out_dims, in_dims) for a weight matrix of shape (m, n)."""
    if d is None:
        d = 3 if max(m, n) <= 512 else 4
    return factorise_pow2(m, d), factorise_pow2(n, d)


# --------------------------------------------------------------------------------------
# TT-SVD
# --------------------------------------------------------------------------------------
def _pad_and_reshape(W: np.ndarray, out_dims, in_dims) -> np.ndarray:
    m, n = W.shape
    M, N = int(np.prod(out_dims)), int(np.prod(in_dims))
    if M < m or N < n:
        raise ValueError(f"factorisation {out_dims}x{in_dims} too small for W{W.shape}")
    Wp = np.zeros((M, N), dtype=float)
    Wp[:m, :n] = W
    d = len(out_dims)
    T = Wp.reshape(*out_dims, *in_dims)
    perm = []
    for k in range(d):
        perm += [k, d + k]                     # interleave (m_1, n_1, m_2, n_2, ...)
    return np.ascontiguousarray(T.transpose(perm))


def matrix_to_mpo(W: np.ndarray, in_dims, out_dims, chi: int | float = np.inf,
                  rtol: float = 0.0) -> list[np.ndarray]:
    """TT-SVD of ``W`` (Oseledets 2011) with bond dimension capped at ``chi``.

    ``in_dims`` factorises the column index, ``out_dims`` the row index (same length ``d``).
    With ``chi = inf`` and ``rtol = 0`` the factorisation is exact up to float round-off.
    """
    in_dims, out_dims = tuple(int(v) for v in in_dims), tuple(int(v) for v in out_dims)
    if len(in_dims) != len(out_dims):
        raise ValueError("in_dims and out_dims must have the same length")
    d = len(in_dims)
    T = _pad_and_reshape(W, out_dims, in_dims)
    sizes = [out_dims[k] * in_dims[k] for k in range(d)]
    cores: list[np.ndarray] = []
    C = T.reshape(sizes[0], -1)
    r_prev = 1
    for k in range(d - 1):
        C = C.reshape(r_prev * sizes[k], -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        r = int(min(chi, len(S))) if np.isfinite(chi) else len(S)
        if rtol > 0 and len(S):                # optional relative-energy cut
            keep = int(np.searchsorted(np.cumsum(S[::-1] ** 2)[::-1] <= (rtol * np.linalg.norm(S)) ** 2, True))
            r = max(1, min(r, max(1, keep)))
        r = max(1, r)
        cores.append(U[:, :r].reshape(r_prev, out_dims[k], in_dims[k], r))
        C = S[:r, None] * Vt[:r]
        r_prev = r
    cores.append(C.reshape(r_prev, out_dims[d - 1], in_dims[d - 1], 1))
    return cores


def mpo_to_matrix(cores, m: int | None = None, n: int | None = None) -> np.ndarray:
    """Contract the cores back into a dense matrix, cropped to ``(m, n)`` if given."""
    c0 = cores[0]
    T = c0.reshape(c0.shape[1], c0.shape[2], c0.shape[3])     # (M_acc, N_acc, r)
    for core in cores[1:]:
        T = np.einsum("ijr,rpqs->ipjqs", T, core, optimize=True)
        T = T.reshape(T.shape[0] * T.shape[1], T.shape[2] * T.shape[3], T.shape[4])
    W = T[:, :, 0]
    if m is not None or n is not None:
        W = W[: (m if m is not None else W.shape[0]), : (n if n is not None else W.shape[1])]
    return W


def mpo_num_params(cores) -> int:
    """Number of scalars stored by the MPO = sum_k r_k * m_k * n_k * r_{k+1}."""
    return int(sum(int(np.prod(c.shape)) for c in cores))


def mpo_bond_dims(cores) -> list[int]:
    """Internal bond dimensions r_1 .. r_{d-1}."""
    return [int(c.shape[3]) for c in cores[:-1]]


def mpo_svd_truncation_error(W: np.ndarray, cores) -> float:
    """Relative Frobenius error ||W - mpo_to_matrix(cores)||_F / ||W||_F."""
    W_hat = mpo_to_matrix(cores, *W.shape)
    den = np.linalg.norm(W)
    return float(np.linalg.norm(W - W_hat) / den) if den > 0 else 0.0


def mpo_flops(cores, batch: int = 1) -> int:
    """Multiply-add FLOPs (2 per MAC) of the sequential core contraction for ``batch`` inputs.

    Step k contracts core ``A^k`` (r_k, m_k, n_k, r_{k+1}) against the partially contracted
    input, costing ``2 * B * (prod_{j<k} m_j) * r_k * n_k * (prod_{j>k} n_j) * m_k * r_{k+1}``.
    For d = 1 this reduces to the dense cost 2*m*n.
    """
    d = len(cores)
    m_acc = 1
    n_rest = int(np.prod([c.shape[2] for c in cores]))
    total = 0
    for k, c in enumerate(cores):
        r_l, m_k, n_k, r_r = c.shape
        n_rest //= n_k
        total += 2 * batch * m_acc * r_l * n_k * n_rest * m_k * r_r
        m_acc *= m_k
    return int(total)


def dense_flops(m: int, n: int, batch: int = 1) -> int:
    return int(2 * batch * m * n)


# --------------------------------------------------------------------------------------
# contraction with an input vector/batch
# --------------------------------------------------------------------------------------
def mpo_matvec(cores, x: np.ndarray, m: int | None = None) -> np.ndarray:
    """``y = W @ x`` evaluated by contracting the cores, never forming ``W``.

    ``x`` has shape ``(B, n)`` (or ``(n,)``); it is zero-padded to ``prod(n_k)``.
    The result is cropped to ``m`` rows if given.
    """
    single = x.ndim == 1
    X = x[None, :] if single else x
    B = X.shape[0]
    in_dims = [c.shape[2] for c in cores]
    N = int(np.prod(in_dims))
    if X.shape[1] < N:
        Xp = np.zeros((B, N), dtype=float)
        Xp[:, : X.shape[1]] = X
    else:
        Xp = X[:, :N]
    T = Xp.reshape(B, 1, N)                    # (rows_acc*B, r, n_rest)
    rows = B
    for k, c in enumerate(cores):
        r_l, m_k, n_k, r_r = c.shape
        n_rest = T.shape[2] // n_k
        T = T.reshape(rows, r_l, n_k, n_rest)
        T = np.einsum("brnR,rmns->bmsR", T, c, optimize=True)   # (rows, m_k, r_r, n_rest)
        rows = rows * m_k
        T = T.reshape(rows, r_r, n_rest)
    Y = T.reshape(B, -1)
    if m is not None:
        Y = Y[:, :m]
    return Y[0] if single else Y


@dataclass
class MPOLinear:
    """Linear layer whose weight matrix is stored as an MPO.  ``y = W x + b``."""
    cores: list[np.ndarray]
    m: int
    n: int
    bias: np.ndarray | None = None

    @classmethod
    def from_matrix(cls, W, chi, in_dims=None, out_dims=None, bias=None, d=None):
        m, n = W.shape
        if in_dims is None or out_dims is None:
            out_dims, in_dims = choose_factorisation(m, n, d)
        return cls(matrix_to_mpo(W, in_dims, out_dims, chi), m, n, bias)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = mpo_matvec(self.cores, x, self.m)
        return y if self.bias is None else y + self.bias

    def matrix(self) -> np.ndarray:
        return mpo_to_matrix(self.cores, self.m, self.n)

    def num_params(self) -> int:
        return mpo_num_params(self.cores)

    def flops(self, batch: int = 1) -> int:
        return mpo_flops(self.cores, batch)

    def bond_dims(self) -> list[int]:
        return mpo_bond_dims(self.cores)


def random_mpo(cores_like, rng, W_ref: np.ndarray | None = None) -> list[np.ndarray]:
    """Control: Gaussian cores with the same shapes, rescaled to match ||W_ref||_F."""
    cores = [rng.standard_normal(c.shape) / np.sqrt(c.shape[0] * c.shape[3]) for c in cores_like]
    if W_ref is not None:
        W_hat = mpo_to_matrix(cores, *W_ref.shape)
        nh = np.linalg.norm(W_hat)
        if nh > 0:
            s = (np.linalg.norm(W_ref) / nh) ** (1.0 / len(cores))
            cores = [c * s for c in cores]
    return cores


# --------------------------------------------------------------------------------------
# gradients w.r.t. the cores (exact, via left/right environments)
# --------------------------------------------------------------------------------------
def _left_env(cores, k):
    """Contraction of cores[0:k] -> (M_left, N_left, r_k); identity (1,1,1) for k = 0."""
    if k == 0:
        return np.ones((1, 1, 1))
    c0 = cores[0]
    T = c0.reshape(c0.shape[1], c0.shape[2], c0.shape[3])
    for core in cores[1:k]:
        T = np.einsum("ijr,rpqs->ipjqs", T, core, optimize=True)
        T = T.reshape(T.shape[0] * T.shape[1], T.shape[2] * T.shape[3], T.shape[4])
    return T


def _right_env(cores, k):
    """Contraction of cores[k+1:] -> (r_{k+1}, M_right, N_right); (1,1,1) at the last core."""
    d = len(cores)
    if k == d - 1:
        return np.ones((1, 1, 1))
    cl = cores[d - 1]
    T = cl.reshape(cl.shape[0], cl.shape[1], cl.shape[2])          # (r, M_acc, N_acc)
    for core in reversed(cores[k + 1: d - 1]):
        T = np.einsum("rpqs,sij->rpiqj", core, T, optimize=True)
        T = T.reshape(T.shape[0], T.shape[1] * T.shape[2], T.shape[3] * T.shape[4])
    return T


def _all_left_envs(cores):
    """[L_0, ..., L_{d-1}] built incrementally (L_k contracts cores[0:k])."""
    envs = [np.ones((1, 1, 1))]
    T = envs[0]
    for core in cores[:-1]:
        T = np.einsum("ijr,rpqs->ipjqs", T, core, optimize=True)
        T = T.reshape(T.shape[0] * T.shape[1], T.shape[2] * T.shape[3], T.shape[4])
        envs.append(T)
    return envs


def _all_right_envs(cores):
    """[R_0, ..., R_{d-1}] built incrementally (R_k contracts cores[k+1:])."""
    d = len(cores)
    envs = [None] * d
    T = np.ones((1, 1, 1))
    envs[d - 1] = T
    for k in range(d - 2, -1, -1):
        T = np.einsum("rpqs,sij->rpiqj", cores[k + 1], T, optimize=True)
        T = T.reshape(T.shape[0], T.shape[1] * T.shape[2], T.shape[3] * T.shape[4])
        envs[k] = T
    return envs


def mpo_core_grads(cores, G: np.ndarray, m: int, n: int) -> list[np.ndarray]:
    """dL/dA^k for every core, given ``G = dL/dW`` with ``W`` of shape (m, n).

    The MPO is multilinear in the cores, so dL/dA^k = <G, L_k (.) R_k> with the left/right
    environments contracted around slot k.  ``G`` is zero-padded to the factorised shape.
    """
    out_dims = [c.shape[1] for c in cores]
    in_dims = [c.shape[2] for c in cores]
    M, N = int(np.prod(out_dims)), int(np.prod(in_dims))
    Gp = np.zeros((M, N))
    Gp[:m, :n] = G[:m, :n]
    d = len(cores)
    lefts = [_left_env(cores, k) for k in range(d)] if d < 3 else _all_left_envs(cores)
    rights = [_right_env(cores, k) for k in range(d)] if d < 3 else _all_right_envs(cores)
    grads = []
    for k in range(d):
        L = lefts[k]                            # (ML, NL, r_l)
        R = rights[k]                           # (r_r, MR, NR)
        ML, NL = L.shape[0], L.shape[1]
        MR, NR = R.shape[1], R.shape[2]
        m_k, n_k = out_dims[k], in_dims[k]
        G6 = Gp.reshape(ML, m_k, MR, NL, n_k, NR)
        grads.append(np.einsum("aibcjd,acr,sbd->rijs", G6, L, R, optimize=True))
    return grads


def timed_matrix_to_mpo(W, in_dims, out_dims, chi):
    """(cores, seconds) - wall-clock of the compression itself."""
    t = time.perf_counter()
    cores = matrix_to_mpo(W, in_dims, out_dims, chi)
    return cores, time.perf_counter() - t
