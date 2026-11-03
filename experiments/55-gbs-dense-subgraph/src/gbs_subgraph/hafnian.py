"""Hafnians, written from scratch (no thewalrus).

Three independent algorithms:

* ``haf_bruteforce``   explicit enumeration of the (n-1)!! perfect matchings (reference for tests).
* ``all_principal_hafnians``  subset dynamic programme over all 2^n principal submatrices at once:
  haf(A_S) = sum_{j in S, j > i} A_ij haf(A_{S - {i, j}}),  i = min(S)  (first-row expansion, memoised).
  O(n 2^n) for *every* subset together -- this is what makes the exact GBS distribution cheap at n <= 22.
* ``haf_power_trace``  Björklund, Gupt & Quesada (2019) power-trace / inclusion-exclusion formula,
  haf(A) = sum_{Z subset [m]} (-1)^{m-|Z|} [eta^m] det(I - eta (A X)_Z)^{-1/2},  X = [[0, I], [I, 0]],
  O(n^3 2^{n/2}) for one 2m x 2m matrix; used for the cost-vs-n curve.

The diagonal of A never enters (loop hafnian is not needed: no displacement, no self-loops).
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np


# --------------------------------------------------------------------------- brute force
def perfect_matchings(idx: tuple[int, ...]):
    """Yield every perfect matching of the index tuple as a list of pairs."""
    if not idx:
        yield []
        return
    i, rest = idx[0], idx[1:]
    for p, j in enumerate(rest):
        for m in perfect_matchings(rest[:p] + rest[p + 1:]):
            yield [(i, j)] + m


def haf_bruteforce(A) -> complex | float:
    A = np.asarray(A)
    n = A.shape[0]
    if n == 0:
        return 1.0
    if n % 2:
        return 0.0
    tot = 0
    for m in perfect_matchings(tuple(range(n))):
        prod = 1
        for i, j in m:
            prod = prod * A[i, j]
        tot = tot + prod
    return tot


# --------------------------------------------------------------------------- subset DP (all principal hafnians)
def popcount(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.asarray(x, dtype=np.int64)).astype(np.int64)


def masks_by_popcount(n: int) -> list[np.ndarray]:
    """masks_by_popcount(n)[m] = sorted array of all n-bit masks with m bits set."""
    allm = np.arange(1 << n, dtype=np.int64)
    pc = popcount(allm)
    return [allm[pc == m] for m in range(n + 1)]


def lowest_bit_index(masks: np.ndarray) -> np.ndarray:
    low = masks & (-masks)
    return np.log2(low).astype(np.int64)


def all_principal_hafnians(A, levels: list[np.ndarray] | None = None, max_size: int | None = None) -> np.ndarray:
    """Return h with h[mask] = haf(A[S, S]) for every subset S (bit i of mask <-> row i).

    Odd subsets are 0, h[0] = 1. Processes subsets level by level (|S| = 2, 4, ...), vectorised over
    all subsets of a level and over the partner index j. ``max_size`` stops early (entries above stay 0).
    """
    A = np.asarray(A)
    n = A.shape[0]
    dtype = np.result_type(A.dtype, np.float64)
    h = np.zeros(1 << n, dtype=dtype)
    h[0] = 1.0
    levels = levels if levels is not None else masks_by_popcount(n)
    top = n if max_size is None else min(n, max_size)
    for m in range(2, top + 1, 2):
        S = levels[m]
        if S.size == 0:
            continue
        i = lowest_bit_index(S)
        rest = S ^ (np.int64(1) << i)
        acc = np.zeros(S.size, dtype=dtype)
        for j in range(n):
            bit = np.int64(1) << j
            sel = (rest & bit) != 0
            if not sel.any():
                continue
            w = A[i[sel], j]
            nz = w != 0
            if not nz.any():
                continue
            sub = rest[sel][nz] ^ bit
            acc_idx = np.flatnonzero(sel)[nz]
            acc[acc_idx] += w[nz] * h[sub]
        h[S] = acc
    return h


@lru_cache(maxsize=None)
def _dfact(m: int) -> int:
    return 1 if m <= 0 else m * _dfact(m - 2)


def double_factorial(m: int) -> int:
    return _dfact(m)


def haf_dp(A):
    """Hafnian of one matrix via the subset DP (memoised first-row expansion, reachable subsets only)."""
    A = np.asarray(A)
    n = A.shape[0]
    if n % 2:
        return 0.0
    memo: dict[int, complex] = {0: 1.0}

    def rec(mask: int):
        if mask in memo:
            return memo[mask]
        i = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << i)
        tot = 0
        r = rest
        while r:
            jb = r & -r
            j = jb.bit_length() - 1
            if A[i, j] != 0:
                tot = tot + A[i, j] * rec(rest ^ jb)
            r ^= jb
        memo[mask] = tot
        return tot

    return rec((1 << n) - 1)


# --------------------------------------------------------------------------- power-trace (Björklund-Gupt-Quesada 2019)
def _exp_series_coeff(p: np.ndarray, m: int) -> np.ndarray:
    """Given power traces p[:, k-1] = tr(C^k), k = 1..m (batched rows), return [eta^m] exp(sum_k p_k eta^k / (2k))."""
    B = p.shape[0]
    g = p / (2.0 * np.arange(1, m + 1))[None, :]         # g_k, k = 1..m
    e = np.zeros((B, m + 1), dtype=p.dtype)
    e[:, 0] = 1.0
    ks = np.arange(1, m + 1)
    for t in range(1, m + 1):
        # e_t = (1/t) sum_{k=1}^{t} k g_k e_{t-k}
        e[:, t] = (ks[:t][None, :] * g[:, :t] * e[:, t - 1::-1][:, :t]).sum(axis=1) / t
    return e[:, m]


def haf_power_trace(A):
    """Hafnian of a symmetric 2m x 2m matrix by the power-trace formula; float64 / complex128 arithmetic."""
    real_in = not np.iscomplexobj(A)
    A = np.asarray(A, dtype=np.complex128)
    n = A.shape[0]
    if n == 0:
        return 1.0
    if n % 2:
        return 0.0
    m = n // 2
    X = np.block([[np.zeros((m, m)), np.eye(m)], [np.eye(m), np.zeros((m, m))]])
    AX = A @ X
    total = 0.0 + 0.0j
    for z in range(1, m + 1):
        Zs = np.array(list(itertools.combinations(range(m), z)), dtype=np.int64)
        idx = np.concatenate([Zs, Zs + m], axis=1)                       # (count, 2z)
        C = AX[idx[:, :, None], idx[:, None, :]]                          # (count, 2z, 2z)
        lam = np.linalg.eigvals(C)                                        # (count, 2z)
        p = np.stack([np.sum(lam ** k, axis=1) for k in range(1, m + 1)], axis=1)
        f = _exp_series_coeff(p, m)
        total += ((-1) ** (m - z)) * f.sum()
    if real_in:
        return float(total.real)
    return complex(total)


def haf_repeated(B, pattern) -> complex | float:
    """Hafnian of B with row/column i repeated pattern[i] times (photon-number pattern with collisions)."""
    idx = np.repeat(np.arange(len(pattern)), np.asarray(pattern, dtype=int))
    if idx.size == 0:
        return 1.0
    return haf_dp(np.asarray(B)[np.ix_(idx, idx)])
