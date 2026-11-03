"""Sample-and-query (SQ) access to a matrix.

The data structure Tang (arXiv:1807.04271, §2) assumes classically and Kerenidis & Prakash (arXiv:1603.08675, §5)
assume in qRAM: a binary tree whose leaves hold squared magnitudes and whose internal nodes hold the sums of their
children.  One tree over the squared row norms gives ℓ²-row sampling; one tree over the squared entries (stored in
row-major order, so every row is a contiguous leaf range) gives ℓ²-sampling inside any row.  Sampling and single-entry
updates cost O(log) node reads; norms are O(1) reads of a node.  Every call is counted.

Implementation notes: the tree is an implicit heap (node v has children 2v, 2v+1, leaves at P..P+size-1, P a power
of two strictly larger than size so that prefix(size) is a valid leaf index).  Sampling is vectorised over a batch:
one numpy pass per tree level.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp


class L2Tree:
    """Binary tree of non-negative weights (squared magnitudes) with O(log n) sampling, prefix sums and updates."""

    def __init__(self, w2):
        w2 = np.asarray(w2, dtype=np.float64)
        if w2.ndim != 1:
            raise ValueError("L2Tree needs a 1-D weight vector")
        if (w2 < 0).any():
            raise ValueError("weights must be non-negative (squared magnitudes)")
        self.size = int(w2.size)
        self.depth = int(np.ceil(np.log2(self.size + 1))) if self.size > 0 else 1
        self.P = 1 << self.depth
        t = np.zeros(2 * self.P)
        t[self.P:self.P + self.size] = w2
        lo = self.P
        while lo > 1:
            t[lo // 2:lo] = t[lo:2 * lo:2] + t[lo + 1:2 * lo:2]
            lo //= 2
        self.t = t
        self.node_reads = 0

    @property
    def total(self) -> float:
        return float(self.t[1])

    @property
    def nbytes(self) -> int:
        return int(self.t.nbytes)

    def leaf(self, idx):
        return self.t[self.P + np.asarray(idx, dtype=np.int64)]

    def _descend(self, u: np.ndarray) -> np.ndarray:
        """Leaf l with prefix(l) <= u < prefix(l + 1), comparing u with left-child sums level by level."""
        node = np.ones(u.shape, dtype=np.int64)
        u = u.copy()
        for _ in range(self.depth):
            left = node << 1
            lv = self.t[left]
            rv = self.t[left + 1]
            go = ((u >= lv) & (rv > 0)) | (lv <= 0)
            u -= np.where(go, lv, 0.0)
            node = left + go
        self.node_reads += 2 * self.depth * int(u.size)
        return node - self.P

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """`size` i.i.d. leaf indices with P(l) = w2[l] / Σ w2."""
        if self.t[1] <= 0:
            raise ValueError("cannot sample from an all-zero tree")
        return self._descend(rng.random(size) * self.t[1])

    def prefix(self, idx) -> np.ndarray:
        """Σ_{l < idx} w2[l], summing the left siblings on idx's root path (O(log n) reads)."""
        node = np.asarray(idx, dtype=np.int64) + self.P
        acc = np.zeros(node.shape)
        for _ in range(self.depth):
            is_right = (node & 1).astype(bool)
            acc += np.where(is_right, self.t[node - 1], 0.0)
            node = node >> 1
        self.node_reads += self.depth * int(acc.size)
        return acc

    def sample_range(self, lo, hi, rng: np.random.Generator) -> np.ndarray:
        """One leaf per (lo, hi) pair, P(l) = w2[l] / Σ_{lo <= l' < hi} w2[l'] (vectorised over pairs)."""
        lo = np.asarray(lo, dtype=np.int64)
        hi = np.asarray(hi, dtype=np.int64)
        a = self.prefix(lo)
        b = self.prefix(hi)
        leaf = self._descend(a + rng.random(lo.shape) * (b - a))
        return np.clip(leaf, lo, hi - 1)  # guards the 1-ulp round-off at range boundaries

    def update(self, idx: int, w2: float) -> None:
        """Set leaf idx to w2 and repair its ancestors (O(log n))."""
        if w2 < 0:
            raise ValueError("weights must be non-negative")
        v = int(idx) + self.P
        self.t[v] = w2
        v >>= 1
        while v >= 1:
            self.t[v] = self.t[2 * v] + self.t[2 * v + 1]
            v >>= 1


class SQMatrix:
    """SQ access to an m × n matrix (CSR storage + row-norm tree + entry tree), with cost counters.

    Operations (and what they cost in the SQ model):
      fro2                  ‖A‖_F²                                   1 norm query
      row_norm2(i)          ‖A_i‖²                                   1 norm query per row
      sample_rows(s)        i ~ ‖A_i‖² / ‖A‖_F²                       1 sample (log m node reads) each
      sample_in_rows(rows)  j ~ A_ij² / ‖A_i‖²                        1 sample (log nnz node reads) each
      query(i, j)           A_ij                                     1 query each
    """

    def __init__(self, A):
        t0 = time.perf_counter()
        A = sp.csr_matrix(A, dtype=np.float64, copy=True)
        A.eliminate_zeros()
        A.sum_duplicates()
        A.sort_indices()
        self.shape = A.shape
        self.m, self.n = A.shape
        self.indptr = A.indptr.astype(np.int64)
        self.indices = A.indices
        self.data = A.data
        self.csr_time_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        sq = self.data ** 2
        self.entries = L2Tree(sq)
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        rn2 = cs[self.indptr[1:]] - cs[self.indptr[:-1]]
        self.rows = L2Tree(np.maximum(rn2, 0.0))
        self.tree_time_s = time.perf_counter() - t1
        self.nnz_per_row = np.diff(self.indptr)
        self.reset_counters()

    # ------------------------------------------------------------------ cost accounting
    def reset_counters(self):
        self.counts = {"row_samples": 0, "entry_samples": 0, "queries": 0, "norm_queries": 0}
        self.rows.node_reads = 0
        self.entries.node_reads = 0

    def cost(self) -> dict:
        return {**self.counts, "node_reads": int(self.rows.node_reads + self.entries.node_reads)}

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def nbytes(self) -> dict:
        csr = int(self.indptr.nbytes + self.indices.nbytes + self.data.nbytes)
        trees = int(self.rows.nbytes + self.entries.nbytes)
        return {"csr": csr, "trees": trees, "total": csr + trees}

    # ------------------------------------------------------------------ SQ operations
    @property
    def fro2(self) -> float:
        self.counts["norm_queries"] += 1
        return self.rows.total

    def row_norm2(self, i) -> np.ndarray:
        i = np.asarray(i, dtype=np.int64)
        self.counts["norm_queries"] += int(i.size)
        return self.rows.leaf(i)

    def sample_rows(self, size: int, rng: np.random.Generator) -> np.ndarray:
        self.counts["row_samples"] += int(size)
        return self.rows.sample(size, rng)

    def sample_in_rows(self, rows, rng: np.random.Generator):
        """For each requested row i, one column j ~ A_ij²/‖A_i‖²; returns (columns, values)."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size and (self.nnz_per_row[rows] == 0).any():
            raise ValueError("cannot sample inside an empty row")
        self.counts["entry_samples"] += int(rows.size)
        pos = self.entries.sample_range(self.indptr[rows], self.indptr[rows + 1], rng)
        return self.indices[pos], self.data[pos]

    def query(self, i, j) -> np.ndarray:
        """Entries A_ij (vectorised over broadcast i, j) by bisection inside the CSR row."""
        i, j = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))
        shape = i.shape
        i = i.ravel()
        j = j.ravel()
        self.counts["queries"] += int(i.size)
        lo = self.indptr[i].copy()
        hi = self.indptr[i + 1].copy()
        end = hi.copy()
        steps = int(np.ceil(np.log2(max(int(self.nnz_per_row.max(initial=1)), 1) + 1))) + 1
        for _ in range(steps):
            active = lo < hi
            if not active.any():
                break
            mid = (lo + hi) // 2
            midc = np.minimum(mid, self.indices.size - 1)
            less = self.indices[midc] < j
            lo = np.where(active & less, mid + 1, lo)
            hi = np.where(active & ~less, mid, hi)
        posc = np.minimum(lo, max(self.indices.size - 1, 0))
        found = (lo < end) & (self.indices[posc] == j) if self.indices.size else np.zeros(i.size, bool)
        out = np.where(found, self.data[posc] if self.indices.size else 0.0, 0.0)
        return out.reshape(shape)

    def rows_dense(self, rows) -> np.ndarray:
        """Dense copy of the requested rows (len(rows) × n); used to cache the r sampled rows."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.zeros((rows.size, self.n))
        for t, i in enumerate(rows):
            a, b = self.indptr[i], self.indptr[i + 1]
            out[t, self.indices[a:b]] = self.data[a:b]
        return out
