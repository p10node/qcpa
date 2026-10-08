"""Memory-lean sector Lanczos for the XXZ chain at n ≈ 24 (dim C(24, 12) = 2 704 156): the off-diagonal pattern is
assembled in row chunks straight into CSR arrays (≈ 0.4 GB), then scipy's eigsh (ARPACK Lanczos)."""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .models import U64, SpinModel


def xxz_sector_lanczos(model: SpinModel, chunk: int = 200_000, tol: float = 1e-10) -> tuple[float, dict]:
    if model.kind != "xxz":
        raise ValueError("XXZ only")
    t0 = time.perf_counter()
    x = np.arange(2 ** model.n, dtype=U64)
    basis = x[np.bitwise_count(x) == model.n_up]
    del x
    N = basis.size
    diag = model.diagonal(basis)
    indptr = np.zeros(N + 1, dtype=np.int64)
    cols = []
    for s in range(0, N, chunk):
        b = basis[s:s + chunk]
        T, C = model.offdiag(b)
        m = C != 0
        idx = np.searchsorted(basis, T[m]).astype(np.int32)
        indptr[s + 1:s + b.size + 1] = m.sum(axis=1)
        # rows are emitted in order: within a row the bond order is kept, which CSR allows
        cols.append(idx)
    indptr = np.cumsum(indptr)
    indices = np.concatenate(cols)
    del cols
    A = sp.csr_matrix((np.full(indices.size, 2.0 * model.J), indices, indptr), shape=(N, N))
    A.sum_duplicates()
    t_build = time.perf_counter() - t0
    Hop = sp.linalg.LinearOperator((N, N), matvec=lambda v: A @ v + diag * v, dtype=np.float64)
    w, _ = eigsh(Hop, k=1, which="SA", tol=tol, ncv=24)
    return float(w[0]), {"method": "sector Lanczos (scipy eigsh, chunked CSR)", "dim": int(N), "nnz_offdiag": int(A.nnz),
                         "build_s": t_build, "time_s": time.perf_counter() - t0}
