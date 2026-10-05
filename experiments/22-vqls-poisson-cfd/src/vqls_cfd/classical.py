"""Classical Poisson solvers used as baselines inside the projection loop.

All of them work on the *singular* dimensionless Laplacian A with the constant vector as its
only null direction, and all return the mean-zero solution (the projection step is invariant
under p -> p + c).  Work is reported in fine-grid matrix-vector products.
"""
from __future__ import annotations

import numpy as np

from .poisson import PoissonOperator, laplacian_1d_periodic


def _mz(x: np.ndarray) -> np.ndarray:
    return x - x.mean()


# --------------------------------------------------------------------------- direct
def solve_direct(op: PoissonOperator, b: np.ndarray) -> tuple[np.ndarray, dict]:
    return op.solve_direct(b), {"matvecs": 0, "iters": 0, "method": "lu_factor(A + 11^T/d)"}


# --------------------------------------------------------------------------- conjugate gradient
def solve_cg(op: PoissonOperator, b: np.ndarray, tol: float = 1e-4, x0: np.ndarray | None = None,
             maxiter: int = 500) -> tuple[np.ndarray, dict]:
    """Plain CG on the mean-zero subspace.  `tol` is on the relative residual ||Ax-b||/||b||.

    A is only positive *semi*-definite, but restricted to 1^perp (which both b and every CG
    iterate live in, because every Krylov vector inherits zero mean) it is positive definite,
    so CG is well defined.
    """
    b = _mz(np.asarray(b, float))
    nb = np.linalg.norm(b)
    x = _mz(np.asarray(x0, float).copy()) if x0 is not None else np.zeros_like(b)
    mv = 0
    r = b - op.A @ x
    mv += 1
    p = r.copy()
    rs = float(r @ r)
    it = 0
    if nb == 0:
        return x, {"matvecs": mv, "iters": 0, "rel_res": 0.0, "method": f"CG(tol={tol})"}
    for it in range(1, maxiter + 1):
        if np.sqrt(rs) / nb <= tol:
            it -= 1
            break
        Ap = op.A @ p
        mv += 1
        denom = float(p @ Ap)
        if abs(denom) < 1e-300:
            break
        a = rs / denom
        x = x + a * p
        r = r - a * Ap
        rs_new = float(r @ r)
        p = r + (rs_new / rs) * p
        rs = rs_new
    x = _mz(x)
    return x, {"matvecs": mv, "iters": it, "rel_res": float(np.sqrt(rs) / nb),
               "method": f"CG(tol={tol})"}


# --------------------------------------------------------------------------- geometric multigrid
class Multigrid2Level:
    """Two-level geometric V-cycle for the periodic dimensionless Laplacian on an N x N grid.

    Smoother: damped Jacobi (diagonal of A is 4), omega = 0.8.  Restriction: periodic full
    weighting (1/16)[1 2 1; 2 4 2; 1 2 1].  Prolongation: bilinear = 4 R^T.  Coarse operator:
    the same Laplacian on N/2 with h_c = 2h, i.e. A_{N/2} / 4 in the dimensionless scaling.
    Coarse solve: exact.  The constant is projected out at every level.
    """

    def __init__(self, op: PoissonOperator, nu1: int = 2, nu2: int = 2):
        assert op.bc == "periodic" and op.N >= 4, "V-cycle implemented for periodic N >= 4"
        self.op, self.N, self.nu1, self.nu2 = op, op.N, nu1, nu2
        self.Nc = op.N // 2
        a1c = laplacian_1d_periodic(self.Nc)
        self.Ac = (np.kron(a1c, np.eye(self.Nc)) + np.kron(np.eye(self.Nc), a1c)) / 4.0
        self.Ac_reg = self.Ac + np.ones_like(self.Ac) / (self.Nc ** 2)
        self.omega = 0.8
        self.diag = 4.0

    def restrict(self, r: np.ndarray) -> np.ndarray:
        f = r.reshape(self.N, self.N)
        acc = np.zeros_like(f)
        for di, wi in ((-1, 1), (0, 2), (1, 1)):
            for dj, wj in ((-1, 1), (0, 2), (1, 1)):
                acc += wi * wj * np.roll(np.roll(f, -di, axis=0), -dj, axis=1)
        return (acc / 16.0)[::2, ::2].reshape(-1)

    def prolong(self, e: np.ndarray) -> np.ndarray:
        c = e.reshape(self.Nc, self.Nc)
        f = np.zeros((self.N, self.N))
        f[::2, ::2] = c
        acc = np.zeros_like(f)
        for di, wi in ((-1, 1), (0, 2), (1, 1)):
            for dj, wj in ((-1, 1), (0, 2), (1, 1)):
                acc += wi * wj * np.roll(np.roll(f, di, axis=0), dj, axis=1)
        return (acc / 4.0).reshape(-1)

    def smooth(self, x, b, k):
        mv = 0
        for _ in range(k):
            x = x + (self.omega / self.diag) * (b - self.op.A @ x)
            mv += 1
        return _mz(x), mv

    def vcycle(self, x, b):
        mv = 0
        x, m = self.smooth(x, b, self.nu1)
        mv += m
        r = b - self.op.A @ x
        mv += 1
        rc = _mz(self.restrict(r))
        ec = np.linalg.solve(self.Ac_reg, rc)
        x = _mz(x + self.prolong(_mz(ec)))
        x, m = self.smooth(x, b, self.nu2)
        mv += m
        return x, mv


def solve_multigrid(op: PoissonOperator, b: np.ndarray, tol: float = 1e-4,
                    x0: np.ndarray | None = None, maxcyc: int = 60,
                    mg: Multigrid2Level | None = None) -> tuple[np.ndarray, dict]:
    mg = mg or Multigrid2Level(op)
    b = _mz(np.asarray(b, float))
    nb = np.linalg.norm(b)
    x = _mz(np.asarray(x0, float).copy()) if x0 is not None else np.zeros_like(b)
    mv, cyc = 0, 0
    if nb == 0:
        return x, {"matvecs": 0, "iters": 0, "rel_res": 0.0, "method": "MG-V(2,2) 2-level"}
    rel = float(np.linalg.norm(op.A @ x - b) / nb)
    mv += 1
    for cyc in range(1, maxcyc + 1):
        if rel <= tol:
            cyc -= 1
            break
        x, m = mg.vcycle(x, b)
        mv += m
        rel = float(np.linalg.norm(op.A @ x - b) / nb)
        mv += 1
    return _mz(x), {"matvecs": mv, "iters": cyc, "rel_res": rel,
                    "method": f"MG-V(2,2) 2-level (tol={tol})"}
