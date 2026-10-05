"""Chorin (1968) projection loop for 2-D incompressible flow, with a pluggable Poisson solver.

Primary case: the 2-D Taylor-Green decaying vortex on the periodic box [0, 2pi)^2, which has
the closed-form solution

    u = sin(x) cos(y) e^{-2 nu t},  v = -cos(x) sin(y) e^{-2 nu t},
    p = (cos 2x + cos 2y) e^{-4 nu t} / 4.

Secondary (qualitative) case: a lid-driven cavity on [0, 1]^2 with homogeneous-Neumann
pressure, which exists to exercise a Laplacian whose LCU is much denser.

Discretisation.  Staggered (MAC) N x N grid, h = L / N: p at (i h, j h), u at ((i+1/2) h, j h),
v at (i h, (j+1/2) h).  The divergence uses *backward* differences of the face velocities and
the pressure gradient *forward* differences, so div(grad(.)) is exactly the compact 5-point
Laplacian, A / h^2 with A = -h^2 div grad the positive semi-definite dimensionless operator,
and the projected velocity has exactly zero discrete divergence whenever the Poisson system is
solved exactly.  Advection and the viscous term use centred differences with the transverse
velocity interpolated from its four neighbouring faces.  On this grid the exact Taylor-Green
field is itself discretely divergence-free, so the only errors are temporal and advective.
"""
from __future__ import annotations

import numpy as np

from .poisson import PoissonOperator


# --------------------------------------------------------------------------- periodic operators
def dx_f(f, h):   return (np.roll(f, -1, axis=0) - f) / h            # forward, x
def dy_f(f, h):   return (np.roll(f, -1, axis=1) - f) / h            # forward, y
def dx_b(f, h):   return (f - np.roll(f, 1, axis=0)) / h             # backward, x
def dy_b(f, h):   return (f - np.roll(f, 1, axis=1)) / h             # backward, y
def dx_c(f, h):   return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * h)
def dy_c(f, h):   return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * h)


def lap_c(f, h):
    return (np.roll(f, -1, axis=0) + np.roll(f, 1, axis=0)
            + np.roll(f, -1, axis=1) + np.roll(f, 1, axis=1) - 4 * f) / h ** 2


def divergence(u, v, h):
    return dx_b(u, h) + dy_b(v, h)


def gradient(p, h):
    return dx_f(p, h), dy_f(p, h)


# --------------------------------------------------------------------------- Taylor-Green
class TaylorGreen:
    """Periodic decaying vortex on [0, 2pi)^2, staggered (MAC) grid."""
    bc = "periodic"

    def __init__(self, N: int, nu: float = 0.1, dt: float = 0.05):
        self.N, self.nu, self.dt = N, nu, dt
        self.L = 2 * np.pi
        self.h = self.L / N
        i = np.arange(N) * self.h
        self.Xu, self.Yu = np.meshgrid(i + self.h / 2, i, indexing="ij")     # u faces
        self.Xv, self.Yv = np.meshgrid(i, i + self.h / 2, indexing="ij")     # v faces
        self.Xp, self.Yp = np.meshgrid(i, i, indexing="ij")                  # pressure cells

    def exact(self, t: float):
        d = np.exp(-2 * self.nu * t)
        return np.sin(self.Xu) * np.cos(self.Yu) * d, -np.cos(self.Xv) * np.sin(self.Yv) * d

    def exact_pressure(self, t: float):
        return 0.25 * (np.cos(2 * self.Xp) + np.cos(2 * self.Yp)) * np.exp(-4 * self.nu * t)

    def initial(self):
        return self.exact(0.0)

    def stability(self):
        umax = 1.0
        return {"cfl_advective": self.dt * umax / self.h,
                "cfl_viscous": 4 * self.nu * self.dt / self.h ** 2}


# --------------------------------------------------------------------------- lid-driven cavity
class LidDrivenCavity:
    """Qualitative secondary case on [0, 1]^2, homogeneous-Neumann pressure.

    Velocity boundaries are imposed with ghost values (u = 0 on three walls, u = U_lid on the
    top wall, v = 0 everywhere on the boundary).  The gradient / divergence pair uses the same
    forward / backward stencils as the periodic case, with the outermost faces treated as
    no-flux walls, so div(grad(.)) is exactly the Neumann Laplacian A / h^2 and the projection
    is again exact.  We make no claim that the steady state matches a reference cavity solution;
    the arm exists to run the *Neumann* operator, whose LCU is denser than the periodic one.
    """
    bc = "neumann"

    def __init__(self, N: int, nu: float = 0.1, dt: float = 0.01, u_lid: float = 1.0):
        self.N, self.nu, self.dt, self.u_lid = N, nu, dt, u_lid
        self.L = 1.0
        self.h = self.L / N

    def initial(self):
        return np.zeros((self.N, self.N)), np.zeros((self.N, self.N))

    # ghost-padded field for centred stencils
    def _pad(self, f, wall_top=0.0):
        g = np.zeros((self.N + 2, self.N + 2))
        g[1:-1, 1:-1] = f
        g[0, 1:-1] = -f[0, :]                       # x = 0 wall, no-slip mirror
        g[-1, 1:-1] = -f[-1, :]                     # x = 1 wall
        g[1:-1, 0] = -f[:, 0]                       # y = 0 wall
        g[1:-1, -1] = 2 * wall_top - f[:, -1]       # y = 1 lid
        return g

    def dxc(self, f, wall_top=0.0):
        g = self._pad(f, wall_top)
        return (g[2:, 1:-1] - g[:-2, 1:-1]) / (2 * self.h)

    def dyc(self, f, wall_top=0.0):
        g = self._pad(f, wall_top)
        return (g[1:-1, 2:] - g[1:-1, :-2]) / (2 * self.h)

    def lap(self, f, wall_top=0.0):
        g = self._pad(f, wall_top)
        return (g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4 * f) / self.h ** 2

    def divergence(self, u, v):
        du = np.zeros_like(u)
        du[1:, :] = (u[1:, :] - u[:-1, :]) / self.h
        du[0, :] = u[0, :] / self.h                 # no-flux face at x = 0
        dv = np.zeros_like(v)
        dv[:, 1:] = (v[:, 1:] - v[:, :-1]) / self.h
        dv[:, 0] = v[:, 0] / self.h
        return du + dv

    def gradient(self, p):
        gx = np.zeros_like(p)
        gx[:-1, :] = (p[1:, :] - p[:-1, :]) / self.h
        gy = np.zeros_like(p)
        gy[:, :-1] = (p[:, 1:] - p[:, :-1]) / self.h
        return gx, gy


# --------------------------------------------------------------------------- the time loop
def predictor(case, u, v):
    """u* = u + dt (-(u.grad)u + nu lap u), explicit Euler with centred space differences."""
    h, dt, nu = case.h, case.dt, case.nu
    if case.bc == "periodic":
        # transverse velocity interpolated from the four neighbouring faces (MAC)
        v_at_u = 0.25 * (v + np.roll(v, -1, axis=0) + np.roll(v, 1, axis=1)
                         + np.roll(np.roll(v, -1, axis=0), 1, axis=1))
        u_at_v = 0.25 * (u + np.roll(u, 1, axis=0) + np.roll(u, -1, axis=1)
                         + np.roll(np.roll(u, 1, axis=0), -1, axis=1))
        au = u * dx_c(u, h) + v_at_u * dy_c(u, h)
        av = u_at_v * dx_c(v, h) + v * dy_c(v, h)
        return u + dt * (-au + nu * lap_c(u, h)), v + dt * (-av + nu * lap_c(v, h))
    lid = case.u_lid
    au = u * case.dxc(u, lid) + v * case.dyc(u, lid)
    av = u * case.dxc(v) + v * case.dyc(v)
    us = u + dt * (-au + nu * case.lap(u, lid))
    vs = v + dt * (-av + nu * case.lap(v))
    us[-1, :] = 0.0          # wall-normal face velocity at x = 1
    vs[:, -1] = 0.0          # wall-normal face velocity at y = 1
    return us, vs


def divergence_of(case, u, v):
    return divergence(u, v, case.h) if case.bc == "periodic" else case.divergence(u, v)


def gradient_of(case, p):
    return gradient(p, case.h) if case.bc == "periodic" else case.gradient(p)


def step(case, op: PoissonOperator, u, v, solver, state: dict):
    """One Chorin step.  `solver(op, b_vec, state)` returns (p_flat, info)."""
    us, vs = predictor(case, u, v)
    div_star = divergence_of(case, us, vs)
    rhs = div_star / case.dt
    # A is the *negative* dimensionless Laplacian (A = -h^2 D G), so laplacian(p) = rhs is
    # A p = -h^2 rhs; with that p, div(u* - dt grad p) = div(u*) - dt rhs = 0 exactly.
    b = (-(case.h ** 2) * rhs).reshape(-1)
    b = b - b.mean()
    if np.linalg.norm(b) < 1e-14:
        p = np.zeros_like(b)
        info = {"matvecs": 0, "iters": 0, "skipped": True}
    else:
        p, info = solver(op, b, state)
    P = p.reshape(case.N, case.N)
    gx, gy = gradient_of(case, P)
    return us - case.dt * gx, vs - case.dt * gy, P, info


def run_loop(case, op: PoissonOperator, solver, n_steps: int, reference=None):
    """Advance `n_steps` and record per-step diagnostics.

    `reference` (optional) is a list of (u, v) snapshots from the direct-solver run on the same
    grid; the difference against it isolates the *solver-attributable* error from the (much
    larger) spatial discretisation error.
    """
    u, v = case.initial()
    state: dict = {}
    rows = []
    for k in range(1, n_steps + 1):
        u, v, P, info = step(case, op, u, v, solver, state)
        t = k * case.dt
        div = divergence_of(case, u, v)
        row = {"step": k, "t": t,
               "div_l2": float(np.sqrt(np.mean(div ** 2))), "div_max": float(np.abs(div).max()),
               "umax": float(np.max(np.abs(u))), "vmax": float(np.max(np.abs(v))),
               "ke": float(0.5 * np.mean(u ** 2 + v ** 2)),
               "matvecs": int(info.get("matvecs", 0)), "nfev": int(info.get("nfev", 0)),
               "cost_evals": int(info.get("cost_evals", 0)),
               "solve_res": float(info.get("rel_res", 0.0)),
               "vqls_cost": float(info.get("cost", np.nan)),
               "vqls_sol_err": float(info.get("sol_err", np.nan))}
        if hasattr(case, "exact"):
            ue, ve = case.exact(t)
            den = np.sqrt(np.mean(ue ** 2 + ve ** 2))
            row["err_l2"] = float(np.sqrt(np.mean((u - ue) ** 2 + (v - ve) ** 2)) / den)
            row["err_max"] = float(np.max(np.maximum(np.abs(u - ue), np.abs(v - ve))))
        if reference is not None:
            ur, vr = reference[k - 1]
            den = np.sqrt(np.mean(ur ** 2 + vr ** 2))
            row["dev_l2"] = float(np.sqrt(np.mean((u - ur) ** 2 + (v - vr) ** 2)) / den)
            row["dev_max"] = float(np.max(np.maximum(np.abs(u - ur), np.abs(v - vr))))
        rows.append(row)
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1e3:
            row["blown_up"] = True
            break
    snaps = None
    return rows, (u, v), snaps


def run_reference(case, op: PoissonOperator, n_steps: int):
    """Direct-solver trajectory, returned as per-step (u, v) snapshots."""
    from .classical import solve_direct
    u, v = case.initial()
    snaps = []
    for _ in range(n_steps):
        u, v, _, _ = step(case, op, u, v, lambda o, b, s: solve_direct(o, b), {})
        snaps.append((u.copy(), v.copy()))
    return snaps
