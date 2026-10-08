"""MPS referee: quimb `CircuitMPS` (Zhou, Stoudenmire & Waintal, PRX 10, 041038 (2020)) on the device graph in reverse
Cuthill-McKee order (logical qubit i = MPS site i; couplers span ≤ `ChipGraph.bandwidth` sites and quimb swaps the
sites together), bond dimension χ, as in experiment 38's `mps.py`. The circuit is applied step by step, so one run gives
the observables after every recorded step. ⟨Z_q⟩ for all q and Z strings are evaluated by one environment sweep each on
the (normalised) MPS arrays, so a 156-site evaluation costs O(n χ³). The truncation fidelity estimate (product of
the kept Schmidt weights) is reported with every value: an MPS with F ≪ 1 can still get a local observable right, so
F is a diagnostic, not an error bar (experiment 38 §5.3)."""
from __future__ import annotations

import time

import numpy as np

from .circuits import ZZ_ANGLE
from .device import ChipGraph


def mps_arrays(psi) -> list[np.ndarray]:
    """Site arrays (Dl, d, Dr) of a quimb MatrixProductState, left to right."""
    n = psi.L
    out = []
    for q in range(n):
        t = psi[q] if not hasattr(psi, "site_tensor") else psi.site_tensor(q)
        phys = psi.site_ind(q)
        left = psi.bond(q - 1, q) if q > 0 else None
        right = psi.bond(q, q + 1) if q < n - 1 else None
        order = [i for i in (left, phys, right) if i is not None]
        a = np.asarray(t.transpose(*order).data)
        if left is None:
            a = a[None, ...]
        if right is None:
            a = a[..., None]
        out.append(a)
    return out


def z_expectations(A: list[np.ndarray], strings: dict[str, list[int]] | None = None) -> tuple[np.ndarray, dict]:
    """⟨Z_q⟩ for every site and ⟨Π_{q∈S} Z_q⟩ for each named support S, normalised by ⟨ψ|ψ⟩."""
    n = len(A)
    zd = np.array([1.0, -1.0])
    R = [None] * (n + 1)
    R[n] = np.ones((1, 1), dtype=complex)
    for q in range(n - 1, -1, -1):
        a = A[q]
        R[q] = np.einsum("asb,bc,dsc->ad", a, R[q + 1], a.conj(), optimize=True)
    norm = R[0][0, 0].real
    z = np.empty(n)
    L = np.ones((1, 1), dtype=complex)
    for q in range(n):
        a = A[q]
        az = a * zd[None, :, None]
        z[q] = (np.einsum("ad,asb,bc,dsc->", L, az, R[q + 1], a.conj(), optimize=True).real) / norm
        L = np.einsum("ad,asb,dsc->bc", L, a, a.conj(), optimize=True)
    out = {}
    for name, sup in (strings or {}).items():
        S = set(sup)
        L = np.ones((1, 1), dtype=complex)
        for q in range(n):
            a = A[q]
            ao = a * zd[None, :, None] if q in S else a
            L = np.einsum("ad,asb,dsc->bc", L, ao, a.conj(), optimize=True)
        out[name] = float(L[0, 0].real / norm)
    return z, out


def run_mps(cg: ChipGraph, theta: float, chi: int, record_steps, strings: dict[str, list[int]], cutoff: float = 1e-10,
            time_limit: float | None = None) -> dict:
    import quimb.tensor as qtn
    t0 = time.perf_counter()
    circ = qtn.CircuitMPS(cg.n, max_bond=chi, cutoff=cutoff)
    rec = sorted(set(int(k) for k in record_steps))
    res = {"chi": chi, "theta": theta, "per_step": {}, "status": "ok"}
    for s in range(1, max(rec) + 1):
        for col in cg.colours:
            for i, j in col:
                circ.apply_gate("RZZ", ZZ_ANGLE, i, j)
        for q in range(cg.n):
            circ.apply_gate("RX", float(theta), q)
        if s in rec:
            A = mps_arrays(circ.psi)
            z, st = z_expectations(A, strings)
            res["per_step"][str(s)] = {"z": z.tolist(), "m": float(z.mean()), "strings": st,
                                       "fidelity_estimate": float(circ.fidelity_estimate()),
                                       "max_bond": int(circ.psi.max_bond()), "time_s": time.perf_counter() - t0}
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            res["status"] = f"time_limit at step {s}"
            break
    res["total_time_s"] = time.perf_counter() - t0
    return res
