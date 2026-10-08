"""Sparse Pauli dynamics (SPD), noiseless and under Pauli noise, for any number of qubits.

Copied from experiment 38 (`ising_dynamics.spd`, after Begušić, Gray & Chan, Sci. Adv. 10, eadk4321 (2024),
arXiv:2308.05077) and changed in two ways:

1. masks are W = ceil(n / 64) uint64 words per string (38 used one word, so n ≤ 32 there), and only the gates of the
   kicked-Ising circuit are handled (rx, rz, rzz), with the bit tests specialised per gate;
2. Pauli noise in the Heisenberg picture: a depolarising channel after a gate damps every Pauli string that is not the
   identity on the gate's qubits by f = 1 − p (p = 2r for a 1-qubit gate of error r, p = 4r/3 for a 2-qubit gate), and
   noise amplification by λ (PEA's Pauli-Lindblad scaling, or gate folding of a Clifford layer) is f → f^λ.

A string is W(x, z) = Π_q X_q^{x_q} Z_q^{z_q} with phase in the coefficient. For G = exp(−iθ/2 P), P = W(x_P, z_P)
(φ = 1 for X, Z, ZZ) and W anticommuting with P:

    G† W G = cos θ · W − i sin θ · (−1)^{|z_W & x_P|} · W(x_W ^ x_P, z_W ^ z_P),     ⟨0…0| W(x, z) |0…0⟩ = [x = 0].

Each Floquet step is the same unitary (and the same noise), so conjugating k times by one step yields ⟨O⟩ after every
k = 1..K from one Heisenberg run (`evolve_steps`). Coefficients below δ are dropped after every branching gate."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from qcore import Circuit

U64 = np.uint64


def n_words(n: int) -> int:
    return (n + 63) // 64


@dataclass
class PauliSum:
    n: int
    x: np.ndarray          # (N, W) uint64
    z: np.ndarray          # (N, W) uint64
    c: np.ndarray          # (N,) complex

    @classmethod
    def from_strings(cls, n: int, terms: list[tuple[float, str]]) -> "PauliSum":
        W = n_words(n)
        x = np.zeros((len(terms), W), dtype=U64)
        z = np.zeros((len(terms), W), dtype=U64)
        c = np.zeros(len(terms), dtype=complex)
        for t, (coef, s) in enumerate(terms):
            if len(s) != n:
                raise ValueError("string length != n")
            ny = 0
            for q, p in enumerate(s):
                w, b = divmod(q, 64)
                if p in "XY":
                    x[t, w] |= U64(1) << U64(b)
                if p in "ZY":
                    z[t, w] |= U64(1) << U64(b)
                ny += p == "Y"
            c[t] = coef * (1j ** ny)
        return cls(n, x, z, c).merged()

    def __len__(self) -> int:
        return int(len(self.c))

    def merged(self) -> "PauliSum":
        if len(self.c) == 0:
            return self
        W = self.x.shape[1]
        key = np.ascontiguousarray(np.hstack([self.x, self.z])).view(np.dtype((np.void, 16 * W))).ravel()
        _, idx, inv = np.unique(key, return_index=True, return_inverse=True)
        c = (np.bincount(inv, weights=self.c.real, minlength=len(idx))
             + 1j * np.bincount(inv, weights=self.c.imag, minlength=len(idx)))
        return PauliSum(self.n, self.x[idx], self.z[idx], c)

    def truncated(self, delta: float) -> "PauliSum":
        if delta <= 0:
            return self
        keep = np.abs(self.c) >= delta
        return PauliSum(self.n, self.x[keep], self.z[keep], self.c[keep])

    def expectation_zero(self) -> float:
        diag = ~np.any(self.x != 0, axis=1)
        return float(self.c[diag].real.sum())

    def bit(self, arr: np.ndarray, q: int) -> np.ndarray:
        w, b = divmod(q, 64)
        return ((arr[:, w] >> U64(b)) & U64(1)).astype(bool)


def _flip(arr: np.ndarray, idx: np.ndarray, qs) -> np.ndarray:
    out = arr[idx].copy()
    for q in qs:
        w, b = divmod(q, 64)
        out[:, w] ^= U64(1) << U64(b)
    return out


def conjugate(ps: PauliSum, name: str, qubits, theta: float, delta: float) -> PauliSum:
    """ps <- G† ps G for G = rx / rz (1 qubit) or rzz (2 qubits), truncated at δ after branching."""
    if name == "rx":
        q, = qubits
        anti = ps.bit(ps.z, q)                              # X_q anticommutes with strings carrying Z_q (or Y_q)
        sign = np.where(anti, -1.0, 1.0)                    # (−1)^{|z_W & x_P|} with x_P = e_q, restricted to anti
        flip_x, flip_z = [q], []
    elif name == "rz":
        q, = qubits
        anti = ps.bit(ps.x, q)
        sign = np.ones(len(ps))
        flip_x, flip_z = [], [q]
    elif name == "rzz":
        a, b = qubits
        anti = ps.bit(ps.x, a) ^ ps.bit(ps.x, b)
        sign = np.ones(len(ps))
        flip_x, flip_z = [], [a, b]
    else:
        raise NotImplementedError(name)
    if not anti.any():
        return ps
    idx = np.nonzero(anti)[0]
    cth, sth = math.cos(theta), math.sin(theta)
    newc = ps.c[idx] * (-1j * sth) * sign[idx]
    newx = _flip(ps.x, idx, flip_x) if flip_x else ps.x[idx]
    newz = _flip(ps.z, idx, flip_z) if flip_z else ps.z[idx]
    if abs(cth) < 1e-14:                                    # Clifford angle: relabel in place, no growth
        x, z, c = ps.x.copy(), ps.z.copy(), ps.c.copy()
        x[idx], z[idx], c[idx] = newx, newz, newc
        return PauliSum(ps.n, x, z, c)
    c = ps.c.copy()
    c[idx] *= cth
    out = PauliSum(ps.n, np.concatenate([ps.x, newx]), np.concatenate([ps.z, newz]), np.concatenate([c, newc])).merged()
    return out.truncated(delta)


def damp(ps: PauliSum, qubits, f: float) -> PauliSum:
    """Adjoint of a depolarising channel on `qubits`: strings acting non-trivially there are scaled by f."""
    if f == 1.0 or len(ps) == 0:
        return ps
    hit = np.zeros(len(ps), dtype=bool)
    for q in qubits:
        hit |= ps.bit(ps.x, q) | ps.bit(ps.z, q)
    c = ps.c.copy()
    c[hit] *= f
    return PauliSum(ps.n, ps.x, ps.z, c)


@dataclass
class GateNoise:
    """Per-gate damping factors of a Pauli (depolarising) noise model: f1[q] after rx on q, f2[(i, j)] after rzz on
    (i, j); lam2 / lam1 amplify the 2-qubit / 1-qubit noise (f -> f^lam)."""
    f1: list[float]
    f2: dict
    lam1: float = 1.0
    lam2: float = 1.0

    def scaled(self, lam2: float, lam1: float | None = None) -> "GateNoise":
        return GateNoise(self.f1, self.f2, self.lam1 if lam1 is None else lam1, lam2)


def evolve_steps(n: int, terms: list[tuple[float, str]], step: Circuit, steps: int, delta: float,
                 noise: GateNoise | None = None, max_terms: int = 2_000_000, time_limit: float | None = None) -> dict:
    """⟨0…0| Φ_step^{†k}(O) |0…0⟩ for k = 1..steps from one Heisenberg run (noise channel after each gate)."""
    ps = PauliSum.from_strings(n, terms)
    gates = list(reversed(step.without_measurements().gates))
    t0 = time.perf_counter()
    values, nterms, peak, status = [], [], len(ps), "ok"
    for _ in range(steps):
        for g in gates:
            if noise is not None:
                if len(g.qubits) == 1:
                    ps = damp(ps, g.qubits, noise.f1[g.qubits[0]] ** noise.lam1)
                else:
                    ps = damp(ps, g.qubits, noise.f2[tuple(sorted(g.qubits))] ** noise.lam2)
            ps = conjugate(ps, g.name, g.qubits, g.params[0], delta)
            peak = max(peak, len(ps))
            if len(ps) > max_terms:
                status = "max_terms"
                break
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                status = "time_limit"
                break
        if status != "ok":
            break
        values.append(ps.expectation_zero())
        nterms.append(len(ps))
    return {"delta": delta, "status": status, "steps_done": len(values), "values": values, "terms": nterms,
            "peak_terms": int(peak), "time_s": time.perf_counter() - t0}
