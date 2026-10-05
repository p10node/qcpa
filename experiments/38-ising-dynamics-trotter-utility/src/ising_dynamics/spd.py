"""Sparse Pauli dynamics (Begušić, Gray & Chan, Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077; Begušić & Chan,
arXiv:2306.16372): the observable is evolved in the Heisenberg picture as a sparse sum of Pauli strings and
coefficients below δ are dropped after every gate. Vectorised numpy: a string is a pair of uint64 masks (x, z)
standing for W(x, z) = Π_q X_q^{x_q} Z_q^{z_q} (so Y = i·XZ carries its phase in the coefficient).

Algebra used (all verified in tests/test_encoding.py against dense matrices):
  W(x1,z1) W(x2,z2) = (−1)^{|z1 & x2|} W(x1^x2, z1^z2)
  W1, W2 anticommute  ⇔  |z1 & x2| + |x1 & z2| is odd
  for G = exp(−iθ/2 P) with P = φ·W_P (φ = 1 for X, Z, ZZ, XX; φ = i for Y) and W anticommuting with P:
      G† W G = cos θ · W  −  i sin θ · φ · (−1)^{|z_W & x_P|} · W(x_W ^ x_P, z_W ^ z_P)
  ⟨0…0| W(x, z) |0…0⟩ = [x = 0].
Because every Floquet / Trotter step is the same unitary, conjugating k times by one step gives the observable
after k steps, so a single Heisenberg run yields the whole time series (`evolve_steps`)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from qcore import Circuit, Hamiltonian
from qcore.ir import Gate

U64 = np.uint64


@dataclass
class PauliSum:
    n: int
    x: np.ndarray
    z: np.ndarray
    c: np.ndarray

    @classmethod
    def from_hamiltonian(cls, H: Hamiltonian) -> "PauliSum":
        xs, zs, cs = [], [], []
        for t in H.terms:
            x = z = 0
            ny = 0
            for q, p in enumerate(t.paulis):
                if p == "X":
                    x |= 1 << q
                elif p == "Z":
                    z |= 1 << q
                elif p == "Y":
                    x |= 1 << q
                    z |= 1 << q
                    ny += 1
            xs.append(x); zs.append(z); cs.append(t.coef * (1j ** ny))
        return cls(H.n_qubits, np.array(xs, dtype=U64), np.array(zs, dtype=U64), np.array(cs, dtype=complex)).merged()

    def __len__(self) -> int:
        return int(len(self.c))

    def merged(self) -> "PauliSum":
        key = (self.x << U64(self.n)) | self.z
        uk, inv = np.unique(key, return_inverse=True)
        c = (np.bincount(inv, weights=self.c.real, minlength=len(uk))
             + 1j * np.bincount(inv, weights=self.c.imag, minlength=len(uk)))
        mask = U64((1 << self.n) - 1)
        return PauliSum(self.n, uk >> U64(self.n), uk & mask, c)

    def truncated(self, delta: float) -> tuple["PauliSum", float]:
        if delta <= 0:
            return self, 0.0
        a = np.abs(self.c)
        keep = a >= delta
        dropped = float(np.sum(a[~keep] ** 2))
        return PauliSum(self.n, self.x[keep], self.z[keep], self.c[keep]), dropped

    def expectation_zero(self) -> float:
        return float(self.c[self.x == 0].real.sum())

    def l1(self) -> float:
        return float(np.abs(self.c).sum())


# ---------------------------------------------------------------- dense helpers (tests, n ≤ 6)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def w_matrix(n: int, x: int, z: int) -> np.ndarray:
    M = np.array([[1.0 + 0j]])
    for q in range(n):                                   # qubit 0 = leftmost factor (big-endian)
        f = np.eye(2, dtype=complex)
        if (x >> q) & 1:
            f = f @ _X
        if (z >> q) & 1:
            f = f @ _Z
        M = np.kron(M, f)
    return M


def to_matrix(ps: PauliSum) -> np.ndarray:
    M = np.zeros((2 ** ps.n, 2 ** ps.n), dtype=complex)
    for x, z, c in zip(ps.x, ps.z, ps.c):
        M += c * w_matrix(ps.n, int(x), int(z))
    return M


# ---------------------------------------------------------------- gates
def rotation_generator(g: Gate) -> tuple[int, int, complex]:
    """(x_P, z_P, φ) with P = φ·W(x_P, z_P) for the gate G = exp(−i θ/2 P)."""
    q = g.qubits
    if g.name == "rx":
        return 1 << q[0], 0, 1.0
    if g.name == "rz":
        return 0, 1 << q[0], 1.0
    if g.name == "ry":
        return 1 << q[0], 1 << q[0], 1j
    if g.name == "rzz":
        return 0, (1 << q[0]) | (1 << q[1]), 1.0
    if g.name == "rxx":
        return (1 << q[0]) | (1 << q[1]), 0, 1.0
    raise NotImplementedError(f"sparse Pauli dynamics here handles rx/ry/rz/rzz/rxx rotations, not {g.name!r}")


def conjugate(ps: PauliSum, g: Gate, delta: float) -> tuple[PauliSum, float]:
    """ps ← G† ps G, merged and truncated at δ. Returns (new sum, squared weight dropped)."""
    xp_i, zp_i, phi = rotation_generator(g)
    theta = g.params[0]
    xp, zp = U64(xp_i), U64(zp_i)
    anti = ((np.bitwise_count(ps.z & xp) + np.bitwise_count(ps.x & zp)) & 1).astype(bool)
    if not anti.any():
        return ps, 0.0
    idx = np.nonzero(anti)[0]
    sign = 1.0 - 2.0 * (np.bitwise_count(ps.z[idx] & xp) & 1).astype(float)
    cth, sth = math.cos(theta), math.sin(theta)
    newc = ps.c[idx] * (-1j * sth * phi) * sign
    newx = ps.x[idx] ^ xp
    newz = ps.z[idx] ^ zp
    if abs(cth) < 1e-15:                                 # Clifford angle: a relabelling, no growth, no collisions
        x, z, c = ps.x.copy(), ps.z.copy(), ps.c.copy()
        x[idx], z[idx], c[idx] = newx, newz, newc
        return PauliSum(ps.n, x, z, c), 0.0
    c = ps.c.copy()
    c[idx] *= cth
    out = PauliSum(ps.n, np.concatenate([ps.x, newx]), np.concatenate([ps.z, newz]), np.concatenate([c, newc])).merged()
    return out.truncated(delta)


def heisenberg(obs: Hamiltonian, circuit: Circuit, delta: float = 0.0) -> PauliSum:
    """U† O U for the whole circuit (gates conjugated in reverse order)."""
    ps = PauliSum.from_hamiltonian(obs)
    for g in reversed(circuit.without_measurements().gates):
        ps, _ = conjugate(ps, g, delta)
    return ps


def evolve_steps(obs: Hamiltonian, step: Circuit, steps: int, delta: float, max_terms: int = 1_000_000,
                 time_limit: float | None = None) -> dict:
    """⟨0…0| (U_step†)^k O U_step^k |0…0⟩ for k = 1..steps from one Heisenberg run. Stops with status
    'max_terms' or 'time_limit' when the budget is exhausted; the lists then hold the completed steps only."""
    ps = PauliSum.from_hamiltonian(obs)
    gates = list(reversed(step.without_measurements().gates))
    t0 = time.perf_counter()
    values, terms, dropped, times, peak = [], [], [], [], len(ps)
    status, cum, collapsed = "ok", 0.0, None
    for _ in range(steps):
        for g in gates:
            ps, d = conjugate(ps, g, delta)
            cum += d
            peak = max(peak, len(ps))
            if len(ps) > max_terms:
                status = "max_terms"
                break
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                status = "time_limit"
                break
        if status != "ok":
            break
        values.append(ps.expectation_zero()); terms.append(len(ps)); dropped.append(cum)
        times.append(time.perf_counter() - t0)
        if len(ps) == 0 and collapsed is None:
            collapsed = len(values)                      # every coefficient fell below δ: the estimate is 0 from here on
    return {"delta": delta, "status": status, "steps_done": len(values), "values": values, "terms": terms,
            "peak_terms": int(peak), "dropped_l2": dropped, "time_s": times, "collapsed_at_step": collapsed,
            "total_time_s": time.perf_counter() - t0, "l1_final": ps.l1()}
