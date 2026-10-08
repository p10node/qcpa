"""Sparse Pauli dynamics (SPD) at 100+ qubits, with an optional Pauli noise model.

Extends experiment 38's `spd.py` (Begušić, Gray & Chan, Sci. Adv. 10, eadk4321 (2024), arXiv:2308.05077; Begušić &
Chan, arXiv:2306.16372) from one uint64 mask per string to W = ⌈n/64⌉ words, so n = 156 needs three. A string is a
pair of bit-masks (x, z) for W(x, z) = Π_q X_q^{x_q} Z_q^{z_q} (Y = i·XZ carries its phase in the coefficient). The
observable is propagated in the Heisenberg picture, layer by layer in reverse, and coefficients below δ are dropped.

Algebra (the same as experiment 38, verified against dense matrices in tests/test_spd.py): for G = exp(−iφ/2 P),
P = W_P, and a string W that anticommutes with P,  G† W G = cos φ · W − i sin φ · (−1)^{|z_W & x_P|} · W(x ^ x_P, z ^ z_P).
* RZZ(±π/2) is Clifford: an anticommuting string is relabelled z ^= z_P and multiplied by −i sin φ, no growth. A whole
  colour class (disjoint couplers) is applied at once with bit operations.
* RX(θ): anticommuting strings (z_q = 1) branch into cos θ · W and i sin θ · W(x ^ e_q, z). Collisions can only happen
  inside the anticommuting subset (the new strings keep z_q = 1), so only that subset is merged: by a 64-bit hash of
  the rows, with every hash group verified against its representative row (exact fallback on a collision).
* ⟨0…0| W(x, z) |0…0⟩ = [x = 0].

Noise (Heisenberg picture: the adjoint of a Pauli channel is itself, applied before the gate it follows in time):
depolarising DEPOLARIZE1(p) multiplies a string acting on q by 1 − 4p/3, DEPOLARIZE2(p) on (i, j) by 1 − 16p/15, a
Pauli channel (p_x, p_y, p_z) multiplies X by 1 − 2(p_y + p_z), Y by 1 − 2(p_x + p_z), Z by 1 − 2(p_x + p_y); readout
X_ERROR(e) multiplies each measured Z by 1 − 2e. With noise the estimate is the expectation value of the noisy
circuit (up to δ), at any n — the calibration-model "fake device" of README §3.

Every Floquet step is the same map, so conjugating k times by one step gives the observable after k steps and one
run yields the whole time series (`evolve_series`); folded circuits use `evolve_layers` on their explicit layers."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

U64 = np.uint64
_ONE = U64(1)
_MIX = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93,
                 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x2545F4914F6CDD1D, 0x94D049BB133111EB], dtype=np.uint64)


def n_words(n: int) -> int:
    return (n + 63) // 64


@dataclass
class PauliSumW:
    n: int
    x: np.ndarray          # (N, W) uint64
    z: np.ndarray          # (N, W) uint64
    c: np.ndarray          # (N,) complex128

    @classmethod
    def z_strings(cls, n: int, supports: list[list[int]], coefs: list[float] | None = None) -> "PauliSumW":
        W = n_words(n)
        N = len(supports)
        x = np.zeros((N, W), dtype=U64)
        z = np.zeros((N, W), dtype=U64)
        for r, sup in enumerate(supports):
            for q in sup:
                z[r, q >> 6] |= _ONE << U64(q & 63)
        c = np.asarray(coefs if coefs is not None else [1.0] * N, dtype=complex)
        return cls(n, x, z, c).merged()

    @classmethod
    def from_label(cls, label: str, coef: complex = 1.0) -> "PauliSumW":
        """Pauli label, qubit-ordered (label[q] = Pauli on qubit q), with Y = i XZ."""
        n = len(label)
        W = n_words(n)
        x = np.zeros((1, W), dtype=U64)
        z = np.zeros((1, W), dtype=U64)
        ny = 0
        for q, p in enumerate(label):
            b = _ONE << U64(q & 63)
            if p in "XY":
                x[0, q >> 6] |= b
            if p in "ZY":
                z[0, q >> 6] |= b
            ny += p == "Y"
        return cls(n, x, z, np.array([coef * (1j ** ny)], dtype=complex))

    def __len__(self) -> int:
        return int(self.c.shape[0])

    def copy(self) -> "PauliSumW":
        return PauliSumW(self.n, self.x.copy(), self.z.copy(), self.c.copy())

    # ------------------------------------------------------------------ merge
    def merged(self) -> "PauliSumW":
        x, z, c = _merge(self.x, self.z, self.c)
        return PauliSumW(self.n, x, z, c)

    def expectation_zero(self) -> float:
        if len(self) == 0:
            return 0.0
        m = ~np.any(self.x != 0, axis=1)
        return float(self.c[m].real.sum())

    def l1(self) -> float:
        return float(np.abs(self.c).sum())

    def bit(self, arr: np.ndarray, q: int) -> np.ndarray:
        return ((arr[:, q >> 6] >> U64(q & 63)) & _ONE).astype(bool)


def _hash_rows(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    W = x.shape[1]
    h = np.zeros(x.shape[0], dtype=U64)
    with np.errstate(over="ignore"):
        for w in range(W):
            h ^= x[:, w] * _MIX[(2 * w) % 8]
            h = (h ^ (h >> U64(31))) * _MIX[(2 * w + 3) % 8]
            h ^= z[:, w] * _MIX[(2 * w + 1) % 8]
            h = (h ^ (h >> U64(29))) * _MIX[(2 * w + 5) % 8]
    return h


def _merge(x, z, c):
    if x.shape[0] <= 1:
        return x, z, c
    h = _hash_rows(x, z)
    uh, first, inv = np.unique(h, return_index=True, return_inverse=True)
    if len(uh) == len(h):
        return x, z, c
    rep = first[inv]
    if not (np.array_equal(x, x[rep]) and np.array_equal(z, z[rep])):      # hash collision: exact (slow) merge
        rows = np.ascontiguousarray(np.concatenate([x, z], axis=1))
        v = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()
        _, first, inv = np.unique(v, return_index=True, return_inverse=True)
    cr = np.bincount(inv, weights=c.real, minlength=len(first))
    ci = np.bincount(inv, weights=c.imag, minlength=len(first))
    return x[first], z[first], cr + 1j * ci


# ---------------------------------------------------------------------- layers
def _anti_rzz(ps: PauliSumW, i: int, j: int) -> np.ndarray:
    return ps.bit(ps.x, i) ^ ps.bit(ps.x, j)


def conj_zz_colour(ps: PauliSumW, edges, phi: float) -> PauliSumW:
    """Conjugate by Π_{(i,j) ∈ edges} RZZ(φ) on disjoint couplers, φ a multiple of π/2 (Clifford)."""
    k = round(phi / (math.pi / 2))
    if abs(phi - k * math.pi / 2) > 1e-9:
        return _conj_zz_general(ps, edges, phi)
    k %= 4
    if k == 0 or len(ps) == 0:
        return ps
    z = ps.z.copy()
    c = ps.c.copy()
    if k == 2:                                   # RZZ(π) = −i ZZ: anticommuting strings flip sign
        for i, j in edges:
            a = _anti_rzz(ps, i, j)
            c[a] *= -1
        return PauliSumW(ps.n, ps.x, z, c)
    f = -1j * math.sin(phi)                      # ±i
    cnt = np.zeros(len(ps), dtype=np.int64)
    for i, j in edges:
        a = _anti_rzz(ps, i, j)
        au = a.astype(U64)
        z[:, i >> 6] ^= au << U64(i & 63)
        z[:, j >> 6] ^= au << U64(j & 63)
        cnt += a
    table = np.array([1, f, f * f, f * f * f], dtype=complex)
    c *= table[cnt & 3]
    return PauliSumW(ps.n, ps.x, z, c)


def _conj_zz_general(ps: PauliSumW, edges, phi: float) -> PauliSumW:
    """Non-Clifford RZZ (tests only): branch and merge per coupler."""
    for i, j in edges:
        a = _anti_rzz(ps, i, j)
        if not a.any():
            continue
        idx = np.nonzero(a)[0]
        newz = ps.z[idx].copy()
        newz[:, i >> 6] ^= _ONE << U64(i & 63)
        newz[:, j >> 6] ^= _ONE << U64(j & 63)
        newc = ps.c[idx] * (-1j * math.sin(phi))
        c = ps.c.copy()
        c[idx] *= math.cos(phi)
        x, z, c = _merge(np.concatenate([ps.x, ps.x[idx]]), np.concatenate([ps.z, newz]), np.concatenate([c, newc]))
        ps = PauliSumW(ps.n, x, z, c)
    return ps


def conj_rx(ps: PauliSumW, q: int, theta: float, delta: float) -> tuple[PauliSumW, float]:
    """Conjugate by RX(θ) on qubit q; merge and truncate the anticommuting subset at δ. Returns (sum, dropped Σ|c|²)."""
    if len(ps) == 0:
        return ps, 0.0
    a = ps.bit(ps.z, q)
    if not a.any():
        return ps, 0.0
    cth, sth = math.cos(theta), math.sin(theta)
    if abs(sth) < 1e-15:                                       # θ ≡ 0 or π
        if cth > 0:
            return ps, 0.0
        c = ps.c.copy()
        c[a] *= -1
        return PauliSumW(ps.n, ps.x, ps.z, c), 0.0
    bq = _ONE << U64(q & 63)
    w = q >> 6
    if abs(cth) < 1e-15:                                       # Clifford: relabel x ^= e_q, c *= i sin θ
        x = ps.x.copy()
        x[a, w] ^= bq
        c = ps.c.copy()
        c[a] *= 1j * sth
        return PauliSumW(ps.n, x, ps.z, c), 0.0
    keep = ~a
    xa, za, ca = ps.x[a], ps.z[a], ps.c[a]
    xb = xa.copy()
    xb[:, w] ^= bq
    X = np.concatenate([xa, xb])
    Z = np.concatenate([za, za])
    C = np.concatenate([ca * cth, ca * (1j * sth)])
    X, Z, C = _merge(X, Z, C)
    dropped = 0.0
    if delta > 0:
        small = np.abs(C) < delta
        if small.any():
            dropped = float(np.sum(np.abs(C[small]) ** 2))
            X, Z, C = X[~small], Z[~small], C[~small]
    return PauliSumW(ps.n, np.concatenate([ps.x[keep], X]), np.concatenate([ps.z[keep], Z]),
                     np.concatenate([ps.c[keep], C])), dropped


# ---------------------------------------------------------------------- noise (Heisenberg damping)
def _support(ps: PauliSumW, q: int) -> tuple[np.ndarray, np.ndarray]:
    return ps.bit(ps.x, q), ps.bit(ps.z, q)


def damp_depol1(ps: PauliSumW, qubits, p: np.ndarray) -> None:
    """In place: DEPOLARIZE1(p[q]) on each q in `qubits` (p indexed by qubit)."""
    for q in qubits:
        f = 1.0 - 4.0 * p[q] / 3.0
        if f == 1.0:
            continue
        xq, zq = _support(ps, q)
        ps.c[xq | zq] *= f


def damp_depol2(ps: PauliSumW, edges, p_edge: dict) -> None:
    for (i, j) in edges:
        f = 1.0 - 16.0 * p_edge[(i, j)] / 15.0
        if f == 1.0:
            continue
        xi, zi = _support(ps, i)
        xj, zj = _support(ps, j)
        ps.c[xi | zi | xj | zj] *= f


def damp_pauli1(ps: PauliSumW, qubits, pxyz: np.ndarray) -> None:
    """In place: Pauli channel (p_x, p_y, p_z) = pxyz[q] on each q in `qubits`."""
    for q in qubits:
        px, py, pz = pxyz[q]
        if px == py == pz == 0:
            continue
        xq, zq = _support(ps, q)
        fx, fy, fz = 1 - 2 * (py + pz), 1 - 2 * (px + pz), 1 - 2 * (px + py)
        ps.c[xq & ~zq] *= fx
        ps.c[xq & zq] *= fy
        ps.c[~xq & zq] *= fz


def truncate(ps: PauliSumW, delta: float) -> tuple[PauliSumW, float]:
    if delta <= 0 or len(ps) == 0:
        return ps, 0.0
    small = np.abs(ps.c) < delta
    if not small.any():
        return ps, 0.0
    d = float(np.sum(np.abs(ps.c[small]) ** 2))
    k = ~small
    return PauliSumW(ps.n, ps.x[k], ps.z[k], ps.c[k]), d


# ---------------------------------------------------------------------- propagation
class Budget(Exception):
    pass


def _conj_layer(ps: PauliSumW, kind: str, ang: float, colours, n: int, delta: float, noise, stats: dict,
                max_terms: int, t0: float, time_limit: float | None) -> PauliSumW:
    """Heisenberg update for one layer of the forward circuit (noise after the layer is applied first)."""
    if kind == "x":
        if noise is not None and noise.x_layer_active(ang):
            damp_depol1(ps, range(n), noise.p1_rx(ang))
            ps, d = truncate(ps, delta)
            stats["dropped"] += d
        for q in range(n):
            ps, d = conj_rx(ps, q, ang, delta)
            stats["dropped"] += d
            stats["peak"] = max(stats["peak"], len(ps))
            if len(ps) > max_terms:
                raise Budget("max_terms")
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            raise Budget("time_limit")
        return ps
    # zz layer: colour classes in reverse order, noise after each class first
    for ci in reversed(range(len(colours))):
        if noise is not None and noise.zz_layer_active(ang):
            damp_depol2(ps, colours[ci], noise.p2)
            damp_pauli1(ps, noise.idle_qubits(ci), noise.idle_pxyz)
            ps, d = truncate(ps, delta)
            stats["dropped"] += d
        ps = conj_zz_colour(ps, colours[ci], ang)
    return ps


def evolve_series(obs: PauliSumW, colours, theta: float, steps: int, delta: float, noise=None,
                  max_terms: int = 400_000, time_limit: float | None = None, readout: bool = True,
                  record: list[int] | None = None) -> dict:
    """⟨(U_F†)^k O U_F^k⟩ on |0…0⟩ for k = 1..steps from one Heisenberg run (noise: the same noisy step each time,
    readout damping applied once at the start). Stops with status 'max_terms' / 'time_limit' when over budget."""
    n = obs.n
    ps = obs.copy()
    if noise is not None and readout:
        noise.damp_readout(ps)
    stats = {"dropped": 0.0, "peak": len(ps)}
    t0 = time.perf_counter()
    values, terms, dropped, times = [], [], [], []
    status, collapsed = "ok", None
    try:
        for _ in range(steps):
            for kind, ang in reversed(step_layers_(theta)):
                ps = _conj_layer(ps, kind, ang, colours, n, delta, noise, stats, max_terms, t0, time_limit)
            values.append(ps.expectation_zero())
            terms.append(len(ps))
            dropped.append(stats["dropped"])
            times.append(time.perf_counter() - t0)
            if len(ps) == 0 and collapsed is None:
                collapsed = len(values)
    except Budget as b:
        status = str(b)
    out = {"delta": delta, "status": status, "steps_done": len(values), "values": values, "terms": terms,
           "peak_terms": int(stats["peak"]), "dropped_l2": dropped, "time_s": times, "collapsed_at_step": collapsed,
           "total_time_s": time.perf_counter() - t0, "noisy": noise is not None}
    return out


def evolve_layers(obs: PauliSumW, colours, layers, delta: float, noise=None, max_terms: int = 400_000,
                  time_limit: float | None = None, readout: bool = True) -> dict:
    """⟨O⟩ after an explicit layer list (e.g. a folded circuit)."""
    n = obs.n
    ps = obs.copy()
    if noise is not None and readout:
        noise.damp_readout(ps)
    stats = {"dropped": 0.0, "peak": len(ps)}
    t0 = time.perf_counter()
    status = "ok"
    try:
        for kind, ang in reversed(layers):
            ps = _conj_layer(ps, kind, ang, colours, n, delta, noise, stats, max_terms, t0, time_limit)
    except Budget as b:
        status = str(b)
    return {"delta": delta, "status": status, "value": ps.expectation_zero() if status == "ok" else None,
            "terms": len(ps), "peak_terms": int(stats["peak"]), "dropped_l2": stats["dropped"],
            "collapsed": status == "ok" and len(ps) == 0, "time_s": time.perf_counter() - t0, "noisy": noise is not None}


def step_layers_(theta: float):
    from .circuits import step_layers
    return step_layers(theta)
