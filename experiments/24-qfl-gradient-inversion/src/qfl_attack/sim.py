"""Batched statevector simulator with adjoint differentiation for the VQC ansatz.

Why this exists (qcore deviation, declared in README S4): `qcore.Backend` evaluates
one circuit at a time and exposes no analytic gradient.  A single gradient-inversion
attack needs ~10^5 expectation values (R restarts x steps x B samples x (1 + 2d)
finite-difference probes), so this module

  * carries a leading batch axis M over independent (x, theta) settings, and
  * returns d<Z_0>/d(angle) for *every* rotation angle in one O(#gates) adjoint pass.

The canonical definition of the circuit is still a `qcore.Circuit`
(`vqc.VQCClient.qcore_circuit`); `tests/test_vqc.py` checks that this simulator
reproduces `qcore.get_backend(...).expval` and `qcore.optim.parameter_shift_grad`.

Conventions follow qcore: qubit 0 is the most significant bit of the statevector index.
"""
from __future__ import annotations

import numpy as np

RY, RZ, CZ = 0, 1, 2


# --------------------------------------------------------------------------- ansatz
class Ansatz:
    """r x [ RY(x_i) on qubit i ; L x ( RY(t) RZ(t) on every qubit + CZ ring ) ].

    Angle "slots" are the rotation angles in circuit order; each slot is fed either by a
    feature x_i (encoding) or by a variational parameter theta_j.
    """

    def __init__(self, n: int, L: int, r: int = 1):
        if n < 2:
            raise ValueError("n >= 2")
        self.n, self.L, self.r = int(n), int(L), int(r)
        ops: list[tuple[int, int, int, int]] = []
        slots: list[tuple[str, int]] = []
        nt = 0
        ring = [(q, (q + 1) % n) for q in range(n)] if n > 2 else [(0, 1)]
        for _ in range(self.r):
            for q in range(n):
                ops.append((RY, q, -1, len(slots))); slots.append(("x", q))
            for _ in range(self.L):
                for q in range(n):
                    ops.append((RY, q, -1, len(slots))); slots.append(("t", nt)); nt += 1
                for q in range(n):
                    ops.append((RZ, q, -1, len(slots))); slots.append(("t", nt)); nt += 1
                for a, b in ring:
                    ops.append((CZ, a, b, -1))
        self.ops = ops
        self.slots = slots
        self.n_slots = len(slots)
        self.n_theta = nt
        self.x_slot = np.array([k for k, s in enumerate(slots) if s[0] == "x"], dtype=int)
        self.x_feat = np.array([s[1] for s in slots if s[0] == "x"], dtype=int)
        self.t_slot = np.array([k for k, s in enumerate(slots) if s[0] == "t"], dtype=int)
        self.t_idx = np.array([s[1] for s in slots if s[0] == "t"], dtype=int)
        self._cz: dict[tuple[int, int], np.ndarray] = {}
        idx = np.arange(1 << n)
        self._z0 = 1.0 - 2.0 * ((idx >> (n - 1)) & 1)

    @property
    def n_gates(self) -> int:
        return len(self.ops)

    @property
    def n_cz(self) -> int:
        return sum(1 for o in self.ops if o[0] == CZ)

    def cz_sign(self, a: int, b: int) -> np.ndarray:
        key = (a, b)
        if key not in self._cz:
            n = self.n
            idx = np.arange(1 << n)
            both = ((idx >> (n - 1 - a)) & 1) & ((idx >> (n - 1 - b)) & 1)
            self._cz[key] = np.where(both == 1, -1.0, 1.0)
        return self._cz[key]

    def angles(self, X: np.ndarray, TH: np.ndarray) -> np.ndarray:
        """X (M,d) features, TH (n_theta,) or (M,n_theta) -> angle matrix (M, n_slots)."""
        X = np.atleast_2d(np.asarray(X, float))
        M = X.shape[0]
        TH = np.asarray(TH, float)
        if TH.ndim == 1:
            TH = np.broadcast_to(TH, (M, TH.shape[0]))
        A = np.empty((M, self.n_slots))
        A[:, self.x_slot] = X[:, self.x_feat]
        A[:, self.t_slot] = TH[:, self.t_idx]
        return A


# --------------------------------------------------------------------------- gate kernels
def _ry(psi: np.ndarray, ang: np.ndarray, q: int, n: int) -> np.ndarray:
    M = psi.shape[0]
    a, b = 1 << q, 1 << (n - q - 1)
    t = psi.reshape(M, a, 2, b)
    c = np.cos(0.5 * ang).reshape(M, 1, 1)
    s = np.sin(0.5 * ang).reshape(M, 1, 1)
    t0, t1 = t[:, :, 0, :], t[:, :, 1, :]
    out = np.empty_like(t)
    out[:, :, 0, :] = c * t0 - s * t1
    out[:, :, 1, :] = s * t0 + c * t1
    return out.reshape(M, 1 << n)


def _rz(psi: np.ndarray, ang: np.ndarray, q: int, n: int) -> np.ndarray:
    M = psi.shape[0]
    a, b = 1 << q, 1 << (n - q - 1)
    t = psi.reshape(M, a, 2, b)
    ph = np.exp(-0.5j * ang).reshape(M, 1, 1)
    out = np.empty_like(t)
    out[:, :, 0, :] = t[:, :, 0, :] * ph
    out[:, :, 1, :] = t[:, :, 1, :] * np.conj(ph)
    return out.reshape(M, 1 << n)


def _dy(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    """(-i Y/2) psi."""
    M = psi.shape[0]
    a, b = 1 << q, 1 << (n - q - 1)
    t = psi.reshape(M, a, 2, b)
    out = np.empty_like(t)
    out[:, :, 0, :] = -0.5 * t[:, :, 1, :]
    out[:, :, 1, :] = 0.5 * t[:, :, 0, :]
    return out.reshape(M, 1 << n)


def _dz(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    """(-i Z/2) psi."""
    M = psi.shape[0]
    a, b = 1 << q, 1 << (n - q - 1)
    t = psi.reshape(M, a, 2, b)
    out = np.empty_like(t)
    out[:, :, 0, :] = -0.5j * t[:, :, 0, :]
    out[:, :, 1, :] = 0.5j * t[:, :, 1, :]
    return out.reshape(M, 1 << n)


# --------------------------------------------------------------------------- forward / adjoint
def forward(anz: Ansatz, A: np.ndarray) -> np.ndarray:
    M, n = A.shape[0], anz.n
    psi = np.zeros((M, 1 << n), dtype=complex)
    psi[:, 0] = 1.0
    for k, q, q2, slot in anz.ops:
        if k == RY:
            psi = _ry(psi, A[:, slot], q, n)
        elif k == RZ:
            psi = _rz(psi, A[:, slot], q, n)
        else:
            psi = psi * anz.cz_sign(q, q2)
    return psi


def expval_z0(anz: Ansatz, A: np.ndarray) -> np.ndarray:
    psi = forward(anz, A)
    return ((psi.real ** 2 + psi.imag ** 2) * anz._z0).sum(axis=1)


def expval_and_grad(anz: Ansatz, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """<Z_0> and d<Z_0>/d(angle) for every slot, by adjoint differentiation.

    Returns f (M,), G (M, n_slots).
    """
    n = anz.n
    psi = forward(anz, A)
    f = ((psi.real ** 2 + psi.imag ** 2) * anz._z0).sum(axis=1)
    lam = psi * anz._z0
    G = np.zeros(A.shape)
    for k, q, q2, slot in reversed(anz.ops):
        if k == CZ:
            s = anz.cz_sign(q, q2)
            psi = psi * s
            lam = lam * s
            continue
        d = _dy(psi, q, n) if k == RY else _dz(psi, q, n)
        G[:, slot] += 2.0 * (lam.conj() * d).sum(axis=1).real
        ang = -A[:, slot]
        if k == RY:
            psi = _ry(psi, ang, q, n); lam = _ry(lam, ang, q, n)
        else:
            psi = _rz(psi, ang, q, n); lam = _rz(lam, ang, q, n)
    return f, G


def shot_noise(f: np.ndarray, shots: int | None, rng: np.random.Generator) -> np.ndarray:
    """Exact binomial noise of a measured <Z_0>: p = (1+f)/2, k ~ Bin(S, p), f_hat = 2k/S - 1."""
    if shots is None:
        return f
    p = np.clip(0.5 * (1.0 + f), 0.0, 1.0)
    k = rng.binomial(shots, p)
    return 2.0 * k / shots - 1.0
