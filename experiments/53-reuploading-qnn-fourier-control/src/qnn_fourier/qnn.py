"""Data re-uploading QNN on a batched numpy statevector (big-endian, qubit 0 = MSB, the qcore convention).

Circuit (time order), n qubits, L encoding layers, observable Z_0 (``readout="z0"``):

    R_0 ; for l = 1..L: [ S(x) ; E ; (R_l if l < L else R_final) ]

* R_l   : RY(theta) then RZ(phi) on every qubit                     (2n parameters)
* S(x)  : RX(x_q) on qubit q (x_q = the same scalar x for 1-D data, feature q otherwise)
* E     : CZ ring (n = 2: one CZ; n >= 3: CZ(q, q+1 mod n) for every q)
* R_final (z0): RZ then RY on qubit 0 only (2 parameters; the other qubits' final rotations commute with Z_0)
* R_final (parity, observable Z^{(x)n}): RZ then RY on every qubit (2n parameters)

P = 2nL + 2 (z0) or 2n(L + 1) (parity). All rotations are exp(-i a P / 2), so the parameter-shift rule with
shift pi/2 is exact. ``to_circuit`` builds the identical qcore Circuit (used by tests and by the shot-noise arm).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class QNN:
    n: int
    L: int
    readout: str = "z0"          # "z0" or "parity"
    one_d: bool = True            # True: the same scalar x on every qubit; False: feature q on qubit q

    # ------------------------------------------------------------------ layout
    @property
    def n_params(self) -> int:
        return 2 * self.n * self.L + (2 if self.readout == "z0" else 2 * self.n)

    @property
    def n_features(self) -> int:
        return 1 if self.one_d else self.n

    def _layout(self):
        """List of (block, gate, qubit, param_index) in time order for the trainable rotations."""
        k = 0
        blocks = []
        for l in range(self.L):
            blk = []
            for q in range(self.n):
                blk.append(("ry", q, k)); blk.append(("rz", q, k + 1)); k += 2
            blocks.append(blk)
        fin = []
        for q in ([0] if self.readout == "z0" else range(self.n)):
            fin.append(("rz", q, k)); fin.append(("ry", q, k + 1)); k += 2
        blocks.append(fin)
        assert k == self.n_params
        return blocks

    @cached_property
    def blocks(self):
        return self._layout()

    @cached_property
    def ring_edges(self) -> list[tuple[int, int]]:
        if self.n == 1:
            return []
        if self.n == 2:
            return [(0, 1)]
        return [(q, (q + 1) % self.n) for q in range(self.n)]

    @cached_property
    def _cz_diag(self) -> np.ndarray:
        n = self.n; idx = np.arange(2 ** n); d = np.ones(2 ** n)
        for a, b in self.ring_edges:
            ba = (idx >> (n - 1 - a)) & 1; bb = (idx >> (n - 1 - b)) & 1
            d = d * np.where(ba & bb, -1.0, 1.0)
        return d

    @cached_property
    def _obs_diag(self) -> np.ndarray:
        n = self.n; idx = np.arange(2 ** n)
        if self.readout == "z0":
            return np.where((idx >> (n - 1)) & 1, -1.0, 1.0)
        par = np.zeros(2 ** n, dtype=int)
        for q in range(n):
            par ^= (idx >> q) & 1
        return np.where(par, -1.0, 1.0)

    def angles(self, X) -> np.ndarray:
        """Data (B,) or (B, d) -> per-qubit encoding angles (B, n)."""
        X = np.asarray(X, float)
        if self.one_d:
            X = X.reshape(-1)
            return np.repeat(X[:, None], self.n, axis=1)
        X = X.reshape(-1, self.n)
        return X

    # ------------------------------------------------------------------ simulation
    def forward(self, theta, X) -> np.ndarray:
        """theta (P,) or (S, P); X data -> f of shape (B,) or (S, B)."""
        theta = np.asarray(theta, float); single = theta.ndim == 1
        Th = theta.reshape(-1, self.n_params); S = Th.shape[0]
        A = self.angles(X); B = A.shape[0]; n = self.n; dim = 2 ** n
        psi = np.zeros((S * B, dim), dtype=complex); psi[:, 0] = 1.0

        def rot(psi, gate, q, ang):  # ang shape (S*B,)
            v = psi.reshape(S * B, 2 ** q, 2, 2 ** (n - q - 1))
            a0 = v[:, :, 0, :]; a1 = v[:, :, 1, :]
            c = np.cos(ang / 2)[:, None, None]; s = np.sin(ang / 2)[:, None, None]
            out = np.empty_like(v)
            if gate == "ry":
                out[:, :, 0, :] = c * a0 - s * a1; out[:, :, 1, :] = s * a0 + c * a1
            elif gate == "rx":
                out[:, :, 0, :] = c * a0 - 1j * s * a1; out[:, :, 1, :] = -1j * s * a0 + c * a1
            else:  # rz
                out[:, :, 0, :] = (c - 1j * s) * a0; out[:, :, 1, :] = (c + 1j * s) * a1
            return out.reshape(S * B, dim)

        def apply_block(psi, blk):
            for gate, q, k in blk:
                psi = rot(psi, gate, q, np.repeat(Th[:, k], B))
            return psi

        enc = np.tile(A, (S, 1))  # (S*B, n)
        psi = apply_block(psi, self.blocks[0])
        for l in range(1, self.L + 1):
            for q in range(n):
                psi = rot(psi, "rx", q, enc[:, q])
            if self.ring_edges:
                psi = psi * self._cz_diag[None, :]
            psi = apply_block(psi, self.blocks[l])
        f = (np.abs(psi) ** 2) @ self._obs_diag
        f = f.reshape(S, B)
        return f[0] if single else f

    def shifted_thetas(self, theta, idx=None, shift=np.pi / 2) -> np.ndarray:
        theta = np.asarray(theta, float); idx = range(self.n_params) if idx is None else idx
        out = []
        for k in idx:
            e = np.zeros_like(theta); e[k] = shift
            out.append(theta + e); out.append(theta - e)
        return np.array(out)

    def jacobian(self, theta, X, idx=None) -> np.ndarray:
        """Exact parameter-shift Jacobian d f(x_b) / d theta_k, shape (B, |idx|)."""
        F = self.forward(self.shifted_thetas(theta, idx), X)  # (2K, B)
        return (0.5 * (F[0::2] - F[1::2])).T

    # ------------------------------------------------------------------ qcore export
    def to_circuit(self, theta, x_angles, measure: bool = False):
        """qcore Circuit for one data point (x_angles = per-qubit angles, length n)."""
        from qcore import Circuit
        c = Circuit(self.n)

        def blk(b):
            for gate, q, k in b:
                getattr(c, gate)(float(theta[k]), q)
        blk(self.blocks[0])
        for l in range(1, self.L + 1):
            for q in range(self.n):
                c.rx(float(x_angles[q]), q)
            for a, b in self.ring_edges:
                c.cz(a, b)
            blk(self.blocks[l])
        if measure:
            if self.readout == "z0":
                c.measure(0)
            else:
                c.measure_all()
        return c

    def observable(self):
        from qcore import Hamiltonian
        s = ("Z" + "I" * (self.n - 1)) if self.readout == "z0" else "Z" * self.n
        return Hamiltonian([(1.0, s)])

    # ------------------------------------------------------------------ analytic spectrum
    def lightcone_degrees(self) -> np.ndarray:
        """Per-qubit number of encoding gates inside the backward light cone of the observable.

        z0 readout: layer l (1..L) encoding on qubit q reaches Z_0 iff ring_distance(q, 0) <= L - l + 1, so
        D_q = clip(min(L, L + 1 - d_q), 0). Parity readout: every encoding is inside, D_q = L."""
        if self.readout == "parity":
            return np.full(self.n, self.L, dtype=int)
        d = np.array([min(q, self.n - q) for q in range(self.n)])
        return np.clip(np.minimum(self.L, self.L + 1 - d), 0, None).astype(int)

    def degree_bound(self) -> int:
        """Generator-eigenvalue bound of Schuld, Sweke & Meyer for the 1-D model: n L."""
        return self.n * self.L

    def degree_1d(self) -> int:
        """Predicted maximal frequency of the 1-D model (same x on every qubit)."""
        return int(self.lightcone_degrees().sum())


def random_theta(qnn: QNN, rng, size=None) -> np.ndarray:
    shape = (qnn.n_params,) if size is None else (size, qnn.n_params)
    return rng.uniform(0, 2 * np.pi, size=shape)
