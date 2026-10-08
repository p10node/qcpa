"""Distributions over configurations that can be sampled and evaluated: a dense amplitude table (statevector or
exact-diagonalisation ground state) or a matrix-product state (DMRG ground state, MPS Trotter state).

MPS sampling is batched and exact for the stored MPS: the tensors are kept right-canonical (Σ_s A^s A^s† = 1 for every
site but the first), so the probability of a prefix (s_0 … s_k) is ||A^{s_0} … A^{s_k}||² and all M samples are drawn
site by site with one (M × χ) · (χ × χ) product per site and physical value."""
from __future__ import annotations

import numpy as np

from .models import U64, SpinModel


class DenseState:
    """Amplitudes on an explicit, sorted configuration list (zero elsewhere)."""

    def __init__(self, configs: np.ndarray, amps: np.ndarray):
        configs = np.asarray(configs, dtype=U64)
        o = np.argsort(configs)
        self.configs = configs[o]
        a = np.asarray(amps)[o]
        p = np.abs(a) ** 2
        self.p = p / p.sum()
        self._cdf = np.cumsum(self.p)

    @classmethod
    def from_statevector(cls, psi: np.ndarray, tol: float = 0.0):
        p = np.abs(psi) ** 2
        keep = np.flatnonzero(p > tol)
        return cls(keep.astype(U64), psi[keep])

    def sample(self, M: int, rng: np.random.Generator) -> np.ndarray:
        idx = np.searchsorted(self._cdf, rng.random(M) * self._cdf[-1], side="right")
        return self.configs[np.minimum(idx, self.configs.size - 1)]

    def prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=U64)
        i = np.minimum(np.searchsorted(self.configs, x), self.configs.size - 1)
        return np.where(self.configs[i] == x, self.p[i], 0.0)

    def sum_p2(self) -> float:
        return float(np.sum(self.p ** 2))


class MPSState:
    """Right-canonical MPS as a list of (left, phys, right) arrays; qubit q = site q."""

    def __init__(self, arrays: list[np.ndarray], meta: dict | None = None):
        self.arrays = [np.asarray(a) for a in arrays]
        self.n = len(self.arrays)
        self.meta = meta or {}

    @classmethod
    def from_quimb(cls, mps, max_bond: int | None = None, meta: dict | None = None):
        psi = mps.copy()
        if max_bond is not None and psi.max_bond() > max_bond:
            psi.compress(max_bond=max_bond, cutoff=1e-12)
        psi.right_canonize()
        psi.permute_arrays("lpr")
        n = psi.L
        arrs = []
        for k, a in enumerate(psi.arrays):
            a = np.asarray(a)
            if n == 1:
                a = a.reshape(1, -1, 1)
            elif k == 0:
                a = a.reshape(1, *a.shape)
            elif k == n - 1:
                a = a.reshape(*a.shape, 1)
            arrs.append(a)
        nrm = np.sqrt(np.sum(np.abs(arrs[0]) ** 2))
        arrs[0] = arrs[0] / nrm
        return cls(arrs, meta)

    @property
    def max_bond(self) -> int:
        return max(a.shape[2] for a in self.arrays)

    def sample(self, M: int, rng: np.random.Generator, chunk: int = 20000) -> np.ndarray:
        out = []
        for s in range(0, M, chunk):
            m = min(chunk, M - s)
            v = np.ones((m, 1), dtype=self.arrays[0].dtype)
            x = np.zeros(m, dtype=U64)
            for k, A in enumerate(self.arrays):
                w0, w1 = v @ A[:, 0, :], v @ A[:, 1, :]
                p0 = np.sum(np.abs(w0) ** 2, axis=1)
                p1 = np.sum(np.abs(w1) ** 2, axis=1)
                b = rng.random(m) * (p0 + p1) >= p0
                v = np.where(b[:, None], w1, w0) / np.sqrt(np.where(b, p1, p0))[:, None]
                x |= b.astype(U64) << U64(self.n - 1 - k)
            out.append(x)
        return np.concatenate(out)

    def amplitude(self, x: np.ndarray, chunk: int = 20000) -> np.ndarray:
        x = np.asarray(x, dtype=U64)
        out = []
        for s in range(0, x.size, chunk):
            xs = x[s:s + chunk]
            v = np.ones((xs.size, 1), dtype=self.arrays[0].dtype)
            for k, A in enumerate(self.arrays):
                b = ((xs >> U64(self.n - 1 - k)) & U64(1)).astype(bool)
                v = np.where(b[:, None], v @ A[:, 1, :], v @ A[:, 0, :])
            out.append(v[:, 0])
        return np.concatenate(out) if out else np.zeros(0)

    def prob(self, x: np.ndarray) -> np.ndarray:
        return np.abs(self.amplitude(x)) ** 2

    def to_dense(self) -> np.ndarray:
        x = np.arange(2 ** self.n, dtype=U64)
        return self.amplitude(x)

    def save(self, path, **extra) -> None:
        np.savez_compressed(path, n=self.n, **{f"A{k}": a for k, a in enumerate(self.arrays)}, **extra)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        n = int(d["n"])
        return cls([d[f"A{k}"] for k in range(n)]), {k: d[k] for k in d.files if not k.startswith("A") and k != "n"}


def uniform_sector(model: SpinModel, M: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random configurations in the symmetry sector (XXZ: Hamming weight n_up; TFIM: all 2^n)."""
    if model.kind == "xxz":
        order = rng.random((M, model.n)).argsort(axis=1)[:, :model.n_up]
        b = np.zeros((M, model.n), dtype=np.uint8)
        np.put_along_axis(b, order, 1, axis=1)
        return model.from_bits(b)
    b = rng.integers(0, 2, size=(M, model.n), dtype=np.uint8)
    return model.from_bits(b)


def flip_noise(model: SpinModel, x: np.ndarray, p_flip: float, rng: np.random.Generator) -> np.ndarray:
    """Independent bit flips with probability p_flip (readout-error model)."""
    if p_flip <= 0:
        return np.asarray(x, dtype=U64)
    b = (rng.random((len(x), model.n)) < p_flip).astype(np.uint8)
    return np.asarray(x, dtype=U64) ^ model.from_bits(b)
