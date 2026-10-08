"""Exact contraction of a sequential-circuit MPS (or a noisy version of it) for any L, in numpy.

Everything is phrased with *instruments* on the bond register: K[r] (χ² × χ², r = recorded bit) acting on vec(ρ)
(row-major, vec(A ρ B) = (A ⊗ Bᵀ) vec ρ). The ideal instrument is K[s] = A^s ⊗ conj(A^s). E = K[0] + K[1] is the
transfer channel (trace preserving, so everything to the right of the last observed site contracts to the trace).

    ⟨Z_i⟩            = tr K_Z E^{i−1} ρ0,                      K_Z = K[0] − K[1]
    ⟨Z_i Z_{i+r}⟩    = tr K_Z E^{r−1} K_Z E^{i−1} ρ0
    P(x_i … x_{i+m−1}) = tr K[x_{i+m−1}] ⋯ K[x_i] E^{i−1} ρ0

A per-site instrument list (length L) is accepted wherever one instrument is (site-dependent readout / idle error of
the unitary baseline).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .states import StateSpec, apply_gate, init_state, tensors


def ideal_instrument(spec: StateSpec) -> np.ndarray:
    A = tensors(spec)
    return np.stack([np.kron(A[s], A[s].conj()) for s in (0, 1)])


def vec_rho(psi: np.ndarray) -> np.ndarray:
    return np.outer(psi, psi.conj()).reshape(-1)


def trace_vec(chi: int) -> np.ndarray:
    return np.eye(chi).reshape(-1)


def _per_site(K, L):
    if isinstance(K, list):
        if len(K) < L:
            raise ValueError("per-site instrument list shorter than L")
        return K
    return [K] * L


class Chain:
    """Exact statistics of L sites from an instrument (or per-site instruments) and an initial bond vector."""

    def __init__(self, K, rho0: np.ndarray, L: int):
        self.L = L
        self.Ks = _per_site(K, L)
        self.chi = int(round(math.sqrt(self.Ks[0].shape[1])))
        self.tr = trace_vec(self.chi)
        self.E = [k[0] + k[1] for k in self.Ks]
        self.KZ = [k[0] - k[1] for k in self.Ks]
        v = np.asarray(rho0, dtype=complex).reshape(-1)
        left = [v]
        for i in range(L - 1):
            v = self.E[i] @ v
            left.append(v)
        self.left = left              # left[i] = bond state before site i+1 (0-based i)

    # -------------------------------------------------------------- one- and two-point functions
    def z(self) -> np.ndarray:
        return np.array([float(np.real(self.tr @ (self.KZ[i] @ self.left[i]))) for i in range(self.L)])

    def zz_matrix(self) -> np.ndarray:
        """ZZ[i, j] = ⟨Z_i Z_j⟩ (0-based, symmetric, diagonal 1); all anchors propagated together (O(L) matmuls)."""
        L = self.L
        M = np.eye(L)
        W = np.zeros((self.chi ** 2, 0), dtype=complex)
        for j in range(L):
            if W.shape[1]:
                M[:j, j] = np.real(self.tr @ (self.KZ[j] @ W))
                M[j, :j] = M[:j, j]
                W = self.E[j] @ W
            W = np.concatenate([W, (self.KZ[j] @ self.left[j])[:, None]], axis=1)
        return M

    def cov_matrix(self) -> np.ndarray:
        """Connected correlations C[i, j] = ⟨Z_i Z_j⟩ − ⟨Z_i⟩⟨Z_j⟩."""
        z = self.z()
        return self.zz_matrix() - np.outer(z, z)

    def zz_from(self, i: int, rmax: int) -> np.ndarray:
        """⟨Z_i Z_{i+r}⟩ for r = 1 … rmax (0-based i)."""
        out = []
        w = self.KZ[i] @ self.left[i]
        for j in range(i + 1, min(self.L, i + rmax + 1)):
            out.append(float(np.real(self.tr @ (self.KZ[j] @ w))))
            w = self.E[j] @ w
        return np.array(out)

    # -------------------------------------------------------------- marginals and sampling
    def window_marginals(self, m: int) -> np.ndarray:
        """P[i, x] for every window of m consecutive sites starting at i (0-based), x = big-endian integer of
        (x_i … x_{i+m−1}); shape (L − m + 1, 2^m)."""
        L = self.L
        out = np.zeros((L - m + 1, 2 ** m))
        for i in range(L - m + 1):
            vs = {(): self.left[i]}
            for d in range(m):
                vs = {key + (b,): self.Ks[i + d][b] @ v for key, v in vs.items() for b in (0, 1)}
            for key, v in vs.items():
                x = int("".join(map(str, key)), 2)
                out[i, x] = float(np.real(self.tr @ v))
        return out

    def prob(self, bits) -> float:
        v = self.left[0]
        for i, b in enumerate(bits):
            v = self.Ks[i][int(b)] @ v
        return float(np.real(self.tr @ v))

    def sample(self, shots: int, rng: np.random.Generator) -> np.ndarray:
        """Exact sequential sampling (shots × L uint8) — the 'ideal sampler' control at the device's shot count."""
        out = np.zeros((shots, self.L), dtype=np.uint8)
        V = np.tile(self.left[0], (shots, 1))
        for i in range(self.L):
            v1 = V @ self.Ks[i][1].T
            p1 = np.real(v1 @ self.tr)
            v0 = V @ self.Ks[i][0].T
            p0 = np.real(v0 @ self.tr)
            pr1 = np.clip(p1 / (p0 + p1), 0, 1)
            b = rng.random(shots) < pr1
            out[:, i] = b
            V = np.where(b[:, None], v1 / np.maximum(p1, 1e-300)[:, None], v0 / np.maximum(p0, 1e-300)[:, None])
        return out


def chain(spec: StateSpec, L: int, K=None, rho0=None) -> Chain:
    if K is None:
        K = ideal_instrument(spec)
    if rho0 is None:
        rho0 = vec_rho(init_state(spec))
    return Chain(K, rho0, L)


# ----------------------------------------------------------------------------- transfer-matrix correlation length
def transfer_spectrum(spec: StateSpec) -> np.ndarray:
    E = ideal_instrument(spec).sum(axis=0)
    ev = np.linalg.eigvals(E)
    return ev[np.argsort(-np.abs(ev))]


def correlation_modes(K: np.ndarray, rho_ss: np.ndarray | None = None, tol: float = 1e-10) -> list[tuple[complex, complex]]:
    """Spectral decomposition of the bulk connected ZZ function: C(r) = Σ_k c_k λ_k^{r−1} (r ≥ 1), with λ_k the
    eigenvalues of E other than 1 and c_k = tr K_Z P_k K_Z ρ_ss (P_k the spectral projector). Modes with |c_k| < tol
    are invisible in Z-basis correlations and are dropped."""
    E = K[0] + K[1]
    KZ = K[0] - K[1]
    chi = int(round(math.sqrt(E.shape[0])))
    tr = trace_vec(chi)
    w, V = np.linalg.eig(E)
    Vi = np.linalg.inv(V)
    if rho_ss is None:
        k1 = int(np.argmin(np.abs(w - 1)))
        rho_ss = V[:, k1] / (tr @ V[:, k1])
    out = []
    for k in range(len(w)):
        if abs(w[k] - 1) < 1e-9:
            continue
        P = np.outer(V[:, k], Vi[k])
        c = tr @ KZ @ P @ KZ @ rho_ss
        if abs(c) > tol:
            out.append((complex(w[k]), complex(c)))
    return sorted(out, key=lambda t: -abs(t[0]))


def steady_state(K: np.ndarray) -> np.ndarray:
    E = K[0] + K[1]
    chi = int(round(math.sqrt(E.shape[0])))
    w, V = np.linalg.eig(E)
    k1 = int(np.argmin(np.abs(w - 1)))
    v = V[:, k1]
    return v / (trace_vec(chi) @ v)


def xi_from_instrument(K: np.ndarray, tol: float = 1e-10) -> dict:
    """Bulk Z-basis correlation length from the transfer matrix: ξ = −1/ln|λ*| with λ* the largest-modulus mode that
    couples to Z_i Z_{i+r} (correlation_modes); also the oscillation angle when λ* is complex."""
    E = K[0] + K[1]
    if int(np.sum(np.abs(np.linalg.eigvals(E)) > 1 - 1e-9)) > 1:      # degenerate fixed points (GHZ): no decay
        return {"xi": math.inf, "lambda": 1.0, "lambda_arg": 0.0, "modes": []}
    modes = correlation_modes(K, tol=tol)
    if not modes:
        return {"xi": 0.0, "lambda": 0.0, "modes": []}
    lam = modes[0][0]
    a = abs(lam)
    xi = math.inf if a >= 1 - 1e-12 else (0.0 if a < 1e-15 else -1.0 / math.log(a))
    return {"xi": xi, "lambda": float(a), "lambda_arg": float(np.angle(lam)),
            "modes": [(float(abs(l)), float(np.angle(l)), float(abs(c))) for l, c in modes]}


def bulk_values(K: np.ndarray, rmax: int = 40) -> dict:
    """Translation-invariant (bulk, i → ∞) ⟨Z⟩ and ⟨Z_0 Z_r⟩, r = 1 … rmax."""
    rho = steady_state(K)
    E, KZ = K[0] + K[1], K[0] - K[1]
    chi = int(round(math.sqrt(E.shape[0])))
    tr = trace_vec(chi)
    z = float(np.real(tr @ KZ @ rho))
    w = KZ @ rho
    zz = []
    for _ in range(rmax):
        zz.append(float(np.real(tr @ KZ @ w)))
        w = E @ w
    return {"z": z, "zz": np.array(zz)}


# ----------------------------------------------------------------------------- brute force (tests)
def brute_force_distribution(spec: StateSpec, L: int) -> np.ndarray:
    """Statevector of bond + L site qubits (no reuse, no measurement), bond traced out; P over big-endian site
    strings (site 1 most significant). Exponential: tests only (L + k ≤ 14)."""
    k = spec.k
    n = k + L
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1
    for g in spec.init:
        psi = apply_gate(psi, n, g)
    for i in range(L):
        qmap = list(range(k)) + [k + i]          # bond qubits, then site i's qubit as the local physical qubit
        for g in spec.step:
            psi = apply_gate(psi, n, (g[0], tuple(qmap[q] for q in g[1]), g[2] if len(g) > 2 else ()))
    p = np.abs(psi) ** 2
    p = p.reshape(2 ** k, 2 ** L).sum(axis=0)
    return p


def mps_distribution(spec: StateSpec, L: int, K=None) -> np.ndarray:
    c = chain(spec, L, K)
    return np.array([c.prob(bits) for bits in itertools.product((0, 1), repeat=L)])


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())
