"""Lloyd-Garnerone-Zanardi (LGZ) Betti-number estimation on the simplex register.

Reference: S. Lloyd, S. Garnerone, P. Zanardi, "Quantum algorithms for topological and
geometric analysis of data", Nat. Commun. 7, 10138 (2016), arXiv:1408.3106.

Register
--------
``n`` qubits for ``n`` vertices; the computational basis state ``|x>`` with Hamming weight
``k+1`` is the ``k``-simplex whose vertices are the positions of the 1s. Following qcore,
qubit 0 is the most significant bit, so ``index(x) = sum_v x_v 2^(n-1-v)``.

The boundary operator on the register is

    d |x> = sum_{i} (-1)^{rank(v_i, x)} |x \\ {v_i}>,

with ``rank`` the position of ``v_i`` in the sorted vertex list of ``x``; columns are restricted
to bitstrings that are simplices of the complex (a projector ``P`` onto the clique complex, which
LGZ realise with a Grover-style membership test). The Dirac operator is ``B = P(d + d^T)P`` and
``B^2 = d d^T + d^T d`` is block-diagonal in Hamming weight, its weight-(k+1) block being exactly
the classical combinatorial Laplacian ``L_k``. Hence ``beta_k = dim ker B^2|_{weight k+1}``.

QPE
---
``U = e^{i L t}`` with ``t = 2 pi / Lambda`` and ``Lambda = n + 1 > lambda_max(L_k)``
(Duval-Reiner: every eigenvalue of a combinatorial Laplacian on ``n`` vertices is <= n), so an
eigenvalue ``lambda`` has phase ``phi = lambda / Lambda in [0, 1)``. With ``m`` ancillas, an exact
zero eigenvalue returns the all-zero phase register with probability 1, so

    E[fraction of runs reading 0] = beta_k / n_k + leakage(m),

the leakage being ``sum_{lambda != 0} sin^2(pi 2^m phi) / (2^m sin(pi phi))^2 / n_k``.

*Deviation from the qcore backend API* (as in experiment 19 §3): ``e^{i L t}`` is not a Pauli sum,
so it is applied as a dense matrix on the register instead of being compiled into the IR --- no
Trotterisation, no block-encoding. Everything else (Hadamard layer, the m controlled powers, the
inverse QFT as its gate sequence, the ancilla measurement) is simulated gate by gate on the joint
``2^m x 2^n`` statevector. qcore's backend is used for the initial-state / Hadamard-ancilla
consistency check only.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from .complex import CliqueComplex

__all__ = ["state_index", "dirac_operator", "full_laplacian", "simplex_state_indices",
           "spectral_bound", "spectrum_info", "unitary_powers", "qpe_ancilla_probs",
           "inverse_qft", "zero_phase_probs", "lgz_sample", "m_required",
           "controlled_u_calls", "leakage_bias"]

_H1 = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


# ------------------------------------------------------------------ register encoding
def state_index(vertices, n: int) -> int:
    """Basis index of the simplex ``vertices`` on the n-qubit register (qubit 0 = MSB)."""
    idx = 0
    for v in vertices:
        idx |= 1 << (n - 1 - v)
    return idx


def dirac_operator(cx: CliqueComplex) -> np.ndarray:
    """B = P(d + d^T)P as a dense 2^n x 2^n real symmetric matrix."""
    n = cx.n
    D = 1 << n
    if n > 14:
        raise ValueError("dense Dirac operator only for n <= 14")
    Bd = np.zeros((D, D))
    for k in range(1, cx.dim + 1):
        for s in cx.simplices[k]:
            j = state_index(s, n)
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                Bd[state_index(face, n), j] += -1.0 if i % 2 else 1.0
    return Bd + Bd.T


def full_laplacian(B: np.ndarray) -> np.ndarray:
    """B^2 = d d^T + d^T d on the whole register."""
    return B @ B


def simplex_state_indices(cx: CliqueComplex, k: int) -> np.ndarray:
    """Register basis indices of the k-simplices, in ``cx.simplices[k]`` order."""
    return np.array([state_index(s, cx.n) for s in cx.simplices[k]], dtype=int)


# ------------------------------------------------------------------ spectrum
def spectral_bound(n: int) -> float:
    """Lambda > lambda_max(L_k) for any simplicial complex on n vertices (Duval-Reiner: <= n)."""
    return float(n + 1)


def spectrum_info(L: np.ndarray, tol: float = 1e-8) -> dict:
    """Eigenvalues of a combinatorial Laplacian: kernel dimension, smallest non-zero, largest."""
    if L.size == 0:
        return {"n_k": 0, "kernel_dim": 0, "lambda_min": None, "lambda_max": 0.0}
    ev = np.linalg.eigvalsh(L)
    nz = ev[ev > tol]
    return {"n_k": int(L.shape[0]), "kernel_dim": int((ev <= tol).sum()),
            "lambda_min": float(nz.min()) if nz.size else None,
            "lambda_max": float(ev.max())}


def m_required(lambda_min: float | None, Lambda: float) -> int | None:
    """Smallest m with phase resolution 2^-m <= lambda_min / Lambda."""
    if lambda_min is None or lambda_min <= 0:
        return None
    return int(math.ceil(math.log2(Lambda / lambda_min)))


def controlled_u_calls(S: int, m: int) -> int:
    """Controlled-e^{iLt} applications for S QPE runs with m ancillas: S * (2^m - 1)."""
    return int(S) * ((1 << int(m)) - 1)


def leakage_bias(L: np.ndarray, Lambda: float, m: int, tol: float = 1e-8) -> float:
    """Analytic contribution of the non-zero eigenvalues to P(phase register = 0), in units of
    simplices: sum_{lambda != 0} Fejer(2^m lambda/Lambda)."""
    if L.size == 0:
        return 0.0
    ev = np.linalg.eigvalsh(L)
    nz = ev[ev > tol]
    if nz.size == 0:
        return 0.0
    N = float(1 << m)
    phi = nz / Lambda
    num = np.sin(np.pi * N * phi) ** 2
    den = (N * np.sin(np.pi * phi)) ** 2
    return float(np.sum(np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)))


# ------------------------------------------------------------------ gate-level simulation
def _apply_1q(psi: np.ndarray, axis: int, U: np.ndarray) -> np.ndarray:
    psi = np.moveaxis(psi, axis, 0)
    a, b = psi[0], psi[1]
    out = np.stack([U[0, 0] * a + U[0, 1] * b, U[1, 0] * a + U[1, 1] * b], axis=0)
    return np.moveaxis(out, 0, axis)


def _cphase(psi: np.ndarray, ax_c: int, ax_t: int, phi: float) -> np.ndarray:
    sl = [slice(None)] * psi.ndim
    sl[ax_c] = 1
    sl[ax_t] = 1
    psi[tuple(sl)] *= np.exp(1j * phi)
    return psi


def inverse_qft(psi: np.ndarray, axes) -> np.ndarray:
    """Inverse QFT applied gate by gate (swaps, controlled phases, Hadamards) on `axes`
    (axes[0] = most significant ancilla). Verified against the inverse DFT matrix in tests."""
    ax = list(axes)
    m = len(ax)
    for q in range(m // 2):
        psi = np.swapaxes(psi, ax[q], ax[m - 1 - q])
    for q in reversed(range(m)):
        for r in reversed(range(q + 1, m)):
            psi = _cphase(psi, ax[r], ax[q], -2 * np.pi / (1 << (r - q + 1)))
        psi = _apply_1q(psi, ax[q], _H1)
    return psi


def unitary_powers(L: np.ndarray, t: float, m: int) -> list[np.ndarray]:
    """[U^(2^0), ..., U^(2^(m-1))] for U = e^{i L t}, by repeated squaring."""
    U = expm(1j * t * L)
    out = [U]
    for _ in range(m - 1):
        out.append(out[-1] @ out[-1])
    return out


def qpe_ancilla_probs(Us: list[np.ndarray], psi0: np.ndarray, m: int,
                      chunk: int | None = None) -> np.ndarray:
    """Textbook QPE, simulated gate by gate on the joint (2^m x D) statevector.

    ``psi0``: (B, D) batch of register input states. Returns (B, 2^m) ancilla outcome
    probabilities. Ancilla a in 0..m-1 (a = 0 most significant) controls U^(2^(m-1-a)).
    """
    psi0 = np.asarray(psi0, dtype=complex)
    B_, D = psi0.shape
    if chunk is not None and B_ > chunk:
        return np.concatenate([qpe_ancilla_probs(Us, psi0[i:i + chunk], m)
                               for i in range(0, B_, chunk)], axis=0)
    psi = np.zeros((B_, 1 << m, D), dtype=complex)
    psi[:, 0, :] = psi0
    psi = psi.reshape((B_,) + (2,) * m + (D,))
    for a in range(m):                                  # Hadamard layer on the ancillas
        psi = _apply_1q(psi, 1 + a, _H1)
    for a in range(m):                                  # controlled-U^(2^(m-1-a))
        U = Us[m - 1 - a]
        sl = [slice(None)] * psi.ndim
        sl[1 + a] = 1
        blk = psi[tuple(sl)]
        psi[tuple(sl)] = (blk.reshape(-1, D) @ U.T).reshape(blk.shape)
    psi = inverse_qft(psi, range(1, m + 1))
    psi = np.ascontiguousarray(psi).reshape(B_, 1 << m, D)
    return (np.abs(psi) ** 2).sum(axis=2)


# ------------------------------------------------------------------ the LGZ procedure
def zero_phase_probs(L: np.ndarray, Lambda: float, m: int,
                     embed: tuple[np.ndarray, int] | None = None,
                     chunk: int | None = None) -> np.ndarray:
    """P(phase register reads 0) for each k-simplex basis state of the maximally mixed input.

    ``embed=(indices, n)`` runs the circuit on the full 2^n register (the simplex indices tell
    where the k-simplices sit); otherwise the weight-(k+1) block is propagated directly. The two
    are numerically identical because B^2 is block-diagonal in Hamming weight and the projector
    P keeps the input inside the complex -- a simulation shortcut, not a change of algorithm
    (asserted in tests).
    """
    nk = L.shape[0]
    if nk == 0:
        return np.zeros(0)
    t = 2 * np.pi / Lambda
    if embed is None:
        Us = unitary_powers(L, t, m)
        psi0 = np.eye(nk, dtype=complex)
        return qpe_ancilla_probs(Us, psi0, m, chunk=chunk)[:, 0]
    idx, n = embed
    D = 1 << n
    Lfull = np.zeros((D, D))
    Lfull[np.ix_(idx, idx)] = L
    Us = unitary_powers(Lfull, t, m)
    psi0 = np.zeros((nk, D), dtype=complex)
    psi0[np.arange(nk), idx] = 1.0
    return qpe_ancilla_probs(Us, psi0, m, chunk=chunk or 8)[:, 0]


def lgz_sample(p0: np.ndarray, S: int, rng: np.random.Generator) -> dict:
    """S runs of the LGZ procedure: draw a uniformly random k-simplex (= one sample of the
    maximally mixed state rho_k), run QPE, record whether the phase register read 0."""
    nk = p0.shape[0]
    if nk == 0:
        return {"estimate": 0.0, "fraction": 0.0, "hits": np.zeros(0, dtype=float)}
    picks = rng.integers(0, nk, size=S)
    hits = (rng.random(S) < p0[picks]).astype(float)
    return {"estimate": float(nk * hits.mean()), "fraction": float(hits.mean()), "hits": hits}
