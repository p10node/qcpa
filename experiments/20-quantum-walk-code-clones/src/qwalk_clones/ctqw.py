"""Continuous-time quantum walk primitives, computed classically by exact diagonalisation.

A CTQW on a graph with n vertices (Farhi & Gutmann, quant-ph/9706062) is the one-particle
Schrodinger evolution on the vertex Hilbert space C^n:

    |psi(t)> = U(t) |psi(0)>,   U(t) = exp(-i H t),   H = A  (or L = D - A)

with optional on-site potential ``H = A + diag(V)``.  Nothing here is a qubit circuit: the walk
lives on an m-vertex *graph*, not on m qubits.  See README section 6.

Key objects:

* **mixing matrix** ``M(t)_uv = |U(t)_uv|^2`` -- doubly stochastic for every t.
* **average mixing matrix** ``Mbar = lim_T (1/T) int_0^T M(t) dt = sum_lambda P_lambda o P_lambda``
  where ``P_lambda`` are the spectral idempotents of H and ``o`` is the Hadamard product
  (Godsil, "Average mixing of continuous quantum walks", JCTA 120(7), 2013; arXiv:1103.2578).
  ``Mbar`` is symmetric, doubly stochastic and positive semidefinite (Schur product theorem).
* **dephased density matrix** ``rho = lim_T (1/T) int_0^T |psi(t)><psi(t)| dt
  = sum_lambda P_lambda |psi0><psi0| P_lambda``.  Its spectrum is ``{ ||P_lambda psi0||^2 }``,
  because the blocks are mutually orthogonal and rank one inside each eigenspace -- which is why
  no n x n eigendecomposition of rho is ever needed here.
"""
from __future__ import annotations

import numpy as np

LOG2 = np.log(2.0)


# --------------------------------------------------------------------------- spectra
def hamiltonian(A: np.ndarray, potential: np.ndarray | None = None, laplacian: bool = False) -> np.ndarray:
    H = (np.diag(A.sum(1)) - A) if laplacian else A.copy()
    if potential is not None:
        H = H + np.diag(potential)
    return H


def eig_groups(H: np.ndarray, tol: float = 1e-8):
    """``eigh`` plus a grouping of (numerically) degenerate eigenvalues.

    Returns ``(w, V, groups)`` where ``groups`` is a list of index arrays into the columns of V.
    Graphs coming from ASTs have many automorphisms, so degenerate eigenvalues are the rule, not
    the exception; treating them as simple would give the wrong spectral idempotents.
    """
    w, V = np.linalg.eigh(H)
    scale = tol * (1.0 + float(np.max(np.abs(w)))) if w.size else tol
    groups, start = [], 0
    for i in range(1, len(w) + 1):
        if i == len(w) or w[i] - w[i - 1] > scale:
            groups.append(np.arange(start, i))
            start = i
    return w, V, groups


def unitary(H: np.ndarray, t: float) -> np.ndarray:
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * w * t)) @ V.conj().T


def mixing_matrix(H: np.ndarray, t: float) -> np.ndarray:
    U = unitary(H, t)
    return np.abs(U) ** 2


def amm_from_eig(V: np.ndarray, groups) -> np.ndarray:
    """``sum_lambda P_lambda o P_lambda`` from a ready eigendecomposition.

    Simple eigenvalues are handled in one BLAS call (``P o P = outer(v^2, v^2)`` so their total
    contribution is ``(V^2)(V^2)^T``); only genuinely degenerate eigenspaces need a projector.
    """
    single = np.array([g[0] for g in groups if len(g) == 1], dtype=int)
    M = np.zeros((V.shape[0], V.shape[0]))
    if single.size:
        W = V[:, single] ** 2
        M += W @ W.T
    for g in groups:
        if len(g) == 1:
            continue
        Vg = V[:, g]
        P = Vg @ Vg.T
        M += P * P
    return M


def average_mixing_matrix(H: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """``Mbar = sum_lambda P_lambda o P_lambda`` (Godsil 2013)."""
    _, V, groups = eig_groups(H, tol)
    return amm_from_eig(V, groups)


def dephased_spectrum(H: np.ndarray, psi0: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Eigenvalues of the time-averaged density matrix of a CTQW started in ``psi0``."""
    _, V, groups = eig_groups(H, tol)
    a = V.T @ psi0
    return np.array([float(np.sum(a[g] ** 2)) for g in groups])


def dephased_density(H: np.ndarray, psi0: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Dense reference implementation of ``sum_lambda P psi psi^T P`` (used by the tests)."""
    _, V, groups = eig_groups(H, tol)
    rho = np.zeros(H.shape)
    for g in groups:
        Vg = V[:, g]
        P = Vg @ Vg.T
        v = P @ psi0
        rho += np.outer(v, v)
    return rho


# --------------------------------------------------------------------------- entropies
def entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)) / LOG2)


def von_neumann_entropy(rho: np.ndarray) -> float:
    return entropy_bits(np.clip(np.linalg.eigvalsh((rho + rho.T) / 2.0), 0.0, None))


def jsd_spectra(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (bits) between two spectra, zero-padded to a common length.

    Equal to the quantum JSD of two commuting density operators with these spectra; this is the
    simple, size-agnostic CTQW similarity documented in README section 3.3.
    """
    p, q = np.sort(np.asarray(p, float))[::-1], np.sort(np.asarray(q, float))[::-1]
    n = max(len(p), len(q))
    p = np.pad(p, (0, n - len(p)))
    q = np.pad(q, (0, n - len(q)))
    return float(entropy_bits((p + q) / 2.0) - 0.5 * (entropy_bits(p) + entropy_bits(q)))


# --------------------------------------------------------------------------- composite walk
def composite_adjacency(A1: np.ndarray, A2: np.ndarray, bridge: str = "complete") -> np.ndarray:
    """Union of G1 and G2 plus bridging edges (Bai et al. 2015; Rossi et al. PRE 91, 022815).

    ``complete`` -- every vertex of G1 joined to every vertex of G2 (the construction used when
    the two graphs have different orders).  ``degree`` -- only vertex pairs with equal degree.
    """
    n1, n2 = A1.shape[0], A2.shape[0]
    A = np.zeros((n1 + n2, n1 + n2))
    A[:n1, :n1] = A1
    A[n1:, n1:] = A2
    if bridge == "complete":
        B = np.ones((n1, n2))
    elif bridge == "degree":
        B = (A1.sum(1)[:, None] == A2.sum(1)[None, :]).astype(float)
    else:  # pragma: no cover
        raise ValueError(bridge)
    A[:n1, n1:] = B
    A[n1:, :n1] = B.T
    return A


def degree_state(degrees: np.ndarray, n_total: int, offset: int) -> np.ndarray:
    """Degree-weighted amplitude state supported on one half of the composite graph."""
    psi = np.zeros(n_total)
    d = np.asarray(degrees, float)
    if d.sum() <= 0:
        d = np.ones_like(d)
    psi[offset: offset + len(d)] = np.sqrt(d / d.sum())
    return psi


def _mix_eigs(p1: np.ndarray, p2: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Spectrum of ``(rho1 + rho2)/2`` given, per eigenspace, ``||P psi1||^2``, ``||P psi2||^2``
    and ``<P psi1, P psi2>``.  Inside each eigenspace the mixture is rank <= 2 and its non-zero
    eigenvalues are those of ``0.5 * [[p1, c], [c, p2]]``."""
    half = (p1 + p2) / 2.0
    disc = np.sqrt(np.maximum(((p1 - p2) / 2.0) ** 2 + c ** 2, 0.0))
    return np.concatenate([0.5 * (half + disc), 0.5 * (half - disc)])


def qjsd_composite(A1: np.ndarray, A2: np.ndarray, pot1: np.ndarray | None = None,
                   pot2: np.ndarray | None = None, bridge: str = "complete",
                   tol: float = 1e-8) -> tuple[float, float]:
    """Quantum Jensen-Shannon divergence between two CTQWs on the composite of G1 and G2.

    Returns ``(qjsd_split, qjsd_pm)`` in bits, both in [0, 1]:

    * ``qjsd_split`` uses the two degree-weighted states supported on V1 and on V2;
    * ``qjsd_pm`` uses the symmetric / antisymmetric superpositions
      ``psi_pm = (psi1 +- psi2)/sqrt(2)`` -- the pair used by Rossi, Torsello & Hancock.

    Both compare the *time-averaged* (dephased) density operators, so no evolution time has to be
    chosen and the value is permutation invariant.  (For pure states the overlap is conserved by
    the unitary, so a fixed-t variant of this construction is identically 1 bit; dephasing is what
    makes the divergence informative.)
    """
    n1, n2 = A1.shape[0], A2.shape[0]
    A = composite_adjacency(A1, A2, bridge)
    pot = None
    if pot1 is not None or pot2 is not None:
        pot = np.concatenate([
            np.zeros(n1) if pot1 is None else pot1,
            np.zeros(n2) if pot2 is None else pot2,
        ])
    H = hamiltonian(A, pot)
    _, V, groups = eig_groups(H, tol)
    psi1 = degree_state(A1.sum(1), n1 + n2, 0)
    psi2 = degree_state(A2.sum(1), n1 + n2, n1)
    a, b = V.T @ psi1, V.T @ psi2
    ap, am = (a + b) / np.sqrt(2.0), (a - b) / np.sqrt(2.0)

    def divergence(x: np.ndarray, y: np.ndarray) -> float:
        p1 = np.array([np.sum(x[g] ** 2) for g in groups])
        p2 = np.array([np.sum(y[g] ** 2) for g in groups])
        c = np.array([np.sum(x[g] * y[g]) for g in groups])
        s_mix = entropy_bits(_mix_eigs(p1, p2, c))
        return float(s_mix - 0.5 * (entropy_bits(p1) + entropy_bits(p2)))

    return divergence(a, b), divergence(ap, am)
