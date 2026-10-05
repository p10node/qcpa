"""Discrete Poisson operators for the projection step, and their LCU (Pauli) decomposition.

Conventions follow qcore: a length-2**n statevector is big-endian, qubit 0 is the most
significant bit, and a Pauli string ``s`` has ``s[q]`` acting on qubit q.  A 2-D field on an
N x N grid (N = 2**m) is flattened row-major, ``idx = i * N + j``, so qubits 0..m-1 carry the
row index i (x direction) and qubits m..2m-1 the column index j (y direction).

The Poisson matrix used by the flow solver is the *dimensionless* one, A, with the mesh
spacing folded into the right-hand side:  A p = h^2 * rhs.
"""
from __future__ import annotations

import numpy as np

_P = {"I": np.eye(2, dtype=complex),
      "X": np.array([[0, 1], [1, 0]], dtype=complex),
      "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
      "Z": np.array([[1, 0], [0, -1]], dtype=complex)}
_LBL = "IXYZ"


# --------------------------------------------------------------------------- Pauli / LCU
def pauli_decompose(M: np.ndarray, tol: float = 1e-10) -> list[tuple[float, str]]:
    """Exact Pauli (LCU) decomposition of a 2**n x 2**n matrix.

    Returns [(coefficient, pauli_string), ...] with ``pauli_string[q]`` on qubit q, dropping
    coefficients below ``tol``.  The transform is the tensor form of c_P = Tr(P M) / 2**n and
    costs O(4**n) rather than O(4**n * 8**n) from building every P explicitly.
    """
    M = np.asarray(M, dtype=complex)
    d = M.shape[0]
    n = int(round(np.log2(d)))
    assert M.shape == (d, d) and 2 ** n == d, "matrix must be 2**n square"
    T = np.stack([_P[c] for c in _LBL])           # T[p, i, j] = P_p[i, j]
    ten = M.reshape([2] * (2 * n))                # axes: rows j_0..j_{n-1}, cols i_0..i_{n-1}
    for k in range(n):
        nrem = n - k
        ten = np.tensordot(T, ten, axes=([1, 2], [nrem, 0]))   # contract i_k then j_k
        ten = np.moveaxis(ten, 0, -1)                          # park the new p_k label at the back
    coefs = ten / (2 ** n)                                     # axes p_0..p_{n-1}
    out: list[tuple[float, str]] = []
    for flat in np.argwhere(np.abs(coefs) > tol):
        c = coefs[tuple(flat)]
        assert abs(c.imag) < 1e-9, "non-Hermitian input: complex Pauli coefficient"
        out.append((float(c.real), "".join(_LBL[k] for k in flat)))
    out.sort(key=lambda t: -abs(t[0]))
    return out


def pauli_matrix(s: str) -> np.ndarray:
    M = np.array([[1.0]], dtype=complex)
    for c in s:
        M = np.kron(M, _P[c])
    return M


def lcu_to_matrix(terms) -> np.ndarray:
    n = len(terms[0][1])
    M = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for c, s in terms:
        M += c * pauli_matrix(s)
    return M


def tensor_pad(terms, n_left: int, n_right: int):
    """Embed Pauli strings into a larger register by padding with identities."""
    return [(c, "I" * n_left + s + "I" * n_right) for c, s in terms]


def merge_terms(terms, tol: float = 1e-12):
    acc: dict[str, float] = {}
    for c, s in terms:
        acc[s] = acc.get(s, 0.0) + c
    out = [(v, k) for k, v in acc.items() if abs(v) > tol]
    out.sort(key=lambda t: -abs(t[0]))
    return out


# --------------------------------------------------------------------------- 1-D operators
def shift_matrix(N: int) -> np.ndarray:
    """Cyclic shift S with S|k> = |k+1 mod N>."""
    S = np.zeros((N, N))
    for k in range(N):
        S[(k + 1) % N, k] = 1.0
    return S


def laplacian_1d_periodic(N: int) -> np.ndarray:
    """A = 2 I - S - S^dagger (the dimensionless periodic 3-point Laplacian, positive semi-definite)."""
    S = shift_matrix(N)
    return 2.0 * np.eye(N) - S - S.T


def laplacian_1d_neumann(N: int) -> np.ndarray:
    """Homogeneous-Neumann 3-point Laplacian (one-sided at both ends). Also singular on constants."""
    A = 2.0 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    return A


# --------------------------------------------------------------------------- the operator used by the solver
class PoissonOperator:
    """Dimensionless N x N discrete Laplacian, its LCU decomposition and its spectral data.

    ``bc`` is "periodic" (Taylor-Green case) or "neumann" (lid-driven cavity case).  Both are
    singular with the constant vector as the only null direction; the physical projection step
    is invariant under p -> p + c, so the null direction is projected out rather than pinned.
    """

    def __init__(self, N: int, bc: str = "periodic"):
        assert N & (N - 1) == 0 and N >= 2, "N must be a power of two"
        self.N, self.bc = N, bc
        self.m = int(round(np.log2(N)))
        self.n_qubits = 2 * self.m
        a1 = laplacian_1d_periodic(N) if bc == "periodic" else laplacian_1d_neumann(N)
        self.A1 = a1
        self.A = np.kron(a1, np.eye(N)) + np.kron(np.eye(N), a1)     # Kronecker sum
        self.dim = self.A.shape[0]
        # LCU: decompose the 1-D factor once and pad with identities (Kronecker sum -> sum of embeddings)
        t1 = pauli_decompose(a1)
        self.lcu_1d = t1
        self.lcu = merge_terms(tensor_pad(t1, 0, self.m) + tensor_pad(t1, self.m, 0))
        self.coefs = np.array([c for c, _ in self.lcu])
        self.strings = [s for _, s in self.lcu]
        self.n_terms = len(self.lcu)
        self.n_terms_1d = len(t1)
        # spectral data of the *dimensionless* operator
        ev = np.linalg.eigvalsh(self.A)
        nz = ev[ev > 1e-9]
        self.eig = ev
        self.kappa = float(nz.max() / nz.min())          # effective condition number on range(A)
        self.lmax, self.lmin = float(nz.max()), float(nz.min())
        # nullspace-fixed matrix: A + (1/dim) 1 1^T.  For b orthogonal to 1 its inverse gives A^+ b.
        self.A_reg = self.A + np.ones((self.dim, self.dim)) / self.dim
        self._lu = None

    # ---- linear algebra helpers
    def matvec(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x

    def mean_zero(self, x: np.ndarray) -> np.ndarray:
        return x - x.mean()

    def solve_direct(self, b: np.ndarray) -> np.ndarray:
        """Reference solve: LU on the rank-1-corrected matrix, returns the mean-zero solution."""
        if self._lu is None:
            from scipy.linalg import lu_factor
            self._lu = lu_factor(self.A_reg)
        from scipy.linalg import lu_solve
        return lu_solve(self._lu, self.mean_zero(b))

    def residual(self, x: np.ndarray, b: np.ndarray) -> float:
        b = self.mean_zero(b)
        nb = np.linalg.norm(b)
        return float(np.linalg.norm(self.A @ x - b) / nb) if nb > 0 else 0.0

    def __repr__(self):
        return (f"PoissonOperator(N={self.N}, bc={self.bc}, qubits={self.n_qubits}, "
                f"pauli_terms={self.n_terms}, kappa={self.kappa:.2f})")


# --------------------------------------------------------------------------- block-encoding accounting
def block_encoding_cost(op: PoissonOperator) -> dict:
    """Resource *count* for the two ways of feeding A to a quantum linear solver.

    We implement only the LCU / Hadamard-test route of Bravo-Prieto et al.  The exact
    block-encoding route (e.g. arXiv:2608.19655) is costed here, not built: a standard
    (alpha, a, 0)-block-encoding of an LCU needs a = ceil(log2 L) ancillas for the PREPARE
    register, a SELECT oracle over L controlled Paulis, and normalisation alpha = sum |c_l|.
    """
    L = op.n_terms
    alpha = float(np.abs(op.coefs).sum())
    return {
        "lcu_terms": L,
        "lcu_alpha_sum_abs_c": alpha,
        "hadamard_tests_global_cost": L * L,             # <0|V^dag A_l^dag A_l' V|0> pairs
        "hadamard_tests_local_cost": L * L * op.n_qubits,
        "block_encoding_prepare_ancillas": int(np.ceil(np.log2(L))),
        "block_encoding_select_controlled_paulis": L,
        "block_encoding_subnormalisation": alpha,
        "block_encoding_implemented": False,
    }
