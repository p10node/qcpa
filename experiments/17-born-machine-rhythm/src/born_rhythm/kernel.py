"""Exact MMD^2 between a full 2^n-outcome probability vector and a (dense)
empirical distribution, using a Hamming-distance Gaussian-mixture kernel.

Liu & Wang (arXiv:1804.04168) train a QCBM with

    kappa(x, y) = (1/|S|) * sum_{sigma in S} exp( -d_H(x, y) / (2 sigma^2) )

where d_H is Hamming distance (since x, y in {0,1}^n, the squared Euclidean
distance ||x-y||^2 used in their Gaussian kernel equals the Hamming distance
exactly). MMD^2(p, q) = E_pp[k] - 2 E_pq[k] + E_qq[k] needs the *full*
p(x)-p(x') quadratic form, which is O(4^n) if done naively -- intractable
at n=16 (65536^2 ~ 4.3e9 terms) for every training step.

Key trick: because d_H(x, y) = sum_i (x_i XOR y_i) is a sum of independent
per-qubit terms, exp(-d_H/(2 sigma^2)) = prod_i exp(-(x_i XOR y_i)/(2 sigma^2))
**factorises over qubits**. So the quadratic form p^T K p, with K built from
this kernel, equals p^T (X) M p where (X) M is a Kronecker product of one
real 2x2 matrix M per qubit. Applying a Kronecker-product operator to a
vector costs O(n * 2^n) if you contract one factor (one qubit axis) at a
time -- exactly the same "apply a local gate to every axis of a rank-n
tensor" trick a statevector simulator uses (c.f. qcore.backend.apply_pauli_string),
just applied to a *probability* tensor with a real matrix instead of a
complex unitary applied to an amplitude tensor. This keeps MMD^2 exact and
differentiable at n=16 (65536 outcomes) at every Adam step.
"""
from __future__ import annotations

import numpy as np

DEFAULT_SIGMAS = (0.25, 0.5, 1.0)


def kernel_matrix(sigma: float) -> np.ndarray:
    c = float(np.exp(-1.0 / (2.0 * sigma ** 2)))
    return np.array([[1.0, c], [c, 1.0]])


def _apply_axiswise(vec, M, n_qubits: int, np_module=np):
    """(X)_i M applied to `vec` (length 2**n_qubits), O(n_qubits * 2**n_qubits).

    Contract axis 0 against M and append the result at the end; after
    n_qubits such rotations every axis has been contracted exactly once and
    the tensor is back in its original axis order (rotating the front axis
    to the back n_qubits times is the identity permutation).
    """
    t = np_module.reshape(vec, [2] * n_qubits)
    for _ in range(n_qubits):
        t = np_module.tensordot(t, M, axes=([0], [0]))
    return np_module.reshape(t, -1)


def brute_force_mmd2(p: np.ndarray, q: np.ndarray, n_qubits: int, sigmas=DEFAULT_SIGMAS) -> float:
    """O(4^n) reference implementation used only in tests, for small n."""
    idx = np.arange(2 ** n_qubits)
    xor = idx[:, None] ^ idx[None, :]
    d = np.array([bin(z).count("1") for z in xor.ravel()], dtype=float).reshape(xor.shape)
    total = 0.0
    for s in sigmas:
        K = np.exp(-d / (2 * s ** 2))
        total += p @ K @ p - 2 * p @ K @ q + q @ K @ q
    return float(total / len(sigmas))


def precompute_data_terms(q: np.ndarray, n_qubits: int, sigmas=DEFAULT_SIGMAS):
    """g_sigma = K_sigma @ q and term3_sigma = q @ g_sigma, for each sigma. q fixed -> compute once."""
    out = []
    for s in sigmas:
        M = kernel_matrix(s)
        g = _apply_axiswise(q, M, n_qubits, np)
        out.append((M, g, float(np.dot(q, g))))
    return out


def mmd2_from_data_terms(p, data_terms, n_qubits: int, np_module=np):
    """MMD^2(p, q) reusing `data_terms` from precompute_data_terms(q, ...). p may be
    an autograd-/PennyLane-tracked array; only the p-dependent term1 is recomputed."""
    total = 0.0
    for M, g, term3 in data_terms:
        Mm = np_module.array(M) if np_module is not np else M
        gm = np_module.array(g) if np_module is not np else g
        term1 = np_module.dot(p, _apply_axiswise(p, Mm, n_qubits, np_module))
        term2 = np_module.dot(p, gm)
        total = total + (term1 - 2 * term2 + term3)
    return total / len(data_terms)


def mmd2(p: np.ndarray, q: np.ndarray, n_qubits: int, sigmas=DEFAULT_SIGMAS) -> float:
    """Convenience wrapper: exact MMD^2 between two plain-numpy dense distributions."""
    return float(mmd2_from_data_terms(p, precompute_data_terms(q, n_qubits, sigmas), n_qubits, np))


def empirical_vector(indices, n_qubits: int) -> np.ndarray:
    """Dense empirical distribution (histogram / count) over 2**n_qubits outcomes."""
    v = np.zeros(2 ** n_qubits)
    for i in indices:
        v[i] += 1.0
    s = v.sum()
    return v / s if s > 0 else v
