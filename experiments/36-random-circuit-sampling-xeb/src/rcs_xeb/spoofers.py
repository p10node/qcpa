"""Classical spoofers of linear XEB at zero quantum cost.

(i)   product of single-qubit marginals — from the exact state (an upper bound for any mean-field spoofer; the
      marginals are also computable exactly from each qubit's backward light cone) and from the depth-truncated
      (k = 1) state;
(ii)  depth truncation T_k — the same circuit with its last k CZ layers deleted (single-qubit gates kept);
(iii) patch — the qubit register split into two halves (1-D: left/right half of the chain; 2-D: left/right
      column blocks), every CZ crossing the cut deleted, each half simulated exactly, samples from the product
      (Barak, Chou, Gao 2020; Gao et al. 2021); plus a top-1-of-K post-selected variant (keep the candidate with the
      largest patch probability, K candidates per output sample);
(iv)  MPS with bond dimension chi (Zhou, Stoudenmire, Waintal 2020) — in `mps.py`.
Each returns its full output distribution q so that the expected XEB 2^n <p, q> - 1 is exact, and samples.
"""
from __future__ import annotations

import numpy as np

from .circuits import RCSpec
from .xeb import marginals, product_distribution


def probs_of(be, circuit) -> np.ndarray:
    psi = be.statevector(circuit)
    p = np.abs(psi) ** 2
    return p / p.sum()


def truncated_probs(be, spec: RCSpec, k: int) -> np.ndarray:
    return probs_of(be, spec.circuit(drop_last_cz=k))


def patch_probs(be, spec: RCSpec) -> tuple[np.ndarray, np.ndarray]:
    A, B = spec.halves
    return probs_of(be, spec.circuit(qubits=A)), probs_of(be, spec.circuit(qubits=B))


def product_of_marginals(p: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    m = marginals(p, n)
    return m, product_distribution(m)
