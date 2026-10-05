"""QUBO formulation for flakiness-aware regression test selection.

    minimize   sum_i x_i (c_i + lam_f f_i)
             + lam_c * sum_r (1 - sum_{i covers r} x_i)^2
             + mu    * sum_{i<j} |S_i (intersect) S_j| x_i x_j

Encoding note (read before changing lam_c/mu)
----------------------------------------------
The squared coverage term is a "soft equals-one" penalty: expand it and every
requirement r contributes

    lam_c * (1 - 2 sum_i a_ir x_i + sum_i a_ir x_i + 2 sum_{i<j} a_ir a_jr x_i x_j)
  = lam_c - lam_c * sum_i a_ir x_i + 2 lam_c * sum_{i<j} a_ir a_jr x_i x_j     (a_ir in {0,1})

so it is *0 iff exactly one selected test covers r*, and grows quadratically both
when r is left uncovered (undercoverage) and when >= 2 selected tests cover it
(overcoverage / redundant double coverage). That means lam_c alone already
discourages redundant tests -- the coefficient on x_i x_j picks up a
`2 * lam_c * |S_i (intersect) S_j|` contribution from the coverage term for free.
The explicit `mu * sum_{i<j} |S_i (intersect) S_j| x_i x_j` term is a second,
independently tunable redundancy penalty on top of that (so mu can be turned up
to fight redundancy without touching the strength of the coverage constraint,
or set to 0 to isolate the coverage term's own anti-redundancy effect).

Alternative encoding (discussed, not implemented): "at-least-one with slack
bits" replaces (1 - sum_i a_ir x_i)^2 with a one-hot/binary-encoded slack
variable s_r representing the excess coverage, i.e. sum_i a_ir x_i - s_r = 1
with s_r in {0, ..., max_cov_r - 1} encoded in ceil(log2(max_cov_r)) extra
qubits, penalised as (sum_i a_ir x_i - 1 - s_r)^2. This decouples "must cover"
from "must not over-cover": with slack bits, exactly-one and at-least-one both
become zero-penalty, and only the mu term discourages redundancy. It is more
faithful to the actual constraint (test suites do not need *exactly* one test
per requirement) but costs O(sum_r log2(max_cov_r)) extra qubits -- a non-trivial
qubit budget for the QAOA arm at N=20 -- and was judged not worth it for a
first, publishable version of this experiment; see README S2 for the write-up.
"""
from __future__ import annotations

import numpy as np

from qcore.qubo import QUBO

from .data import Instance, coverage_matrix

DEFAULT_LAM_F = 2.0
DEFAULT_MU = 0.3
LAM_C_SAFETY = 3.0


def default_lam_c(instance: Instance, lam_f: float = DEFAULT_LAM_F, safety: float = LAM_C_SAFETY) -> float:
    """Smallest-effort choice that keeps full coverage optimal: `safety` times the most
    expensive single test's weight, so leaving even one requirement uncovered (penalty
    >= lam_c) is always costlier than any saving from skipping a test (<= max weight)."""
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    return float(safety * weights.max())


def build_qubo(instance: Instance, lam_c: float | None = None, lam_f: float = DEFAULT_LAM_F,
               mu: float = DEFAULT_MU) -> QUBO:
    """Build the QUBO for `instance`. lam_c=None auto-picks `default_lam_c(instance, lam_f)`."""
    n, r = instance.n_tests, instance.n_requirements
    if lam_c is None:
        lam_c = default_lam_c(instance, lam_f)
    weights = np.array([t.cost + lam_f * t.flakiness for t in instance.tests])
    A = coverage_matrix(instance)  # (R, N)

    base = QUBO(np.diag(weights), 0.0, labels=[t.name for t in instance.tests])
    covered = base.add_penalty(A, np.ones(r), lam_c)  # adds the (1 - sum a_ir x_i)^2 term exactly

    overlap = A.T @ A  # overlap[i, i] = |S_i|, overlap[i, j] = |S_i (intersect) S_j| for i != j
    Q = covered.Q.copy()
    iu, ju = np.triu_indices(n, k=1)
    Q[iu, ju] += mu * overlap[iu, ju]
    return QUBO(Q, covered.offset, covered.labels)
