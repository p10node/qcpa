"""Correctness of the encoding: pmf loading, comparator, circuit adjoint."""
from __future__ import annotations

import numpy as np
import pytest

from qcore import Circuit, get_backend

from qae_cvar.comparator import apply_comparator
from qae_cvar.data import LOSS_MODELS, make_loss_grid
from qae_cvar.ir_ops import inverse
from qae_cvar.oracle import make_layout
from qae_cvar.state_prep import load_distribution

BE = get_backend("numpy")


def marginal(be, circuit: Circuit, qubits: list[int]) -> np.ndarray:
    """Probability over `qubits` (big-endian within the given order), other qubits traced out."""
    p = be.probabilities(circuit)
    n = circuit.n_qubits
    t = p.reshape([2] * n)
    rest = [q for q in range(n) if q not in qubits]
    t = np.transpose(t, qubits + rest)
    return t.reshape(2 ** len(qubits), -1).sum(axis=1)


@pytest.mark.parametrize("m", [3, 4, 5])
@pytest.mark.parametrize("model", sorted(LOSS_MODELS))
def test_load_distribution_reproduces_pmf(m, model):
    grid = make_loss_grid(model, m)
    lay = make_layout(m)
    c = Circuit(lay.n_qubits, name="A")
    load_distribution(c, grid.pmf, lay.index, lay.work)
    got = marginal(BE, c, lay.index)
    np.testing.assert_allclose(got, grid.pmf, atol=1e-10)


@pytest.mark.parametrize("m", [3, 4])
def test_comparator_marks_exactly_indices_above_threshold(m):
    lay = make_layout(m)
    n_bins = 2 ** m
    for threshold in range(0, n_bins + 1):
        c = Circuit(lay.n_qubits, name="cmp")
        for q in lay.index:
            c.h(q)
        apply_comparator(c, lay.index, lay.tail, threshold, lay.work)
        joint = marginal(BE, c, lay.index + [lay.tail]).reshape(n_bins, 2)
        for i in range(n_bins):
            want = 1 if i >= threshold else 0
            assert joint[i, want] == pytest.approx(1.0 / n_bins, abs=1e-12), (threshold, i)
            assert joint[i, 1 - want] == pytest.approx(0.0, abs=1e-12), (threshold, i)


@pytest.mark.parametrize("m", [3, 4, 5])
def test_ancillas_return_to_zero(m):
    """Work ancillas must be exactly |0> after A (otherwise S_0 on {index, tail} is wrong)."""
    grid = make_loss_grid("lognormal", m)
    lay = make_layout(m)
    c = Circuit(lay.n_qubits, name="A")
    load_distribution(c, grid.pmf, lay.index, lay.work)
    apply_comparator(c, lay.index, lay.tail, 2 ** m - 3, lay.work)
    for q in lay.work:
        p1 = marginal(BE, c, [q])[1]
        assert p1 == pytest.approx(0.0, abs=1e-12), q


def _random_circuit(n: int, n_gates: int, rng: np.random.Generator) -> Circuit:
    one = ["h", "x", "y", "z", "s", "sdg", "t", "tdg"]
    one_p = ["rx", "ry", "rz", "p"]
    two = ["cx", "cz", "cy", "swap"]
    two_p = ["crx", "cry", "crz", "cp", "rxx", "ryy", "rzz"]
    c = Circuit(n, name="rand")
    for _ in range(n_gates):
        kind = rng.integers(0, 5)
        if kind == 0:
            c.add(one[rng.integers(len(one))], int(rng.integers(n)))
        elif kind == 1:
            c.add(one_p[rng.integers(len(one_p))], int(rng.integers(n)), params=(float(rng.uniform(-np.pi, np.pi)),))
        elif kind == 2:
            q = rng.permutation(n)[:2]
            c.add(two[rng.integers(len(two))], int(q[0]), int(q[1]))
        elif kind == 3:
            q = rng.permutation(n)[:2]
            c.add(two_p[rng.integers(len(two_p))], int(q[0]), int(q[1]), params=(float(rng.uniform(-np.pi, np.pi)),))
        else:
            q = rng.permutation(n)[:3]
            c.add("ccx" if rng.integers(2) else "cswap", int(q[0]), int(q[1]), int(q[2]))
    c.add("u3", int(rng.integers(n)), params=tuple(rng.uniform(-np.pi, np.pi, 3)))
    return c


def test_inverse_composed_with_circuit_is_identity():
    rng = np.random.default_rng(7)
    n = 4
    for _ in range(5):
        prep = _random_circuit(n, 12, rng)     # a non-trivial input state
        body = _random_circuit(n, 25, rng)
        ref = BE.statevector(prep)
        c = prep.copy()
        c.compose(body)
        c.compose(inverse(body))
        got = BE.statevector(c)
        # global phase is fixed too (inverse is the exact adjoint, not adjoint-up-to-phase)
        np.testing.assert_allclose(got, ref, atol=1e-10)
