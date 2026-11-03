"""Oracle encodings: each phase oracle flips exactly the planted rows (statevector check)."""
import numpy as np
import pytest

from qcore import Circuit, get_backend
from quantum_counting.data import make_table
from quantum_counting.grover import grover_layout
from quantum_counting.ir_ops import mcz_toffolis
from quantum_counting.oracles import feistel_eval

BE = get_backend("aer", seed=0)


def _flipped_rows(pred, control_state=None):
    n = pred.n
    lay = grover_layout(n)
    extra = 0 if control_state is None else 1
    s = max(n - 2, 0) if extra else max(n - 3, 0)
    nq = n + s + extra
    c = Circuit(nq)
    for q in range(n):
        c.h(q)
    ctrl = None
    if extra:
        ctrl = nq - 1
        if control_state:
            c.x(ctrl)
    pred.apply_oracle(c, list(range(n)), list(range(n, n + s)), control=ctrl)
    psi = BE.statevector(c).reshape(2 ** n, -1)
    col = 0 if not extra else (1 if control_state else 0)
    if extra:
        psi = psi.reshape(2 ** n, 2 ** s, 2)[:, 0, :]
    assert np.allclose(np.delete(psi, col, axis=1), 0, atol=1e-9)      # ancillas / control untouched
    return set(np.nonzero(psi[:, col].real < 0)[0].tolist())


@pytest.mark.parametrize("kind", ["range", "hash", "lookup"])
@pytest.mark.parametrize("M", [0, 1, 7, 16, 31])
def test_oracle_marks_exactly_the_planted_rows(kind, M):
    pred = make_table(kind, 5, M, seed=3)
    rows = set(pred.marked_rows().tolist())
    assert len(rows) == M
    assert _flipped_rows(pred) == rows


def test_hash_predicate_is_a_scattered_bijection():
    pred = make_table("hash", 8, 37, seed=1)
    perm = feistel_eval(np.arange(256), 8, pred.net)
    assert sorted(perm.tolist()) == list(range(256))          # Feistel network is a permutation -> M = c
    rows = pred.marked_rows()
    assert len(rows) == 37 and rows.max() > 37                 # not the range {0..36}


@pytest.mark.parametrize("kind", ["range", "hash", "lookup"])
def test_controlled_oracle_acts_only_when_control_is_one(kind):
    pred = make_table(kind, 5, 11, seed=2)
    assert _flipped_rows(pred, control_state=0) == set()
    assert _flipped_rows(pred, control_state=1) == set(pred.marked_rows().tolist())


def test_lookup_oracle_toffoli_count_is_M_times_n_scale():
    from quantum_counting.resources import oracle_report
    n = 8
    for M in (1, 5, 40, 128):
        pred = make_table("lookup", n, M, seed=0)
        for ctrl in (False, True):
            rep = oracle_report(pred, controlled=ctrl)
            assert rep["n_ccx"] == M * mcz_toffolis(n + int(ctrl)) == pred.oracle_toffolis_closed_form(ctrl)
    for kind in ("range", "hash"):
        for M in (1, 77, 200):
            pred = make_table(kind, n, M, seed=0)
            assert oracle_report(pred, True)["n_ccx"] == pred.oracle_toffolis_closed_form(True)
