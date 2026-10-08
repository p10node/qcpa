"""Active correction: the lookup table is MWPM's single-round answer, the if_test circuits implement it, and the
software twin (emulate_active / undo_active) reproduces the active circuit shot by shot."""
import itertools

import numpy as np
import pymatching
import pytest
import stim

from conftest import aer_records, inject
from multiround_qec.convert import stim_to_qiskit
from multiround_qec.decode import MemoryModel
from multiround_qec.feedforward import (emulate_active, lut, make_feedforward, min_weight_correction, parity_check,
                                        undo_active)
from multiround_qec.stimgen import UniformNoise, data_qubits, moments


@pytest.mark.parametrize("d", [3, 5, 7])
def test_lut_is_min_weight_and_matches_pymatching(d):
    H = parity_check(d)
    T = lut(d)
    mt = pymatching.Matching(H)
    for v in range(2 ** (d - 1)):
        s = np.array([(v >> i) & 1 for i in range(d - 1)], dtype=np.uint8)
        c = T[v]
        assert ((H @ c) % 2 == s).all()
        best = min((np.array(e) for e in itertools.product([0, 1], repeat=d) if ((H @ np.array(e)) % 2 == s).all()),
                   key=lambda e: e.sum())
        assert c.sum() == best.sum() and (c == best).all()
        assert (mt.decode(s) == c).all()
        assert c.sum() <= (d - 1) // 2


def test_lut_on_stim_sampled_syndromes():
    """Code-capacity syndromes sampled by Stim (random X on the data, perfect parity checks): the LUT correction
    always clears the syndrome and fails exactly when more than (d−1)/2 data qubits flipped."""
    d, p = 5, 0.2
    c = stim.Circuit()
    c.append("X_ERROR", range(d), p)
    for i in range(d - 1):
        c.append("CX", [i, d + i, i + 1, d + i])
    c.append("M", list(range(d, 2 * d - 1)) + list(range(d)))
    rec = c.compile_sampler(seed=3).sample(5000).astype(np.uint8)
    S, E = rec[:, :d - 1], rec[:, d - 1:]
    C = min_weight_correction(S, d)
    assert not ((C @ parity_check(d).T % 2) ^ S).any()
    fail = ((E ^ C).sum(1) == d)                       # residual = logical X̄
    assert np.array_equal(fail, E.sum(1) > (d - 1) // 2)


def test_emulate_and_undo_are_inverse():
    m = MemoryModel(5, 4, 1)
    rec = m.sample(UniformNoise(0.05), 2000, 7)
    act, C = emulate_active(rec, 5, 4)
    assert np.array_equal(undo_active(act, 5, 4), rec)
    assert C.shape == (2000, 4, 5) and C.sum(-1).max() <= 2


@pytest.mark.parametrize("d,style", [(3, "tree"), (3, "flat"), (5, "tree"), (5, "flat")])
def test_active_circuit_equals_software_twin(d, style):
    """Inject random X errors (data and ancilla, any moment) into the noiseless circuit; run the ACTIVE qiskit circuit
    on Aer and compare its record with emulate_active applied to Stim's PASSIVE record of the same errors."""
    R, state = 3, 1
    m = MemoryModel(d, R, state)
    nmom = len(moments(m.circuit))
    rng = np.random.default_rng(d)
    ff = make_feedforward(d, data_qubits(d), style)
    for trial in range(6 if d == 3 else 4):
        errs = [(int(rng.integers(0, nmom - 1)), int(rng.integers(0, 2 * d - 1))) for _ in range(1 + trial % 3)]
        c = inject(m.circuit, errs)
        passive = c.compile_sampler(seed=1).sample(1).astype(np.uint8)
        want, _ = emulate_active(passive, d, R)
        got = aer_records(stim_to_qiskit(c, feedforward=ff), shots=4)
        assert (got == want[0]).all(), (errs, got[0], want[0])
        assert (undo_active(got[:1], d, R) == passive).all()


def test_single_data_error_is_corrected_in_real_time():
    d, R = 3, 3
    m = MemoryModel(d, R, 0)
    ff = make_feedforward(d, data_qubits(d), "tree")
    for q in data_qubits(d):
        c = inject(m.circuit, [(0, q)])                   # X on data q before the first CX layer
        got = aer_records(stim_to_qiskit(c, feedforward=ff), shots=4)[0]
        assert got[-d:].sum() == 0                        # corrected after round 1, final data clean
        assert got[d - 1:2 * (d - 1)].sum() == 0          # round 2 sees nothing
