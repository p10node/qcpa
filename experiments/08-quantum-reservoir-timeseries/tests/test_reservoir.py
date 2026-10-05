"""Reservoir encoding: determinism, feature dimension, reset vs no-reset."""
import numpy as np
import pytest

from qrc_ops.baselines import delay_embedding_features, random_feature_features
from qrc_ops.dm import MAX_QUBITS
from qrc_ops.reservoir import (QRCConfig, QuantumReservoir, reservoir_circuit,
                               scale_to_unit, time_multiplex)

U = np.random.default_rng(7).uniform(0.0, 1.0, 60)


@pytest.mark.parametrize("n", [4, 6])
@pytest.mark.parametrize("taps", [1, 3, 4])
def test_feature_dimension_is_3n_times_taps(n, taps):
    tr = QuantumReservoir(QRCConfig(n_qubits=n, taps=taps, seed=1)).run(U)
    assert tr.features.shape == (len(U), 3 * n * taps)
    assert tr.raw.shape == (len(U), 3 * n)
    assert QRCConfig(n_qubits=n, taps=taps).n_features == 3 * n * taps


def test_deterministic_given_seed():
    cfg = QRCConfig(n_qubits=4, taps=3, seed=3)
    a = QuantumReservoir(cfg).run(U).features
    b = QuantumReservoir(cfg).run(U).features
    assert np.array_equal(a, b)
    c = QuantumReservoir(QRCConfig(n_qubits=4, taps=3, seed=4)).run(U).features
    assert not np.allclose(a, c)                      # a different seed is a different reservoir
    assert np.array_equal(reservoir_circuit(4, 2, 3).to_dict(), reservoir_circuit(4, 2, 3).to_dict())


def test_observables_are_valid_expectations():
    tr = QuantumReservoir(QRCConfig(n_qubits=4, taps=1, seed=0)).run(U)
    assert np.all(np.abs(tr.raw) <= 1.0 + 1e-9)
    assert np.all(np.isfinite(tr.features))


def test_reset_changes_dynamics_and_purity():
    b = QuantumReservoir(QRCConfig(n_qubits=4, taps=1, reset=True, seed=0)).run(U)
    a = QuantumReservoir(QRCConfig(n_qubits=4, taps=1, reset=False, seed=0)).run(U)
    assert not np.allclose(a.raw, b.raw)
    assert np.nanmean(a.purity) > 0.99                # no reset => state stays pure
    assert np.nanmean(b.purity) < 0.99                # reset => mixed


def test_input_range_is_enforced():
    with pytest.raises(ValueError):
        QuantumReservoir(QRCConfig(n_qubits=4)).run(np.array([0.0, 1.5]))
    with pytest.raises(ValueError):
        QuantumReservoir(QRCConfig(n_qubits=4, encode="bogus"))


def test_encode_all_uses_every_qubit():
    tr = QuantumReservoir(QRCConfig(n_qubits=4, taps=2, encode="all", seed=0)).run(U)
    assert tr.features.shape == (len(U), 3 * 4 * 2)


def test_time_multiplex_shifts_history():
    raw = np.arange(12, dtype=float).reshape(6, 2)
    m = time_multiplex(raw, 3)
    assert m.shape == (6, 6)
    assert np.array_equal(m[:, :2], raw)
    assert np.array_equal(m[3, 2:4], raw[2])
    assert np.array_equal(m[3, 4:6], raw[1])
    assert np.array_equal(m[0, 2:4], raw[0])          # edge padding


def test_scale_to_unit_and_equal_feature_baselines():
    x = np.array([1.0, 5.0, 9.0, 100.0])
    s, lo, hi = scale_to_unit(x, 1.0, 9.0)
    assert s.min() >= 0 and s.max() <= 1
    F = 3 * 6 * 3
    assert delay_embedding_features(U, F).shape == (len(U), F)
    assert random_feature_features(U, F, seed=0).shape == (len(U), F)


def test_max_qubits_guard():
    assert MAX_QUBITS == 8
    with pytest.raises(ValueError):
        QuantumReservoir(QRCConfig(n_qubits=9)).run(U[:2])
