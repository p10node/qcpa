"""Data generator invariants and metric definitions."""
import numpy as np
import pytest

from qrc_ops.data import (INCIDENT_FRACTIONS, devops_telemetry, mackey_glass, narma10,
                          narma10_is_stable)
from qrc_ops.metrics import (contiguous_runs, effective_rank, event_scores, nrmse,
                             point_adjusted_scores, r2_corr, residual_zscores)


def test_telemetry_shapes_incidents_and_effects():
    tel = devops_telemetry(n=1200, seed=0)
    assert len(tel.cpu) == len(tel.latency) == len(tel.errors) == 1200
    assert len(tel.incidents) == len(INCIDENT_FRACTIONS)
    for a, b in tel.incidents:
        assert 20 <= b - a <= 60 and 0 <= a < b <= 1200
    m = tel.label_mask()
    assert m.sum() == sum(b - a for a, b in tel.incidents)
    assert 1.0 <= tel.cpu.min() and tel.cpu.max() <= 99.0
    assert tel.latency.min() > 0 and (tel.errors >= 0).all()
    # incidents really do raise latency, CPU and errors
    assert tel.latency[m].mean() > 2.0 * tel.latency[~m].mean()
    assert tel.cpu[m].mean() > tel.cpu[~m].mean() + 15
    assert tel.errors[m].mean() > tel.errors[~m].mean() + 0.005


def test_telemetry_is_seeded():
    a = devops_telemetry(n=400, seed=5).latency
    b = devops_telemetry(n=400, seed=5).latency
    c = devops_telemetry(n=400, seed=6).latency
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_mackey_glass_is_bounded_and_seeded():
    x = mackey_glass(n=500, tau=17, seed=0)
    assert x.shape == (500,) and np.all(np.isfinite(x))
    assert 0.2 < x.min() and x.max() < 2.0
    assert np.std(x) > 0.05                                  # not a fixed point
    assert np.array_equal(x, mackey_glass(n=500, tau=17, seed=0))


def test_narma10_definition_and_stability():
    u, y = narma10(n=400, seed=0)
    assert u.shape == y.shape == (400,)
    assert narma10_is_stable(y)
    assert 0.0 <= u.min() and u.max() <= 0.5
    # recurrence holds on the returned window
    for t in range(20, 60):
        want = (0.3 * y[t] + 0.05 * y[t] * np.sum(y[t - 9:t + 1])
                + 1.5 * u[t - 9] * u[t] + 0.1)
        assert abs(y[t + 1] - want) < 1e-9


def test_nrmse_and_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert nrmse(y, y) == pytest.approx(0.0)
    assert nrmse(y, np.full_like(y, y.mean())) == pytest.approx(1.0)
    assert r2_corr(y, 2 * y + 1) == pytest.approx(1.0)


def test_effective_rank():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    assert 4.0 < effective_rank(X) <= 5.0
    assert effective_rank(np.repeat(X[:, :1], 5, axis=1)) == pytest.approx(1.0, abs=1e-6)


def test_contiguous_runs_and_event_scores():
    mask = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    assert contiguous_runs(mask) == [(1, 3), (5, 6)]
    flags = np.zeros(20, bool); flags[[5, 12]] = True
    wins = [(4, 8), (15, 18)]
    ev = event_scores(flags, wins)
    assert ev["n_predicted_runs"] == 2 and ev["n_detected_events"] == 1
    assert ev["precision"] == pytest.approx(0.5) and ev["recall"] == pytest.approx(0.5)
    assert ev["f1"] == pytest.approx(0.5)


def test_point_adjusted_is_at_least_as_optimistic():
    labels = np.zeros(20, bool); labels[4:8] = True
    flags = np.zeros(20, bool); flags[5] = True
    pa = point_adjusted_scores(flags, labels)
    assert pa["pa_recall"] == pytest.approx(1.0) and pa["pa_precision"] == pytest.approx(1.0)
    raw_recall = (flags & labels).sum() / labels.sum()
    assert pa["pa_recall"] >= raw_recall


def test_residual_zscores_use_train_scale():
    rng = np.random.default_rng(0)
    tr = rng.normal(0, 2.0, 5000)
    te = np.array([0.0, 6.0, -6.0])
    z = residual_zscores(tr, te)
    assert abs(z[0]) < 0.2 and z[1] > 2.5 and z[2] < -2.5
