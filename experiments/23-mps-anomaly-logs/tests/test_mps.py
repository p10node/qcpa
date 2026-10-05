"""Unit tests for the MPS density model.  Whole file runs in a few seconds."""
import numpy as np
import pytest

from mps_logs.data import (ANOMALY_TYPES, FEATURE_NAMES, generate_dataset, minmax_apply,
                           minmax_fit, load_loghub_hdfs)
from mps_logs.mps import (LEBESGUE_M, MPS, ProductState, effective_rank, feature_map, fit_mps,
                          kde_cosine_score, mps_from_data, random_mps)
from mps_logs.mps import env_log_abs_overlap


def dense_feature(Phi_row):
    """Explicit 2^N product state of one sample (test-only, N small)."""
    v = Phi_row[0]
    for p in Phi_row[1:]:
        v = np.einsum("a,b->ab", v, p).reshape(-1)
    return v


# ------------------------------------------------------------------ feature map
def test_feature_map_is_unit_norm():
    X = np.random.default_rng(0).random((64, 11))
    P = feature_map(X)
    assert P.shape == (64, 11, 2)
    np.testing.assert_allclose(np.linalg.norm(P, axis=2), 1.0, atol=1e-12)
    assert (P >= 0).all()                                  # positivity on [0, 1]
    np.testing.assert_allclose(feature_map(np.zeros((1, 3)))[0, 0], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(feature_map(np.ones((1, 3)))[0, 0], [0.0, 1.0], atol=1e-12)


def test_local_overlap_is_a_cosine_kernel():
    rng = np.random.default_rng(1)
    x, y = rng.random(9), rng.random(9)
    a, b = feature_map(x[None])[0], feature_map(y[None])[0]
    np.testing.assert_allclose(np.einsum("js,js->j", a, b), np.cos(0.5 * np.pi * (x - y)), atol=1e-12)


# ------------------------------------------------------------------ contractions
@pytest.mark.parametrize("n,chi", [(4, 2), (6, 4), (8, 3), (8, 8)])
def test_norm_and_overlap_match_dense_contraction(n, chi):
    m = random_mps(n, chi, seed=n)
    d = m.to_dense()
    assert np.exp(m.log_norm2()) == pytest.approx(float(d @ d), rel=1e-10)
    Phi = feature_map(np.random.default_rng(3).random((5, n)))
    direct = np.array([abs(dense_feature(Phi[i]) @ d) for i in range(5)])
    np.testing.assert_allclose(np.exp(m.log_abs_overlap(Phi)), direct, rtol=1e-10)


@pytest.mark.parametrize("n,chi", [(5, 3), (9, 4)])
def test_environments_reproduce_the_direct_contraction(n, chi):
    m = random_mps(n, chi, seed=7)
    Phi = feature_map(np.random.default_rng(4).random((6, n)))
    ref = m.log_abs_overlap(Phi)
    for k in range(n + 1):
        np.testing.assert_allclose(env_log_abs_overlap(m.cores, Phi, k), ref, atol=1e-10)


def test_lebesgue_normaliser_matches_closed_form():
    """For a product state the density normaliser is a product of <v|M|v>."""
    th = np.array([0.3, 1.1, 2.0, 0.7])
    m = ProductState(th).to_mps()
    v = np.stack([np.cos(th), np.sin(th)], axis=1)
    expect = float(np.prod([vi @ LEBESGUE_M @ vi for vi in v]))
    assert np.exp(m.log_lebesgue_norm2()) == pytest.approx(expect, rel=1e-10)


def test_score_is_shift_invariant_under_normalisation():
    m = random_mps(7, 4, seed=2)
    Phi = feature_map(np.random.default_rng(5).random((8, 7)))
    s1 = m.score(Phi)
    m2 = MPS([m.cores[0] * 3.7] + [c.copy() for c in m.cores[1:]])
    np.testing.assert_allclose(s1, m2.score(Phi), atol=1e-9)


def test_bond_entropy_of_a_product_state_is_zero_and_of_a_bell_pair_is_log2():
    ps = ProductState(np.array([0.3, 1.0, 2.2, 0.1])).to_mps()
    np.testing.assert_allclose(ps.bond_entropies(), 0.0, atol=1e-10)
    bell = MPS([np.array([[[1.0, 0.0], [0.0, 1.0]]]) / np.sqrt(2),
                np.array([[[1.0], [0.0]], [[0.0], [1.0]]])])
    assert bell.bond_entropies()[0] == pytest.approx(np.log(2), abs=1e-10)


# ------------------------------------------------------------------ training
def test_training_lowers_the_score_of_training_points():
    rng = np.random.default_rng(0)
    X = np.clip(0.5 + 0.08 * rng.standard_normal((300, 8)), 0, 1)
    Phi = feature_map(X)
    before = random_mps(8, 4, seed=0).score(Phi).mean()
    m = fit_mps(X, 4, n_sweeps=3, seed=0)
    after = m.score(Phi).mean()
    assert after < before
    lls = [h["train_loglik"] for h in m.history]
    assert lls[-1] > lls[0]
    assert lls[-1] >= max(lls) - 1e-6                       # monotone up to the final sweep


def test_chi1_mps_equals_the_product_state_model():
    """(a) an exactly constructed chi = 1 MPS reproduces the product-state score, and
       (b) training at chi = 1 recovers the separable optimum."""
    rng = np.random.default_rng(2)
    X = np.clip(0.45 + 0.12 * rng.standard_normal((400, 6)), 0, 1)
    Phi = feature_map(X)
    ps = ProductState.fit(X)
    np.testing.assert_allclose(ps.to_mps().score(Phi), ps.score(Phi), atol=1e-9)
    assert ps.to_mps().bond_dims() == [1] * 5
    m1 = fit_mps(X, 1, n_sweeps=4, seed=0)
    assert m1.bond_dims() == [1] * 5
    assert m1.loglik(Phi).mean() == pytest.approx(-ps.score(Phi).mean(), abs=2e-3)
    np.testing.assert_allclose(m1.score(Phi), ps.score(Phi), atol=0.05)


def test_higher_chi_never_fits_worse_than_chi1():
    rng = np.random.default_rng(4)
    A = rng.random((250, 1))
    X = np.clip(np.hstack([A, A, 1 - A, A, 1 - A, A]) * 0.8 + 0.1, 0, 1)   # correlated features
    ll1 = fit_mps(X, 1, n_sweeps=4, seed=0).loglik(feature_map(X)).mean()
    ll4 = fit_mps(X, 4, n_sweeps=4, seed=0).loglik(feature_map(X)).mean()
    assert ll4 > ll1 + 1e-3


# ------------------------------------------------------------------ mps_from_data
def test_mps_from_data_untruncated_equals_the_cosine_kde():
    rng = np.random.default_rng(6)
    Xtr, Xte = rng.random((40, 7)), rng.random((12, 7))
    m = mps_from_data(Xtr, chi=10 ** 6)
    s = m.score(feature_map(Xte))
    k = kde_cosine_score(Xtr, Xte)
    np.testing.assert_allclose(s - s.mean(), k - k.mean(), atol=1e-8)


def test_mps_from_data_respects_the_bond_cap():
    X = np.random.default_rng(8).random((60, 9))
    assert max(mps_from_data(X, 3).bond_dims()) <= 3


# ------------------------------------------------------------------ data
def test_dataset_shapes_and_labels():
    ds = generate_dataset(seed=0, n_train=120, n_test_benign=60, n_anom_per_type=4)
    assert ds.X_train.shape == (120, len(FEATURE_NAMES))
    assert ds.X_test.shape[0] == 60 + 4 * len(ANOMALY_TYPES)
    assert set(ds.type_test) == {"benign", *ANOMALY_TYPES}
    assert ds.y_test.sum() == 4 * len(ANOMALY_TYPES)
    assert (ds.y_test == (ds.type_test != "benign")).all()
    # benign sessions never emit a failure template (E25..E30)
    assert ds.X_train[:, 24:30].sum() == 0
    # profile_drift and truncated carry no failure template either
    for t in ("profile_drift", "truncated"):
        assert ds.X_test[ds.type_test == t][:, 24:30].sum() == 0


def test_dataset_is_seeded():
    a = generate_dataset(seed=3, n_train=50, n_test_benign=20, n_anom_per_type=2)
    b = generate_dataset(seed=3, n_train=50, n_test_benign=20, n_anom_per_type=2)
    np.testing.assert_array_equal(a.X_train, b.X_train)
    c = generate_dataset(seed=4, n_train=50, n_test_benign=20, n_anom_per_type=2)
    assert not np.allclose(a.X_train, c.X_train)


def test_scaling_is_fitted_on_train_and_clipped():
    ds = generate_dataset(seed=1, n_train=200, n_test_benign=80, n_anom_per_type=4)
    sc = minmax_fit(ds.X_train)
    Z = minmax_apply(ds.X_train, sc)
    assert Z.min() >= 0.0 and Z.max() <= 1.0
    assert minmax_apply(ds.X_test, sc).max() <= 1.0


def test_loghub_stub_is_not_executable():
    with pytest.raises(RuntimeError, match="documented stub"):
        load_loghub_hdfs()


def test_effective_rank_bounds():
    rng = np.random.default_rng(0)
    assert effective_rank(rng.standard_normal((200, 1)) @ np.ones((1, 6))) == pytest.approx(1.0, abs=1e-6)
    assert effective_rank(rng.standard_normal((200, 6))) > 4.0


# ------------------------------------------------------------------ optional cross-check
def test_overlap_matches_quimb():
    qtn = pytest.importorskip("quimb.tensor")
    m = random_mps(6, 4, seed=11)
    arrays = [c[0] if i == 0 else (c[:, :, 0] if i == m.n_sites - 1 else c)
              for i, c in enumerate(m.cores)]
    psi = qtn.MatrixProductState(arrays, shape="lpr")
    assert float((psi.H @ psi).real) == pytest.approx(np.exp(m.log_norm2()), rel=1e-9)
    x = np.random.default_rng(12).random(6)
    phi_arr = feature_map(x[None])[0]
    phi = qtn.MatrixProductState([p.reshape(1, 2, 1)[0] if i == 0 else
                                  (p.reshape(1, 2, 1)[:, :, 0] if i == 5 else p.reshape(1, 2, 1))
                                  for i, p in enumerate(phi_arr)], shape="lpr")
    ov = float((phi.H @ psi).real)
    assert abs(ov) == pytest.approx(np.exp(m.log_abs_overlap(feature_map(x[None]))[0]), rel=1e-9)
