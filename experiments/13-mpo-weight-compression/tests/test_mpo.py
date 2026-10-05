import numpy as np
import pytest

from mpo_compress.mpo import (MPOLinear, choose_factorisation, factorise_pow2, matrix_to_mpo,
                              mpo_bond_dims, mpo_core_grads, mpo_flops, mpo_matvec,
                              mpo_num_params, mpo_svd_truncation_error, mpo_to_matrix, random_mpo)
from mpo_compress.compress import MPOLayer, PruneLayer, QuantLayer, SVDLayer, compress_net, mpo_budget
from mpo_compress.mlp import MLP, SMALL_DIMS

SHAPES = [(512, 64, 3), (256, 512, 3), (10, 256, 3), (1024, 64, 4), (10, 1024, 4), (16, 16, 2)]


def W_of(m, n, seed=0):
    return np.random.default_rng(seed).standard_normal((m, n))


def test_factorise_pow2():
    assert factorise_pow2(64, 3) == (4, 4, 4)
    assert factorise_pow2(512, 3) == (8, 8, 8)
    assert factorise_pow2(256, 3) == (4, 8, 8)
    assert factorise_pow2(1024, 4) == (4, 4, 8, 8)
    assert factorise_pow2(10, 3) == (2, 2, 4)          # padded 10 -> 16
    for n, d in [(10, 3), (64, 4), (1024, 4), (37, 2)]:
        assert int(np.prod(factorise_pow2(n, d))) >= n


@pytest.mark.parametrize("m,n,d", SHAPES)
def test_exact_reconstruction_with_unbounded_chi(m, n, d):
    W = W_of(m, n)
    out_dims, in_dims = choose_factorisation(m, n, d)
    cores = matrix_to_mpo(W, in_dims, out_dims, np.inf)
    np.testing.assert_allclose(mpo_to_matrix(cores, m, n), W, atol=1e-10)
    assert mpo_svd_truncation_error(W, cores) < 1e-12


@pytest.mark.parametrize("m,n,d", SHAPES)
def test_mpolinear_equals_dense_reconstruction(m, n, d):
    W = W_of(m, n, seed=1)
    for chi in (4, 16, np.inf):
        lay = MPOLinear.from_matrix(W, chi, d=d)
        x = np.random.default_rng(2).standard_normal((7, n))
        np.testing.assert_allclose(lay(x), x @ lay.matrix().T, atol=1e-9)
        np.testing.assert_allclose(mpo_matvec(lay.cores, x[0], m), lay.matrix() @ x[0], atol=1e-9)


@pytest.mark.parametrize("m,n,d", SHAPES)
def test_param_count_formula(m, n, d):
    W = W_of(m, n, seed=3)
    out_dims, in_dims = choose_factorisation(m, n, d)
    cores = matrix_to_mpo(W, in_dims, out_dims, 8)
    r = [1] + mpo_bond_dims(cores) + [1]
    expected = sum(r[k] * out_dims[k] * in_dims[k] * r[k + 1] for k in range(d))
    assert mpo_num_params(cores) == expected
    assert all(c.shape == (r[k], out_dims[k], in_dims[k], r[k + 1]) for k, c in enumerate(cores))


def test_flops_formula_reduces_to_dense_for_one_core():
    W = W_of(8, 8, seed=4)
    cores = matrix_to_mpo(W, (8,), (8,), np.inf)
    assert mpo_flops(cores, batch=3) == 2 * 3 * 8 * 8


@pytest.mark.parametrize("m,n,d", [(256, 512, 3), (1024, 64, 4)])
def test_truncation_error_decreases_with_chi(m, n, d):
    W = W_of(m, n, seed=5)
    out_dims, in_dims = choose_factorisation(m, n, d)
    errs, params = [], []
    for chi in (1, 2, 4, 8, 16, 32):
        cores = matrix_to_mpo(W, in_dims, out_dims, chi)
        errs.append(mpo_svd_truncation_error(W, cores))
        params.append(mpo_num_params(cores))
    assert all(errs[i + 1] <= errs[i] + 1e-12 for i in range(len(errs) - 1))
    assert all(params[i + 1] >= params[i] for i in range(len(params) - 1))
    assert errs[0] > errs[-1]


def test_core_gradients_match_finite_differences():
    m, n, d, chi = 32, 16, 3, 3
    W = W_of(m, n, seed=6)
    out_dims, in_dims = choose_factorisation(m, n, d)
    cores = matrix_to_mpo(W, in_dims, out_dims, chi)
    G = np.random.default_rng(7).standard_normal((m, n))
    grads = mpo_core_grads(cores, G, m, n)                 # d/dA of <G, W(A)>
    eps = 1e-6
    for k in range(d):
        idx = tuple(np.random.default_rng(8 + k).integers(0, s) for s in cores[k].shape)
        c = [x.copy() for x in cores]
        c[k][idx] += eps
        fp = (G * mpo_to_matrix(c, m, n)).sum()
        c[k][idx] -= 2 * eps
        fm = (G * mpo_to_matrix(c, m, n)).sum()
        assert abs((fp - fm) / (2 * eps) - grads[k][idx]) < 1e-4 * max(1.0, abs(grads[k][idx]))


def test_random_mpo_control_has_same_shapes_and_norm():
    W = W_of(256, 512, seed=9)
    out_dims, in_dims = choose_factorisation(256, 512, 3)
    cores = matrix_to_mpo(W, in_dims, out_dims, 8)
    rnd = random_mpo(cores, np.random.default_rng(0), W)
    assert [c.shape for c in rnd] == [c.shape for c in cores]
    assert mpo_num_params(rnd) == mpo_num_params(cores)
    assert abs(np.linalg.norm(mpo_to_matrix(rnd, 256, 512)) / np.linalg.norm(W) - 1) < 1e-6


def test_baselines_are_budget_matched_and_reconstruct():
    W = W_of(256, 512, seed=10)
    b = np.zeros(256)
    budget = mpo_budget(W, 8)
    svd = SVDLayer(W, b, max(1, budget // (256 + 512)))
    pr = PruneLayer(W, b, budget)
    assert svd.n_weight_params() <= budget
    assert pr.n_weight_params() == budget
    assert np.count_nonzero(pr.matrix()) == budget
    q8, q4 = QuantLayer(W, b, 8), QuantLayer(W, b, 4)
    assert q8.n_weight_bits() > q4.n_weight_bits()
    assert q8.n_weight_params() == 256 * 512 // 4
    # int8 absmax must be far more accurate than int4
    e8 = np.linalg.norm(W - q8.matrix()) / np.linalg.norm(W)
    e4 = np.linalg.norm(W - q4.matrix()) / np.linalg.norm(W)
    assert e8 < e4 < 1.0


def test_mpo_layer_matches_mpolinear_and_preserves_net_output():
    net = MLP(SMALL_DIMS, seed=0)
    X = np.random.default_rng(11).standard_normal((5, 64))
    ref = net.forward(X)
    c, rep = compress_net(net, "mpo", 10_000, rng=np.random.default_rng(0))   # chi beyond max bond
    np.testing.assert_allclose(c.forward(X), ref, atol=1e-8)
    assert all(isinstance(l, MPOLayer) for l in c.layers)
    lay = c.layers[0]
    np.testing.assert_allclose(lay(X), X @ lay.matrix().T + lay.b, atol=1e-9)


def test_net_gradients_through_compressed_layers_match_finite_differences():
    net = MLP((16, 24, 10), seed=0)
    X = np.random.default_rng(12).standard_normal((8, 16))
    y = np.random.default_rng(13).integers(0, 10, 8)
    c, _ = compress_net(net, "mpo", 3, rng=np.random.default_rng(0), d=2)
    loss, gW, gb = c.loss_and_grads(X, y)
    grads = c.param_grads(gW, gb)
    params = c.params()
    eps = 1e-6
    for pi in (0, 1, len(params) - 2):
        p, g = params[pi], grads[pi]
        idx = tuple(np.random.default_rng(14 + pi).integers(0, s) for s in p.shape)
        p[idx] += eps
        lp = c.loss_and_grads(X, y)[0]
        p[idx] -= 2 * eps
        lm = c.loss_and_grads(X, y)[0]
        p[idx] += eps
        assert abs((lp - lm) / (2 * eps) - g[idx]) < 1e-4 * max(1.0, abs(g[idx]))
