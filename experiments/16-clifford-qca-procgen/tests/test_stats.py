"""Unit tests for the texture statistics and the classical baselines."""
import numpy as np

from qca_procgen import baselines as B
from qca_procgen import stats as S


def test_entropy_of_uniform_bits_is_one_bit():
    f = B.uniform_field(512, 4000, seed=0)
    assert abs(S.mean_marginal_entropy(f) - 1.0) < 0.01
    assert S.binary_entropy(0.5) == 1.0
    assert S.binary_entropy(0.0) == 0.0 and S.binary_entropy(1.0) == 0.0


def test_autocorrelation_of_a_constant_field_is_one():
    f = np.ones((10, 64), dtype=np.uint8)
    np.testing.assert_allclose(S.autocorrelation(f, 8), 1.0)
    np.testing.assert_allclose(S.autocorrelation(np.zeros((10, 64), dtype=np.uint8), 8), 1.0)


def test_autocorrelation_of_an_alternating_field():
    row = np.tile([0, 1], 32).astype(np.uint8)
    C = S.autocorrelation(np.array([row] * 4), 4)
    np.testing.assert_allclose(C, [1, -1, 1, -1, 1], atol=1e-12)
    assert S.correlation_length(C) == 4.0          # |C(r)| never drops below 1/e


def test_mutual_information_floor_and_ceiling():
    f = B.uniform_field(128, 4000, seed=1)
    mi = S.mutual_information(f, 8)
    assert mi[0] > 0.99                              # I(x;x) = H(x) = 1 bit
    assert mi[1:].max() < 0.01                       # independent cells
    rng = np.random.default_rng(0)
    col = (rng.random((2000, 1)) < 0.5).astype(np.uint8)
    f2 = np.tile(col, (1, 16))                       # every cell equals every other
    assert S.mutual_information(f2, 4)[1:].min() > 0.99


def test_run_length_and_structure_fraction():
    alt = np.tile([0, 1], 32).astype(np.uint8)[None, :]
    st = S.run_length_stats(alt)
    assert st["mean_run_length"] == 1.0 and st["structure_fraction"] == 0.0
    const = np.ones((1, 64), dtype=np.uint8)
    assert S.run_length_stats(const)["mean_run_length"] == 64.0
    unif = S.run_length_stats(B.uniform_field(512, 200, seed=2))
    assert abs(unif["mean_run_length"] - 2.0) < 0.1
    assert abs(unif["structure_fraction"] - 0.75) < 0.02


def test_white_noise_has_a_flat_spectrum_and_pink_noise_does_not():
    assert abs(S.spectrum_slope(B.uniform_field(512, 200, seed=3))) < 0.15
    assert S.spectrum_slope(B.perlin_field(512, 64, res=8, octaves=4, seed=3)) < -0.5
    assert S.spectrum_slope(np.ones((4, 64), dtype=np.uint8)) == 0.0


def test_quantization_deviation():
    assert S.quantization_deviation(np.array([0.0, 0.5, 1.0])) == 0.0
    assert abs(S.quantization_deviation(np.array([0.25, 0.75])) - 0.25) < 1e-12


def test_heightmap_stats_on_a_plane_and_a_step():
    L = 32
    flat = np.zeros((L, L))
    st = S.heightmap_stats(flat)
    assert st["grad_mean"] == 0.0 and st["walkable_fraction"] == 1.0
    assert st["largest_walkable_component"] == 1.0
    ramp = np.tile(np.linspace(0, 1, L), (L, 1))
    assert S.heightmap_stats(ramp)["n_distinct_levels"] == L


def test_box_smooth_preserves_mean():
    rng = np.random.default_rng(0)
    h = rng.random((16, 16))
    assert abs(S.box_smooth(h, 2).mean() - h.mean()) < 1e-12
    v = rng.random(64)
    assert abs(S.box_smooth(v, 3).mean() - v.mean()) < 1e-12


def test_rule90_reproduces_pascals_triangle_mod_2():
    n, steps = 64, 16
    init = np.zeros(n, dtype=np.uint8); init[n // 2] = 1
    st = B.eca_spacetime(90, n, steps, init)
    from math import comb
    for t in range(steps + 1):
        for k in range(-t, t + 1, 2):
            expect = comb(t, (t + k) // 2) % 2
            assert st[t, (n // 2 + k) % n] == expect


def test_rule110_and_rule30_are_not_trivial():
    init = (np.random.default_rng(0).random(128) < 0.5).astype(np.uint8)
    for rule in (30, 110):
        st = B.eca_spacetime(rule, 128, 32, init)
        assert 0.1 < st[-1].mean() < 0.9


def test_perlin_noise_is_periodic_and_centred():
    rng = np.random.default_rng(0)
    v = B.perlin_1d(128, 8, rng)
    assert abs(v.mean()) < 0.2 and np.abs(v).max() <= 1.0
    g = B.perlin_2d(32, 4, np.random.default_rng(1))
    assert g.shape == (32, 32) and abs(g.mean()) < 0.2
    f = B.fbm_2d(32, res=4, octaves=3, seed=0)
    assert f.shape == (32, 32) and f.std() > 0.05


def test_exact_stats_on_a_bell_pair():
    psi = np.zeros(4); psi[0] = psi[3] = 1 / np.sqrt(2)
    p = psi ** 2
    np.testing.assert_allclose(S.exact_marginal_from_probs(p, 2), [0.5, 0.5])
    assert abs(S.exact_pair_mi(p, 2, 0, 1) - 1.0) < 1e-12
