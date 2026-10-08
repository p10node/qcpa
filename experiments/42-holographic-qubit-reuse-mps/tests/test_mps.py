"""Exact contraction vs brute force, closed forms of the Markov family, transfer-matrix ξ vs fitted decay, the noise
instrument's limits, the TFIM referee."""
import math

import numpy as np
import pytest

from holographic_mps import analysis as A
from holographic_mps import mps as M
from holographic_mps import noise as N
from holographic_mps import states as S
from holographic_mps import tfim as T

THETAS = [0.0, 0.3, S.theta_for_xi(5), math.pi / 2]


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("memory", ["z", "x"])
def test_markov_mps_vs_bruteforce_and_closed_form(theta, memory):
    sp = S.markov(theta, memory)
    for L in (1, 4, 9):
        assert M.tvd(M.brute_force_distribution(sp, L), M.mps_distribution(sp, L)) < 1e-12
    ch = M.chain(sp, 40)
    assert np.allclose(ch.z(), S.markov_exact_z(theta, 40), atol=1e-12)
    assert np.allclose(ch.zz_from(7, 20), math.cos(theta) ** np.arange(1, 21), atol=1e-12)
    xi = M.xi_from_instrument(M.ideal_instrument(sp))["xi"]
    ref = S.xi_markov(theta)
    assert (math.isinf(xi) and math.isinf(ref)) or abs(xi - ref) < 1e-9


def test_memory_bases_same_distribution():
    for th in (0.0, 0.4):
        assert M.tvd(M.mps_distribution(S.markov(th, "z"), 8), M.mps_distribution(S.markov(th, "x"), 8)) < 1e-12


def test_chi4_mps_vs_bruteforce():
    rng = np.random.default_rng(3)
    sp = S.tfim_chi4(rng.uniform(-3, 3, S.chi4_n_params()))
    for L in (3, 7):
        assert M.tvd(M.brute_force_distribution(sp, L), M.mps_distribution(sp, L)) < 1e-12
    sp = T.chi4_spec()
    assert sp.chi == 4 and sp.n_2q() == 4
    assert M.tvd(M.brute_force_distribution(sp, 8), M.mps_distribution(sp, 8)) < 1e-12


def test_zz_matrix_and_marginals_consistent():
    sp = T.chi4_spec()
    ch = M.chain(sp, 30)
    Z = ch.zz_matrix()
    assert np.allclose(Z[4, 5:16], ch.zz_from(4, 11), atol=1e-12)
    P3 = ch.window_marginals(3)
    assert np.allclose(P3.sum(axis=1), 1)
    # ⟨Z_i Z_{i+1}⟩ from the 2-site marginals
    P2 = ch.window_marginals(2)
    zz = P2 @ np.array([1, -1, -1, 1])
    assert np.allclose(zz, np.diag(Z, 1), atol=1e-12)
    # brute-force 3-site marginal at L = 8
    p = M.brute_force_distribution(sp, 8).reshape([2] * 8)
    m = p.sum(axis=(0, 1, 5, 6, 7)).reshape(-1)
    assert np.allclose(m, M.chain(sp, 8).window_marginals(3)[2], atol=1e-12)


@pytest.mark.parametrize("fam", ["xi5", "xi15", "tfim4"])
def test_transfer_xi_vs_fitted_decay(fam):
    sp = T.chi4_spec() if fam == "tfim4" else S.markov(S.theta_for_xi(float(fam[2:])), "z")
    K = M.ideal_instrument(sp)
    xi = M.xi_from_instrument(K)
    b = M.bulk_values(K, 60)
    C = b["zz"] - b["z"] ** 2
    r = np.arange(1, 61)
    lo, hi = (15, 40) if fam == "tfim4" else (3, 40)
    f = A.fit_decay_exact(r[lo:hi], np.abs(C[lo:hi]), floor=1e-14)
    assert abs(f["lambda"] - xi["lambda"]) < 2e-3
    if fam != "tfim4":
        assert abs(f["xi"] - float(fam[2:])) < 1e-6


def test_sampler_matches_marginals():
    sp = S.markov(0.5, "x")
    ch = M.chain(sp, 40)
    s = ch.sample(40000, np.random.default_rng(0)).astype(int)
    z = (1 - 2 * s).mean(axis=0)
    assert np.max(np.abs(z - ch.z()) / np.sqrt((1 - ch.z() ** 2) / 40000 + 1e-12)) < 4.5


def test_noise_instrument_limits():
    for sp in (S.markov(0.4, "x"), S.markov(0.0, "z"), T.chi4_spec()):
        assert np.allclose(N.instrument(sp), M.ideal_instrument(sp), atol=1e-12)
        assert np.allclose(N.instrument(sp, N.NoiseParams()), M.ideal_instrument(sp), atol=1e-12)
        nz = N.NoiseParams(gamma=0.03, dephase=0.02, depol=0.01, e01=0.01, e10=0.03, reset_err=0.02,
                           p1={0: 1e-3}, p2={(0, sp.k): 5e-3})
        K = N.instrument(sp, nz)
        # trace preserving: tr ∘ (K0 + K1) = tr
        tr = M.trace_vec(sp.chi)
        assert np.allclose(tr @ (K[0] + K[1]), tr, atol=1e-12)


def test_ghz_decay_equals_per_reuse_error():
    """GHZ-Z with amplitude damping γ per reuse: C̄(r) ∝ (1 − γ)^r; GHZ-X with pure dephasing p: (1 − 2p)^r, and
    Z-memory is blind to pure dephasing (the design premise of the two memory bases)."""
    L = 60
    for mem, kw, lam in (("z", {"gamma": 0.03}, 0.97), ("x", {"dephase": 0.02}, 0.96), ("z", {"dephase": 0.2}, 1.0)):
        sp = S.markov(0.0, mem)
        ch = M.Chain(N.instrument(sp, N.NoiseParams(**kw)), N.init_rho(sp), L)
        cb = A.cbar_from_cov(ch.cov_matrix())
        r = np.arange(1, len(cb) + 1)
        f = A.fit_decay_exact(r, cb)
        assert abs(f["lambda"] - lam) < 1e-9


def test_thermal_params():
    g, p = N.thermal_params(3e-6, 150e-6, 100e-6)
    assert abs(g - (1 - math.exp(-3 / 150))) < 1e-12
    assert abs(math.sqrt(1 - g) * (1 - 2 * p) - math.exp(-3 / 100)) < 1e-12


def test_tfim_reference():
    g = 1.2
    E, psi = T.ed_ground_state(12, g, periodic=True)
    assert abs(E / 12 - T.e0_exact(g)) < 2e-3
    d = T.load_or_optimise(g)
    assert d["rel_error"] < 2e-3
    sp = T.chi4_spec(g)
    en = T.energy_density(sp, g)
    assert abs(en["e"] - d["e"]) < 1e-9 and abs(en["z"]) < 0.05
    tr = T.schmidt_truncation(T.ed_ground_state(10, g)[1], 10, 4)
    assert 0 <= tr["max_discarded"] < 1e-2
