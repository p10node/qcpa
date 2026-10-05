import math
import warnings

import numpy as np
import pytest
from qcore import get_backend

warnings.filterwarnings("ignore", message=".*kahypar.*")

from rcs_xeb.circuits import make_spec, chain_patterns, grid_patterns
from rcs_xeb import xeb as X
from rcs_xeb.tn import tn_amplitude_cost
from rcs_xeb.mps import mps_fidelity
from rcs_xeb.noisy import noisy_probabilities, pauli_trajectory_xeb
from rcs_xeb.spoofers import patch_probs, product_of_marginals

BE = get_backend("numpy")


def probs(c):
    p = np.abs(BE.statevector(c)) ** 2
    return p / p.sum()


def test_patterns_are_matchings():
    for pats in (chain_patterns(9), grid_patterns(4, 6), grid_patterns(2, 3)):
        for layer in pats:
            qs = [q for e in layer for q in e]
            assert len(qs) == len(set(qs)) and len(layer) > 0


@pytest.mark.parametrize("top", ["1d", "2d"])
def test_tn_amplitude_equals_statevector(top):
    spec = make_spec(top, 6, 4, 3)
    c = spec.circuit()
    psi = BE.statevector(c)
    res = tn_amplitude_cost(c, max_time=0.2, max_repeats=8, n_amps=4, psi=psi, rng=np.random.default_rng(1))
    assert res["contracted"] and res["rel_err"] < 1e-9
    # the aer backend (used by run.py) agrees with numpy as well
    np.testing.assert_allclose(np.abs(get_backend("aer").statevector(c)) ** 2, np.abs(psi) ** 2, atol=1e-12)


def test_ideal_samples_porter_thomas_and_uniform_zero():
    """n = 8: deep random circuits are Porter-Thomas, so ideal-sample XEB = 1 - 2/(2^n+1) + O(1/sqrt(S));
    uniform samples score 0."""
    n, S = 8, 4000
    rng = np.random.default_rng(0)
    ideal, unif, exact = [], [], []
    for seed in range(6):
        p = probs(make_spec("2d", n, 32, seed).circuit())
        F, se = X.xeb_from_indices(p, X.sample_indices(p, S, rng))
        assert abs(F - X.ideal_xeb(p)) < 4 * se                  # sampled estimate of this circuit's value
        ideal.append(F); exact.append(X.ideal_xeb(p))
        Fu, seu = X.xeb_from_indices(p, X.uniform_indices(n, S, rng))
        assert abs(Fu) < 4 * seu
        unif.append(Fu)
    pt = 1 - 2 / (2 ** n + 1)
    assert abs(np.mean(ideal) - pt) < 0.15 and abs(np.mean(exact) - pt) < 0.15
    assert abs(np.mean(unif)) < 0.05


def test_product_sampler_exact_on_product_state():
    n = 6
    spec = make_spec("1d", n, 0, 5)               # depth 0: one layer of Haar single-qubit gates, no CZ
    p = probs(spec.circuit())
    m, q = product_of_marginals(p, n)
    np.testing.assert_allclose(q, p, atol=1e-12)
    assert abs(X.xeb_exact(p, q) - X.ideal_xeb(p)) < 1e-10
    rng = np.random.default_rng(2)
    idx = X.sample_product(m, 20000, rng)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    assert np.max(np.abs(bits.mean(axis=0) - m)) < 0.02


def test_patch_exact_when_no_cz_crosses_the_cut():
    spec = make_spec("1d", 8, 1, 0)              # one even CZ layer; the cut bond (3,4) is odd
    assert spec.n_cut_cz == 0
    p = probs(spec.circuit())
    qA, qB = patch_probs(BE, spec)
    np.testing.assert_allclose(np.kron(qA, qB), p, atol=1e-12)


def test_density_noiseless_equals_ideal_and_trajectories_match_density():
    spec = make_spec("2d", 6, 6, 1)
    c = spec.circuit()
    p = probs(c)
    p0 = noisy_probabilities(c, 0.0)
    np.testing.assert_allclose(p0, p, atol=1e-10)
    assert abs(X.xeb_exact(p, p0) - X.ideal_xeb(p)) < 1e-8
    pn = noisy_probabilities(c, 1e-2)
    ex = X.xeb_exact(p, pn)
    assert ex < X.ideal_xeb(p)
    tr = pauli_trajectory_xeb(BE, spec, 1e-2, 300, np.random.default_rng(4), p)
    assert abs(tr["xeb"] - ex) < 4 * tr["se"]


def test_models_and_crossing():
    assert X.fidelity_model(10, 5, 0.0) == 1.0
    assert X.fidelity_model(30, 12, 1e-3, form="pauli") > X.fidelity_model(30, 12, 1e-3, form="replace")
    p1 = X.crossing_p1(0.1, 1.0, 40, 20)
    assert abs(X.fidelity_model(40, 20, p1) - 0.1) < 1e-4
    assert X.crossing_p1(2.0, 1.0, 40, 20) == 0.0 and X.crossing_p1(-0.1, 1.0, 40, 20) is None


def test_mps_exact_at_full_bond_dimension():
    spec = make_spec("1d", 8, 8, 2)
    c = spec.circuit()
    psi = BE.statevector(c)
    assert mps_fidelity(c, 16, psi)["F"] > 1 - 1e-9
    assert mps_fidelity(c, 2, psi)["F"] < 0.99
