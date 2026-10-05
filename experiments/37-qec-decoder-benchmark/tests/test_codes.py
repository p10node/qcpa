import numpy as np
import pytest

from qec_decoders import gf2
from qec_decoders.codes import BB_CODES, css_code, dem_to_matrices, make_circuit


@pytest.mark.parametrize("name", list(BB_CODES))
def test_bb_css_commutation_and_parameters(name):
    code = css_code(name)
    n, k, _ = BB_CODES[name][4]
    # CSS condition: every X check commutes with every Z check
    assert not np.any((code.HX.astype(int) @ code.HZ.T.astype(int)) % 2)
    assert code.n == n and code.k == k
    # (3,6)-regular LDPC: weight-6 checks, every qubit in 3 checks of each type
    assert set(code.HX.sum(1)) == {6} and set(code.HZ.sum(1)) == {6}
    assert set(code.HX.sum(0)) == {3} and set(code.HZ.sum(0)) == {3}
    # logicals commute with the opposite checks and pair up non-degenerately
    assert not np.any((code.HX.astype(int) @ code.LZ.T) % 2)
    assert not np.any((code.HZ.astype(int) @ code.LX.T) % 2)
    assert gf2.rank((code.LX.astype(int) @ code.LZ.T) % 2) == k


def test_gf2_rank_and_nullspace():
    rng = np.random.default_rng(3)
    for _ in range(20):
        M = rng.integers(0, 2, size=(7, 12)).astype(np.uint8)
        N = gf2.nullspace(M)
        assert N.shape[0] == 12 - gf2.rank(M)
        assert not np.any((M.astype(int) @ N.T) % 2)


def test_random_consistent_solutions_satisfy_syndrome():
    code = css_code("bb72")
    solver = gf2.SyndromeSolver(code.HZ)
    rng = np.random.default_rng(0)
    e = (rng.random((50, code.n)) < 0.1).astype(np.uint8)
    S = (e.astype(int) @ code.HZ.T % 2).astype(np.uint8)
    E = solver.random_solutions(S, rng)
    assert np.array_equal((E.astype(int) @ code.HZ.T) % 2, S)
    assert not np.array_equal(E, e)   # a random coset element, not the true error


def test_circuit_sizes():
    assert make_circuit(3, 1e-3).num_detectors == 24
    assert make_circuit(5, 1e-3).num_detectors == 120
    assert make_circuit(3, 1e-3, family="repetition").num_detectors == 8
    assert make_circuit(3, 1e-3).num_observables == 1


@pytest.mark.parametrize("family,d", [("surface", 3), ("repetition", 5)])
def test_dem_matrices_reproduce_sampled_syndromes(family, d):
    """Errors sampled from the DEM, pushed through (H, L), give exactly Stim's detectors/observables."""
    dem = make_circuit(d, 5e-3, family=family).detector_error_model(decompose_errors=False)
    dm = dem_to_matrices(dem)
    det, obs, err = dem.compile_sampler(seed=1).sample(3000, return_errors=True)
    col = np.array(dm.instr_to_col)
    E = np.zeros((err.shape[0], dm.H.shape[1]), dtype=np.int64)
    for j in range(err.shape[1]):
        E[:, col[j]] ^= err[:, j].astype(np.int64)
    assert np.array_equal((E @ dm.H.T) % 2, det.astype(np.int64))
    assert np.array_equal((E @ dm.L.T) % 2, obs.astype(np.int64))
    assert np.all((dm.priors > 0) & (dm.priors < 0.5))
