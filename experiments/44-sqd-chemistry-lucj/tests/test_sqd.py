"""SQD conventions and the 20-qubit exact check."""
import numpy as np

from sqd_chemistry import sqd
from sqd_chemistry.chem import CHEM_ACC_MHA, sample_from_ci_vector, strings_to_bits


def test_bit_conventions_hf_only(n2_10o):
    s = n2_10o
    hf = strings_to_bits(np.array([0b11111]), np.array([0b11111]), s.norb)
    bits = np.repeat(hf, 50, axis=0)
    assert sqd.bits_to_counts(bits) == {"1" * 5 + "0" * 5 + "1" * 5 + "0" * 5: 50}
    assert (sqd.counts_to_bits({"11111000001111100000": 3}, 10) == hf).all()
    r = sqd.run_sqd(s, bits, sqd.SQDConfig(samples_per_batch=10, max_dim=10, max_iterations=2), seed=0)
    assert r["dim"] == 1 and abs(r["energy"] - s.e_hf) < 1e-9     # one determinant -> exactly E_HF


def test_alpha_beta_order_matters_for_open_strings(n2_10o):
    # a sample with alpha = HF and beta = a single excitation lands in the (5, 5) sector in qcore order
    s = n2_10o
    b = strings_to_bits(np.array([0b11111]), np.array([0b101111]), s.norb)
    st = sqd.sector_stats(b, s.norb, s.nelec)
    assert st["right_sector_fraction"] == 1.0
    ba = sqd.to_bitarray(b)
    from qiskit_addon_sqd.counts import bit_array_to_arrays
    mat, _ = bit_array_to_arrays(ba)
    # qiskit-addon-sqd rows are [b_{N-1} .. b_0, a_{N-1} .. a_0]: alpha on the right
    assert list(mat[0][::-1][:10].astype(int)) == list(b[0, :10].astype(int))
    assert list(mat[0][::-1][10:].astype(int)) == list(b[0, 10:].astype(int))


def test_sqd_on_noiseless_ground_state_samples_reaches_chemical_accuracy(n2_10o):
    # exact samples of the 20-qubit ground state -> SQD recovers E_FCI within 1 kcal/mol
    s = n2_10o
    bits = sample_from_ci_vector(s.fci_vec, s.norb, s.nelec, 200_000, np.random.default_rng(1))
    r = sqd.run_sqd(s, bits, sqd.SQDConfig(samples_per_batch=4000, max_dim=252, max_iterations=3), seed=1)
    assert r["energy"] >= s.e_fci - 1e-9                       # variational
    assert r["error_mha"] < CHEM_ACC_MHA


def test_sqd_is_variational_and_recovery_runs_on_noise(n2_10o):
    s = n2_10o
    rng = np.random.default_rng(2)
    bits = sqd.uniform_bits(s.norb, 3000, rng)
    st = sqd.sector_stats(bits, s.norb, s.nelec)
    assert abs(st["right_sector_fraction"] - 252 ** 2 / 2 ** 20) < 0.02
    r = sqd.run_sqd(s, bits, sqd.SQDConfig(samples_per_batch=300, max_dim=40, max_iterations=3), seed=2)
    assert r["energy"] is not None and r["energy"] >= s.e_fci - 1e-9 and r["dim"] <= 40 ** 2


def test_depolarise_limits():
    rng = np.random.default_rng(3)
    ideal = np.zeros((20000, 8), dtype=bool)
    assert not sqd.depolarise(ideal, 1.0, None, rng).any()
    noisy = sqd.depolarise(ideal, 0.0, None, rng)
    assert abs(noisy.mean() - 0.5) < 0.01
    ro = sqd.depolarise(ideal, 1.0, np.full(8, 0.1), rng)
    assert abs(ro.mean() - 0.1) < 0.01
