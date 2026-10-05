import numpy as np

from qec_tabular.data import load_dataset_npz, make_circuit, sample_dataset, save_dataset_npz


def test_circuit_detector_and_observable_counts():
    c3 = make_circuit(3, 0.001)
    assert c3.num_detectors == 24
    assert c3.num_observables == 1
    c5 = make_circuit(5, 0.001)
    assert c5.num_detectors == 120
    assert c5.num_observables == 1


def test_sample_dataset_shapes_and_dtypes():
    data = sample_dataset(d=3, p=0.005, n_train=200, n_test=80, seed=0)
    assert data["det_train"].shape == (200, data["n_det"])
    assert data["det_test"].shape == (80, data["n_det"])
    assert data["obs_train"].shape == (200,)
    assert data["obs_test"].shape == (80,)
    for arr in (data["det_train"], data["det_test"], data["obs_train"], data["obs_test"]):
        assert arr.dtype == np.uint8
        assert set(np.unique(arr)).issubset({0, 1})


def test_train_test_are_independent_draws():
    # Same circuit, different seeded samplers -> splits should not be identical.
    data = sample_dataset(d=3, p=0.01, n_train=500, n_test=500, seed=0)
    assert not np.array_equal(data["det_train"], data["det_test"])


def test_npz_roundtrip(tmp_path):
    data = sample_dataset(d=3, p=0.005, n_train=150, n_test=60, seed=1)
    path = tmp_path / "dataset.npz"
    save_dataset_npz(path, data)
    assert path.exists()
    loaded = load_dataset_npz(path)
    assert loaded["d"] == 3
    assert loaded["p"] == 0.005
    assert loaded["n_det"] == data["n_det"]
    np.testing.assert_array_equal(loaded["det_train"], data["det_train"])
    np.testing.assert_array_equal(loaded["det_test"], data["det_test"])
    np.testing.assert_array_equal(loaded["obs_train"], data["obs_train"])
    np.testing.assert_array_equal(loaded["obs_test"], data["obs_test"])
