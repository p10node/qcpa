import numpy as np

from qkernel_anomaly.data import N_SYSCALLS, anomaly_profiles, benign_profiles, generate_dataset, generate_trace


def test_transition_matrices_are_row_stochastic():
    rng = np.random.default_rng(0)
    for P in {**benign_profiles(rng), **anomaly_profiles(rng)}.values():
        assert P.shape == (N_SYSCALLS, N_SYSCALLS)
        assert np.allclose(P.sum(axis=1), 1.0, atol=1e-10)
        assert (P >= 0).all()


def test_generate_trace_shape_and_range():
    rng = np.random.default_rng(0)
    P = benign_profiles(rng)["web_server"]
    tr = generate_trace(P, length=25, rng=rng)
    assert tr.shape == (25,)
    assert tr.min() >= 0 and tr.max() < N_SYSCALLS


def test_generate_dataset_sizes_and_labels():
    ds = generate_dataset(n_train_benign=20, n_test_benign=10, n_test_anomaly=6, trace_len=15, seed=0)
    assert len(ds.train_traces) == 20
    assert len(ds.test_traces) == 16
    assert ds.test_labels.sum() == 6
    assert set(np.unique(ds.test_labels)) <= {0, 1}
