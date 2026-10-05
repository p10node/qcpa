import numpy as np
import pymatching

from qec_tabular.data import make_circuit, sample_dataset
from qec_tabular.decoders import run_decoders
from qec_tabular.metrics import score_decoder


def test_pymatching_ler_below_1pct_at_d3_p0001():
    """Contract requirement: PyMatching logical error rate at d=3, p=0.001 is < 0.01."""
    data = sample_dataset(d=3, p=0.001, n_train=2000, n_test=20_000, seed=0)
    dem = data["circuit"].detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    pred = matching.decode_batch(data["det_test"])[:, 0]
    ler = float(np.mean(pred != data["obs_test"]))
    assert ler < 0.01, f"MWPM LER at d=3,p=0.001 was {ler}, expected < 0.01"


def test_all_zero_syndrome_decodes_to_no_flip():
    """Contract requirement: the all-zero syndrome must decode to 'no logical flip'."""
    circuit = make_circuit(3, 0.005)
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    zero_syndrome = np.zeros((5, circuit.num_detectors), dtype=np.uint8)
    pred = matching.decode_batch(zero_syndrome)
    assert np.all(pred == 0)


def test_run_decoders_returns_all_expected_names_with_valid_predictions():
    data = sample_dataset(d=3, p=0.01, n_train=500, n_test=200, seed=0)
    out = run_decoders(
        data["circuit"], data["det_train"], data["obs_train"], data["det_test"], data["obs_test"], seed=0
    )
    expected = {"mwpm", "majority", "parity", "logreg", "hgb", "mlp", "knn", "hybrid_hgb"}
    assert expected.issubset(out.keys())
    for name, res in out.items():
        pred = res["pred"]
        assert pred.shape == (200,)
        assert set(np.unique(pred)).issubset({0, 1})
        assert res["train_time_s"] >= 0
        assert res["decode_time_per_sample_s"] >= 0


def test_majority_baseline_predicts_constant_and_matches_class_balance():
    data = sample_dataset(d=3, p=0.001, n_train=2000, n_test=200, seed=0)
    out = run_decoders(
        data["circuit"], data["det_train"], data["obs_train"], data["det_test"], data["obs_test"], seed=0
    )
    pred = out["majority"]["pred"]
    assert len(set(pred.tolist())) == 1
    # At p=0.001, class 0 (no flip) is overwhelmingly the majority.
    assert pred[0] == 0


def test_score_decoder_perfect_and_worst_case():
    y = np.array([0, 0, 1, 1, 0, 1], dtype=np.uint8)
    perfect = score_decoder(y, y, n_boot=200, seed=0)
    assert perfect["ler"] == 0.0
    assert perfect["balanced_accuracy"] == 1.0
    inverted = score_decoder(y, 1 - y, n_boot=200, seed=0)
    assert inverted["ler"] == 1.0
