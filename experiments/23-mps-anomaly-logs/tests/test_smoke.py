import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["backend"] == "none (classical tensor network)"
    for f in ("roc_curves.png", "auc_vs_chi.png", "entanglement_importance.png",
              "training_curve.png"):
        assert (tmp_path / f).exists()
    m = res["metrics"]
    agg = m["aggregate_roc_auc"]
    chi_star = m["diagnostics"]["chi_star"]
    # the trained MPS must beat both the untrained control and the chi = 1 product state
    assert agg[f"mps_chi{chi_star}"]["roc_auc_mean"] > agg[f"mps_untrained_chi{chi_star}"]["roc_auc_mean"]
    assert agg[f"mps_chi{chi_star}"]["roc_auc_mean"] > agg["mps_chi1"]["roc_auc_mean"]
    # the chi = 1 MPS and the independently fitted product state must agree
    assert abs(agg["mps_chi1"]["roc_auc_mean"] - agg["product_state"]["roc_auc_mean"]) < 0.02
    # every detector reported with a bootstrap CI that brackets the point estimate
    for name, blk in m["seed0_detail"].items():
        lo, hi = blk["roc_auc_ci"]
        assert lo <= blk["roc_auc"] + 1e-9 and blk["roc_auc"] <= hi + 1e-9, name
        assert set(blk["per_type_auc"]) == {"exception_burst", "retry_storm", "missing_replica",
                                            "profile_drift", "truncated"}
    assert len(m["diagnostics"]["bond_entropy"]) == res["config"]["n_features"] - 1
    assert m["feature_order_ablation"]["n_permutations"] >= 3
    assert res["metrics"]["proxy_audit"]["n_points"] >= 3
