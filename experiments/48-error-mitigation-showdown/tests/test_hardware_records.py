"""The three finished ibm_fez Estimator records (raw / TREX / ZNE, 2026-10-08), analysed offline: no network."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _offline():
    spec = importlib.util.spec_from_file_location("exp48_offline", ROOT / "scripts" / "analyse_hardware_offline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ibm_fez_records_and_zne_anomaly():
    M = _offline()
    if not all((M.HW / a / f"{M.NAME}_{M.BACKEND}_{j}.json").exists() for a, j in M.JOBS.items()):
        pytest.skip("ibm_fez records not present")
    recs, pend = M.load_records()
    lats = M.device_lattices(pend)
    chk = M.consistency(recs, pend, lats)
    # same circuits in all three jobs, and every metrics.rows value is reproduced from the stored evs / stds / extra:
    # the ZNE "+0.0000 ± 0.0000" rows are not a parsing problem of qcore.hwjob.item_evs_from_pub
    assert chk["same_labels"] and chk["same_signatures"] and chk["same_qubits"] and chk["same_phys_per_lattice"]
    assert chk["n_qubits"] == 100 and chk["rows_reproduced_max_abs_dev"] < 1e-12
    S = M.zne_diagnostics(recs["zne"], lats, B=0, seed=0)["summary"]
    named = {(lab, obs) for lab, obs, _, _ in S["degenerate_named"]}
    assert {("ball100_th0.80_k10-zne", "w10"), ("ball100_th1.57_k05-zne", "w10"), ("ball50_th0.80_k05-zne", "stab")} <= named
    assert 0 < S["degenerate_max_abs_value"] < 1e-6 and S["degenerate_max_se"] < 1e-3
    # the runtime's extrapolation stds = residual-scaled (χ²/dof, dof = 1) fit SE × the Student-t(1) 68 % quantile
    assert abs(S["runtime_std_over_residual_scaled_se"]["median"] - M.T1DOF_68) < 0.01
    # the offline re-fit is a decaying exponential whose value equals the runtime's on a healthy row, with an honest SE
    it = next(i for i in recs["zne"]["items"] if i["label"] == "ball100_th0.80_k10-zne")
    k = it["meta"]["obs_names"].index("stab")
    import numpy as np
    rf = M.refit(np.asarray(it["extra"]["evs_noise_factors"][k]), np.asarray(it["extra"]["stds_noise_factors"][k]))
    assert rf["extrapolator"] == "exponential" and abs(rf["value"] - it["evs"][k]) < 1e-4
    assert rf["se"] > 10 * it["stds"][k]          # 0.003 reported; the per-factor SEs (≈ 0.016–0.021) imply ≈ 0.07
