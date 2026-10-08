"""Estimators on synthetic records with known truth: readout flips and their correlation, dispersion, RB, T1/T2*,
and the aggregation (drift, class changes, twin comparison) over synthetic days."""
import json

import numpy as np
import pytest

from noise_census.aggregate import aggregate
from noise_census.analysis import analyse_record
from noise_census.synthetic import synthetic_record


def test_readout_correlation_estimator_finds_planted_pair():
    rec = synthetic_record(n=16, shots=4000, seed=1, pair=(5, 6), pair_rate=0.01)
    m = analyse_record(rec)
    jf = m["readout"]["joint_flips"]
    assert jf["neighbours"]["ci"][0] > 1.5                  # planted neighbour pair dominates the neighbour group
    assert jf["top_pairs"][0]["pair"] == [5, 6]
    assert jf["neighbours"]["significant_bonferroni_1pct"] >= 1
    lo, hi = jf["far_all"]["ci"]
    assert lo < 1.0 < hi * 1.15                               # independent far pairs: ratio ≈ 1
    e01 = np.array(m["readout"]["e01"])
    assert np.median(e01) == pytest.approx(0.01, abs=0.003)


def test_independent_readout_has_no_excess_and_dispersion_one():
    m = analyse_record(synthetic_record(n=16, shots=4000, seed=2))
    jf = m["readout"]["joint_flips"]
    assert jf["neighbours"]["ci"][0] < 1.0 < jf["neighbours"]["ci"][1]
    assert jf["neighbours"]["significant_bonferroni_1pct"] == 0
    D = m["readout"]["dispersion_pooled"]
    assert D["D_ci"][0] < 1.0 < D["D_ci"][1]
    sd = m["readout"]["state_dependent"]["prep_u_0"]
    assert abs(sd["mean_delta"]) < 4 * sd["se_mean"] + 1e-4


def test_bursts_raise_dispersion():
    m = analyse_record(synthetic_record(n=16, shots=4000, seed=3, burst_rate=0.004))
    assert m["readout"]["dispersion_pooled"]["D_ci"][0] > 1.2
    assert m["readout"]["joint_flips"]["far_all"]["ci"][0] > 1.5   # bursts correlate every pair, near or far


def test_rb_t1_t2_estimators_recover_truth():
    n = 16
    epc = np.linspace(2e-4, 2e-3, n)
    t1 = np.linspace(80, 300, n)
    t2 = np.linspace(50, 200, n)
    m = analyse_record(synthetic_record(n=n, shots=8000, seed=4, epc=epc, t1_us=t1, t2_us=t2), n_boot=60)
    est = np.array(m["rb"]["epc"])
    assert np.median(est / epc) == pytest.approx(1.0, abs=0.15)
    assert m["rb"]["vs_calibration"]["spearman"]["rho"] > 0.8
    T1 = np.array(m["idle"]["t1"]["T1_us"])
    assert np.median(T1 / t1) == pytest.approx(1.0, abs=0.1)
    T2 = np.array(m["idle"]["t2"]["T2star_apparent_us"])
    assert np.median(T2 / t2) == pytest.approx(1.0, abs=0.1)
    assert m["headline"]["t1_over_calibration_median"] == pytest.approx(1.0, abs=0.1)


def test_aggregation_on_two_synthetic_days(tmp_path):
    n = 16
    hw = tmp_path / "hardware"
    hw.mkdir()
    e10_day2 = np.full(n, 0.02); e10_day2[5] = 0.12                  # qubit 5 goes bad on day 2
    t1_day2 = np.full(n, 150.0) * 0.8                                 # T1 drops 20 % everywhere
    recs = [synthetic_record(n=n, seed=10, tag="2026-10-01"),
            synthetic_record(n=n, seed=11, tag="2026-10-02", e10=e10_day2, t1_us=t1_day2),
            synthetic_record(n=n, seed=12, tag="pseudo-day-1", backend="fake_synth", fake=True)]
    for r in recs:
        r["metrics"] = analyse_record(r, n_boot=40)
        (hw / f"exp43-noise-census_{r['backend']}_{r['job_id']}.json").write_text(json.dumps(r))
    (hw / "exp43-noise-census_dry_run.json").write_text("{}")                      # skipped
    s = aggregate(hw, tmp_path, figures=True, n_boot=40)
    assert s["n_records"] == 3
    assert s["series"]["ibm_synth"] == ["2026-10-01", "2026-10-02"]
    d = s["drift"]["ibm_synth"]["per_metric"]
    assert 5 in d["assignment_error"]["class_changers_2x_median"]
    assert d["assignment_error"]["n_class_changers"] >= 1
    med = d["t1_us"]["per_day_median"]
    assert med[1] / med[0] == pytest.approx(0.8, abs=0.08)
    assert s["drift"]["rehearsal"]["n_days"] == 1
    tw = s["twin_vs_device"]
    assert len(tw) == 2 and tw[0]["twin"] == "fake_synth"
    assert (tmp_path / "census_days.csv").read_text().count("\n") == 4
    for f in s["figures"]:
        assert (tmp_path / f).stat().st_size > 1000


def test_measured_physical_handles_both_harness_layout_forms():
    from noise_census.analysis import measured_physical
    it = {"label": "w", "meta": {"measured": [7, 3, 9]}}
    full = list(range(12))                                     # older harness: virtual → physical, device width
    assert measured_physical({**it, "physical_qubits": full}, 12) == ([7, 3, 9], True)
    perm = full[::-1]
    assert measured_physical({**it, "physical_qubits": perm}, 12) == ([4, 8, 2], False)
    assert measured_physical({**it, "physical_qubits": [3, 7, 9]}, 12) == ([7, 3, 9], True)   # active-qubit list
    with pytest.raises(ValueError):
        measured_physical({**it, "physical_qubits": [3, 7]}, 12)


def test_dead_qubit_is_flagged_without_runtime_warnings():
    """IBM marks a dead qubit with sx error 1.0 (ibm_fez qubit 72 on 2026-10-08): RB never leaves the floor, and
    1 − 3/2 e_sx < 0 is outside the calibration product. Both must be listed, not warned about, and skipped."""
    import warnings
    from noise_census.synthetic import _counts
    n = 12
    epc = np.linspace(2e-4, 2e-3, n)
    epc[5] = 0.5                                              # p = 0: P0(m) sits on the floor at every length
    rec = synthetic_record(n=n, shots=2000, seed=7, epc=epc, t1_us=np.linspace(80, 300, n), t2_us=np.linspace(50, 200, n))
    cal = rec["items"][0]["meta"]["plan"]["calibration"]
    cal["sx_error"][5] = cal["x_error"][5] = 1.0
    cal["t2_us"][5] = None
    bits = np.random.default_rng(0).integers(2, size=(400, n))
    rec["items"].append({"label": "mirall_d04", "meta": {"family": "mirror_all", "depth": 4, "layers": 12,
                                                         "measured": list(range(n))},
                         "physical_qubits": [], "exact": {"target": "0" * n}, "counts": _counts(bits), "shots": 400,
                         "ops": {}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = analyse_record(rec, n_boot=40)
    bad = [str(w.message) for w in caught if any(s in str(w.message) for s in
                                                  ("All-NaN", "log1p", "Degrees of freedom"))]
    assert bad == []
    assert [b["qubit"] for b in m["calibration_broken_qubits"]] == [5]
    assert m["calibration_broken_qubits"][0]["t2_us"] is None
    assert m["rb"]["unresolved_qubits"] == [5]
    assert m["mirror_all"]["calibration_product_excluded_qubits"] == [5]
    F = m["mirror_all"]["circuits"][0]["calibration_process_fidelity"]
    assert 0 < F < 1
    assert m["rb"]["vs_calibration"]["median_ratio"]["n"] == n - 1
    assert m["headline"]["rb_epc_over_calibration_median"] == pytest.approx(1.0, abs=0.2)
