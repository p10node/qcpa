"""The finished ibm_fez record (job db3l194vf2bc73ctclpg) re-analysed offline: the stored counts must reproduce the
record's own metrics, and the per-qubit calibration snapshot must reproduce the record's calibration summaries and the
latency estimate (skipped if the record is not in the checkout)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dynamic_entanglement.analysis import ReadoutModel, feedforward_latency_estimate, summarise_circuit_pair
from dynamic_entanglement.circuits import make_plan

ROOT = Path(__file__).resolve().parents[1]
JOB = "db3l194vf2bc73ctclpg"
REC = ROOT / "results" / "hardware" / f"exp40-dynamic-ghz_ibm_fez_{JOB}.json"
CAL = ROOT / "results" / "hardware" / f"ibm_fez_calibration_{JOB}.json"

pytestmark = pytest.mark.skipif(not (REC.exists() and CAL.exists()), reason="hardware record not in this checkout")


@pytest.fixture(scope="module")
def data():
    spec = importlib.util.spec_from_file_location("ahr", ROOT / "scripts" / "analyse_hardware_record.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return json.loads(REC.read_text()), json.loads(CAL.read_text()), mod


def test_counts_reproduce_record_metrics(data):
    R, snap, mod = data
    by = {(it["meta"]["n"], it["meta"]["protocol"], it["meta"]["basis"]): it for it in R["items"]}
    for proto in ("unitary", "dynamic", "deferred"):
        row = R["metrics"]["per_circuit_pair"][f"{proto}_n8"]
        cal = mod.calibration(snap, row["physical_qubits"])
        fid = summarise_circuit_pair(make_plan(8, proto), mod.counts_of(by[(8, proto, "Z")]),
                                     mod.counts_of(by[(8, proto, "X")]), ReadoutModel.symmetric(cal.e_ro),
                                     R["args"]["n_boot"], R["args"]["seed"])
        for v in ("raw", "mit"):
            for k in ("F_TG", "F_pop", "F_pop_se", "p_z", "x_all", "zz_mean"):
                assert fid[v][k] == pytest.approx(row["measured"][v][k], abs=1e-12), (proto, v, k)
        assert fid["raw"]["p_z_ci95"][0] < fid["raw"]["p_z"] < fid["raw"]["p_z_ci95"][1]


def test_calibration_snapshot_matches_record(data):
    R, snap, mod = data
    assert snap["last_update"] == R["calibration"]["last_update"]
    for lab, row in R["metrics"]["per_circuit_pair"].items():
        s = mod.calibration(snap, row["physical_qubits"]).summary()
        for k, v in row["calibration_on_qubits"].items():
            assert s[k] == pytest.approx(v, rel=1e-9), (lab, k)
    for n in ("8", "16"):                                   # the latency estimate needs the per-qubit T2
        b = R["metrics"]["per_circuit_pair"][f"dynamic_n{n}"]
        c = R["metrics"]["per_circuit_pair"][f"deferred_n{n}"]["measured"]["raw"]
        t2 = mod.calibration(snap, b["physical_qubits"]).t2
        est = feedforward_latency_estimate(b["measured"]["raw"]["x_all"], b["measured"]["raw"]["x_all_se"],
                                           c["x_all"], c["x_all_se"], t2)
        assert est["t_ff_us"] == pytest.approx(R["metrics"]["comparisons"][n]["t_ff_estimate"]["t_ff_us"], rel=1e-9)


def test_resolved_ordering_helper(data):
    _, _, mod = data
    assert mod.resolved({"unitary": (0.7, 0.01), "deferred": (0.47, 0.01), "dynamic": (0.43, 0.01)}) == "A > C > B"
    assert mod.resolved({"unitary": (0.0, 0.02), "deferred": (0.01, 0.02), "dynamic": (-0.01, 0.02)}) == "C ≈ A ≈ B"
    assert np.isfinite(mod.model_se({"p_z": 0.5, "x_all": 0.2, "F_pop_se": 0.01}, "x_all", 20_000))
