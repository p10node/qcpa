import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--sublattice", "40", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    assert m["graph"]["n"] == 40
    pred = m["predictions"]
    assert pred and all(set(row["obs"]) == {"z_bulk", "m", "z10", "z17"} for row in pred.values())
    for row in pred.values():
        if abs(row["theta"] - 1.5707963) < 1e-6:
            assert all(o["class"] == "exact" for o in row["obs"].values())
        if row["k"] == 5 and row["scale"] == 1:
            assert row["obs"]["z_bulk"]["class"] == "exact"
    for f in ("zbulk_vs_k.png", "magnetisation_vs_k.png", "referee_ladder.png", "clifford_checks.png", "chip_graph.png", "predictions.csv"):
        assert (tmp_path / f).exists()


def test_hardware_dry_run_fake_fez(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez",
                        "--referee", "none", "--steps", "2", "--thetas", "0.8", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    rec = json.loads((tmp_path / "exp39-kicked-ising-156_dry_run.json").read_text())
    assert [it["swaps"] for it in rec["items"]] == [0, 0]
    g = rec["items"][0]["meta"]["graph"]
    assert g["n"] > 140
    it = rec["items"][0]
    assert it["n_2q"] == 2 * len(g["edges"])                 # one CZ per RZZ(−π/2)
    assert it["depth_2q"] == 6                               # three CZ layers per Floquet step
    assert sorted(it["physical_qubits"]) == sorted(g["phys"])     # trivial layout pinned: the calibrated qubits
    assert rec["opt_level"] == 1


def test_job_rebuilds_graph_from_pending_record(tmp_path):
    """--job must rebuild the circuits on the graph that was submitted, not on today's calibration."""
    import argparse
    import importlib.util
    from kicked_ising_156.device import heavy_hex_patch
    spec = importlib.util.spec_from_file_location("hw39", ROOT / "scripts" / "hardware_run_ibm.py")
    hw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hw)
    cg = heavy_hex_patch(1, 2)
    rec = {"items": [{"meta": {"graph": cg.to_dict()}}]}
    (tmp_path / f"{hw.NAME}_pending_JOB1.json").write_text(json.dumps(rec))
    args = argparse.Namespace(job="JOB1", out=str(tmp_path), graph_json=None, hw_backend=None, exclude_qubits=[])
    g = hw._graph(args)
    assert g.signature() == cg.signature() and g.edges == cg.edges and g.colours == cg.colours


def test_offline_analysis_reproduces_ibm_record():
    """scripts/analyse_ibm_record.py re-runs analysis.analyse_records on the stored counts of the real ibm_fez job and
    must reproduce the record's own metrics exactly, on the submitted graph, with the trivial layout kept."""
    import importlib.util
    import pytest
    job = "db3l144vf2bc73ctclkg"
    if not (ROOT / "results" / "hardware" / f"exp39-kicked-ising-156_ibm_fez_{job}.json").exists():
        pytest.skip("hardware record not present")
    spec = importlib.util.spec_from_file_location("an39", ROOT / "scripts" / "analyse_ibm_record.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    rec, pend, cg = an._load(job, "ibm_fez")
    A = an.analyse(rec, pend, cg, 50, 0)
    I = A["integrity"]
    assert I["reanalysis_max_abs_diff_vs_record_metrics"] == 0.0
    assert I["graph_identical_to_pending"] and I["labels_identical_to_pending"] and I["physical_qubits_equal_graph"]
    assert I["layout_n_moved"] == 0 and I["swaps"] == [0] and I["shots_per_circuit"] == [4000]
    assert I["n_2q_equals_k_x_scale_x_couplers"] and I["depth_2q_equals_3_per_step"]
    assert A["referee_class_counts"] == {"exact": 22, "bounded": 3, "unreferenced": 23}
    for e in A["table"]:
        assert e["ci95"][0] <= e["device"] <= e["ci95"][1]
    assert [round(c["device_mean"], 4) for c in A["clifford_checks"]] == [0.383, 0.189]
