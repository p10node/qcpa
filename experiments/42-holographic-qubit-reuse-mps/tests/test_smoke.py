"""Smoke: run.py end to end at toy scale (build on fake:fez, dry run, rehearsal, analysis, figures) and the hardware
script's dry run (no key, no job)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_py_smoke(tmp_path):
    sys.path.insert(0, str(ROOT))
    import run
    run.main(["--smoke", "--out", str(tmp_path)])
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    assert all(r["swaps"] == 0 for r in m["rehearsal"]["dry_run"])
    assert all(v["brute_force_tvd"] < 1e-12 for v in m["exact"]["families"].values())
    an = m["rehearsal"]["analysis"]
    assert set(an["per_circuit"]) == {"holo_ghz_z_L012", "holo_xi5_z_L012", "holo_tfim4_L012", "unit_xi5_z_L012"}
    assert an["noise_fit"]["chi2_joint"]["success"]
    assert (tmp_path / "z_drift.png").exists() and (tmp_path / "families.csv").exists()


def test_hardware_script_dry_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez",
                        "--L", "10", "30", "--families", "ghz_x", "tfim4", "--unitary-L", "10", "--out", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "exp42-holographic-mps_dry_run.json").read_text())
    items = {it["label"]: it for it in rec["items"]}
    assert set(items) == {"holo_ghz_x_L010", "holo_ghz_x_L030", "holo_tfim4_L010", "holo_tfim4_L030", "unit_xi5_z_L010"}
    assert all(it["swaps"] == 0 for it in items.values())
    h = items["holo_tfim4_L030"]
    star = h["meta"]["star"]
    assert sorted(h["physical_qubits"]) == sorted([star["p"]] + star["bonds"])
    assert h["ops"]["measure"] == 30 and h["ops"]["reset"] == 29 and h["n_2q"] == 4 * 30
    assert sorted(items["holo_ghz_x_L010"]["physical_qubits"]) == sorted([star["p"], star["bonds"][0]])
    assert items["unit_xi5_z_L010"]["n_2q"] == 20 and len(items["unit_xi5_z_L010"]["physical_qubits"]) == 11
    assert abs(rec["estimated_qpu_s"] - 1.4 * 5 * 4000 / 4000 * 0.5) < 1e-9
