import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-4000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    assert m["exp38_crosscheck"]["max_abs_diff"] < 1e-9           # same circuits as experiment 38 at 21 qubits
    rows = m["table"]
    assert {r["arm"] for r in rows} == {"raw", "zne"}
    stab = [r for r in rows if r["obs"] == "stab" and r["theta"] > 1.5]
    assert stab and all(r["referee"] in (1.0, -1.0) and r["referee_class"] == "clifford" for r in stab)
    raw = next(r for r in stab if r["arm"] == "raw")
    zne = next(r for r in stab if r["arm"] == "zne")
    assert abs(zne["bias"]) < abs(raw["bias"])                       # mitigation reduces the bias ...
    assert zne["se_4000"] > raw["se_4000"]                           # ... at a variance cost
    for f in ("table.csv", "pareto_bias_vs_cost.png", "cost_to_target.png"):
        assert (tmp_path / f).exists()


def test_hardware_dry_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez",
                        "--arm", "zne", "--lattices", "21", "--steps", "5", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-4000:]
    rec = json.loads((tmp_path / "exp48-mitigation_dry_run.json").read_text())
    assert rec["mode"] == "estimator" and rec["resilience"] == 2 and rec["zne_factors"] == [1.0, 3.0, 5.0]
    assert [it["label"] for it in rec["items"]] == ["heavyhex21_th0.80_k05-zne", "heavyhex21_th1.57_k05-zne"]
    for it in rec["items"]:
        assert it["swaps"] == 0 and len(it["physical_qubits"]) == 21 and it["n_2q"] == 5 * 22
        assert len(it["observables"]) == 21 + 1 + 1 and all(len(o) == 156 for o in it["observables"])
    assert abs(rec["estimated_qpu_s"] - 2 * 3 * 1.4) < 1e-9
