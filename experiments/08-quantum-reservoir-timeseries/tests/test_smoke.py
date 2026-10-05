import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in payload
    m = payload["metrics"]
    assert m["latency_forecast"]["qrc_n4_B_reset"]["h1"]["nrmse_test"] > 0
    assert m["memory_capacity"]["qrc_n4_B_reset"]["mc"] > 0
    assert payload["backend_crosscheck"]["max_abs_rho_diff"] < 1e-9
    for png in ("forecast_anomaly.png", "nrmse_vs_nqubits.png", "memory_capacity.png"):
        assert (tmp_path / png).exists()
