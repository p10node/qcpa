import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path), "--n-traj", "8"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    sl = m["trotter"]["per_n"]["8"]["slopes"]
    assert sl["2"]["z"] > sl["1"]["z"]                       # second order converges faster than first
    ki = m["kicked_ising"]
    for th, rec in ki["per_theta"].items():
        assert rec["mps"]["64"]["F"][str(ki["steps"])] > 0.999   # chi = 64 is exact on the 12-qubit patch (2^6)
        assert rec["spd"]["0.1"]["status"] in ("ok", "max_terms", "time_limit")
    assert m["noise"]["grid"]["0"][str(m["noise"]["k_list"][-1])]["err_raw"] < m["noise"]["grid"]["0"][str(m["noise"]["k_list"][0])]["err_raw"]
    for f in ("trotter_error.png", "entanglement_growth.png", "classical_cost_vs_theta.png", "noise_vs_trotter.png", "utility_plot.png"):
        assert (tmp_path / f).exists()
