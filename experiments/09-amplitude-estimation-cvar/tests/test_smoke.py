import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--seed", "0",
                        "--out", str(tmp_path)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "results.json").read_text())   # must be standard JSON (no NaN)
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert key in payload
    for png in ("query_scaling.png", "bias_vs_amplitude.png", "var_cvar.png"):
        assert (tmp_path / png).exists()
    assert (tmp_path / "query_scaling.csv").exists()
    slopes = payload["metrics"]["slopes"]
    assert slopes["monte_carlo"] < -0.3          # Monte Carlo must look like 1/sqrt(N)
    assert slopes["iqae"] < slopes["monte_carlo"]  # QAE must be steeper than Monte Carlo
    assert slopes["mlae"] < slopes["monte_carlo"]
    for row in payload["metrics"]["risk_summary"]:
        assert row["var_index_correct"]          # bisection finds the exact VaR bin
