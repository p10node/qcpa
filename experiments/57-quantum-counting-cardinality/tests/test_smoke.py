import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--seed", "0", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "results.json").read_text())        # standard JSON (no NaN)
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert key in payload
    for png in ("error_vs_queries.png", "median_vs_rms.png", "crossover.png", "qpe_bias.png", "hll.png", "gate_costs.png"):
        assert (tmp_path / png).exists()
    assert (tmp_path / "run.log").exists()
    m = payload["metrics"]
    v = m["verification"]
    assert v["oracle_marks"]["mismatched_rows"] == 0
    assert all(row["tv"] < 1e-9 for row in v["qpe_vs_closed_form"])
    pooled = m["slopes_pooled"]["n8"]
    assert pooled["qpe5"]["median"]["slope"] < -0.8
    assert pooled["mlae"]["median"]["slope"] < -0.8
    assert -0.6 < pooled["samp_wr"]["median"]["slope"] < -0.4
    assert m["qpe_bias"]["min_bhmt_coverage"] >= m["qpe_bias"]["bhmt_guarantee"] - 1e-9
    assert m["costs"]["qpe_check"]["match"]
