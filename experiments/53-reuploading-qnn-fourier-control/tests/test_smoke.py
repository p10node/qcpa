import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert k in res
    m = res["metrics"]
    assert m["kernel_validation_max_abs_diff"] < 1e-10
    assert m["spectrum"]["never_above_bound"]
    assert all(s["optimisation_gap"]["mean"] >= -1e-12 for s in m["tasks"].values())
    for f in ("spectrum_reach.png", "tasks.png", "gradient_variance.png", "shots.png", "learning_curve.png", "run.log"):
        assert (tmp_path / f).exists()
