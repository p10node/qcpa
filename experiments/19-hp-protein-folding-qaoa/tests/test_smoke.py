import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "results.json").read_text())
    assert set(d) >= {"seed", "backend", "qcore_version", "timestamp", "config", "metrics"}
    assert d["metrics"]["mixer_consistency"]["max_abs_diff"] < 1e-10
    for name in ("p_optimal_vs_depth.png", "landscape_hist.png", "grid_p1_heatmap.png"):
        assert (tmp_path / name).exists()
