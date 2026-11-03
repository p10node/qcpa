import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--Ns", "15", "--shots", "100", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert k in d
    m = d["metrics"]
    assert m["blocks"]["15"]["all_blocks_equal_permutation_matrix"]
    assert m["order_finding"]["15"]["max_tv_semiclassical_vs_full_m2n"] < 1e-12
    assert all(g["max_abs_gate_vs_theory"] < 1e-10 for g in m["gate_level_full_qft"])
    assert (tmp_path / "run.log").exists() and (tmp_path / "success_vs_width.png").exists()
