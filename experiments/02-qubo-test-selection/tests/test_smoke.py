import subprocess
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "objective_ratio_vs_n.png").exists()
    assert (tmp_path / "flakiness_ablation.png").exists()
