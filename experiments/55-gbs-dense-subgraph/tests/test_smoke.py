import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists() and (tmp_path / "run.log").exists()
    assert all((tmp_path / f).exists() for f in ("best_of_S.png", "gain_decomposition.png", "sensitivity.png", "timing.png"))
    rep = subprocess.run([sys.executable, "-m", "gbs_subgraph.report", str(tmp_path / "results.json")],
                         capture_output=True, text=True, timeout=120)
    assert rep.returncode == 0, rep.stderr
    assert "T1" in rep.stdout and "T15" in rep.stdout
