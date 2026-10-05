import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) >= 3, pngs
