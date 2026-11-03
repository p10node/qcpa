import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "results.json").read_text())
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert key in payload
    m = payload["metrics"]
    assert m["summary"]["overall"]["sabre"]["instances"] > 0
    assert (tmp_path / "run.log").exists() and (tmp_path / "swaps_vs_n.png").exists()
