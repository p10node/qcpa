import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr

    results_path = tmp_path / "results.json"
    assert results_path.exists()
    payload = json.loads(results_path.read_text())
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert key in payload

    for png in ("ler_vs_p.png", "learning_curve.png", "time_per_sample.png"):
        assert (tmp_path / png).exists(), f"missing figure {png}"

    npz_files = list(tmp_path.glob("dataset_d*_p*.npz"))
    assert len(npz_files) > 0, "no dataset .npz files were written"
