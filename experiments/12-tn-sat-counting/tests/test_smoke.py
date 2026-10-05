import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
    for fig in ("time_vs_features.png", "width_flops_vs_ctc.png",
                "width_flops_vs_ctc_extended.png", "feature_probabilities.png"):
        assert (tmp_path / fig).exists(), fig
