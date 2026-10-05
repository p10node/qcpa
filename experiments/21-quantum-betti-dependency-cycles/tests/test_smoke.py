import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "results.json").read_text())
    s = payload["metrics"]["summary"]
    assert s["validation_all_correct"] and s["euler_all_ok"]
    assert payload["metrics"]["consistency"]["max_abs_diff"] < 1e-10
    assert payload["metrics"]["full_register_check"]["max_abs_diff_full_vs_block"] < 1e-10
    for name in ("beta1_error_vs_samples.png", "spectral_gap_and_ancillas.png",
                 "dependency_graph_gallery.png"):
        assert (tmp_path / name).exists()
