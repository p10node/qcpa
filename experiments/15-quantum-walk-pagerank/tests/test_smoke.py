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
    assert payload["metrics"]["checks"]["iq_sum_max_abs_dev_from_1"] < 1e-10
    assert payload["metrics"]["checks"]["sparse_vs_dense_a1_max_abs_diff"] < 1e-10
    for png in ("scatter_les_mis.png", "kendall_hub_vs_n.png", "time_vs_n.png"):
        assert (tmp_path / png).exists()
