import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
    payload = json.loads((tmp_path / "results.json").read_text())
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert key in payload
    for fig in payload["config"]["figures"]:
        assert (tmp_path / fig).exists()
    assert len(payload["config"]["figures"]) >= 2
    m = payload["metrics"]
    assert m["all_solvers_agree"] is True
    assert m["max_abs_theory_deviation_overall"] < 1e-9
    assert payload["instances"], "no per-instance rows recorded"
    assert all(r["classical"]["M"] >= 1 for r in payload["instances"])
