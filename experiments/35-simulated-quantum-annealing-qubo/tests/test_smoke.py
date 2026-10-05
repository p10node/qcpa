import json, subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in res
    fams = res["metrics"]["families"]
    assert set(fams) == {"assignment", "setcover", "ordering", "maxcut"}
    assert all(not f["samplers"][s]["energy_below_opt_any"] for f in fams.values() for s in f["samplers"])
    for png in ("ratio_after_repair.png", "p_feasible_raw.png", "sqa_sensitivity.png", "energy_ratio.png"):
        assert (tmp_path / png).exists()
