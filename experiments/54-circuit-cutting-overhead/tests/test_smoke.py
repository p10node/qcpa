import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert k in d
    m = d["metrics"]
    assert m["headline"]["max_decomposition_err"] < 1e-10
    for rec in m["qpd"]["rzz"].values():
        assert rec["choi_max_abs_err"] < 1e-12
    for p in m["chain"]["points"].values():                       # Z strings: per-shot variance = Γ² − ⟨O⟩²
        zz = p["obs"][p["obs_names"][3]]
        assert abs(zz["cut"]["var_per_draw"] / zz["var_theory"] - 1) < 0.1
    for f in ("variance_vs_k.png", "shots_vs_k.png", "bias_and_controls.png", "allocation.png", "wallclock.png", "run.log"):
        assert (tmp_path / f).exists()
