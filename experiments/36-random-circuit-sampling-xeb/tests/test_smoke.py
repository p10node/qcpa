import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    assert m["crossover"]["tn_vs_sv_max_rel_err"] < 1e-8
    assert m["density_validation"]["p1_zero_max_abs_dp"] < 1e-10
    for f in ("crossover_heatmap.png", "xeb_vs_noise.png", "mps_chi_vs_depth.png", "density_validation.png"):
        assert (tmp_path / f).exists()
