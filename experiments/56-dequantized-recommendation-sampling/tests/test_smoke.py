import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "results.json").read_text())
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert key in res
    m = res["metrics"]
    for f in ("error_vs_r.png", "walltime_vs_users.png", "precision_by_family.png", "ip_samples.png", "run.log"):
        assert (tmp_path / f).exists()
    lr = m["main"]["lowrank"]["arms"]
    # sanity: the exact SVD beats random items, and Tang's subspace is never better than Eckart-Young
    assert lr["exact_svd"]["prec"]["mean"] > lr["random"]["prec"]["mean"]
    assert lr["tang"]["excess"]["mean"] >= -1e-9 and lr["rsvd"]["excess"]["mean"] >= -1e-9
    assert m["main"]["illcond"]["spectrum"]["fro_over_sigma_k"] > m["main"]["lowrank"]["spectrum"]["fro_over_sigma_k"]
