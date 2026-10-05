import json, subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    assert d["metrics"]["density_crosscheck"]["max_abs_diff"] < 1e-12
    for f in ("p_opt_vs_noise.png", "ratio_zne_vs_noise.png", "purity_vs_noise.png", "p_opt_mitigation.png", "run.log"):
        assert (tmp_path / f).exists()
