import json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    payload = json.loads((tmp_path / "results.json").read_text())
    for key in ("seed", "backend", "qcore_version", "config", "metrics"):
        assert key in payload
    assert payload["backend"] == "stim"
    for png in ("gallery_1d.png", "heightmaps_2d.png", "correlations.png", "time_vs_n.png"):
        assert (tmp_path / png).exists()
    m = payload["metrics"]["summary_at_reference"]
    assert {"cz_h", "cx_s", "swap", "rand_clifford", "rule30", "rule110", "rule90",
            "perlin", "uniform"} <= set(m)
    assert abs(m["uniform"]["mean_marginal_entropy"] - 1.0) < 0.02
