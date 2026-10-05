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
    for key in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert key in payload
    for png in ("ler_vs_p_surface.png", "ler_vs_p_repetition.png", "ler_vs_p_bb.png", "time_per_shot.png",
                "threshold_crossing.png", "gap_to_ilp.png"):
        assert (tmp_path / png).exists(), png
    assert (tmp_path / "ler_table.csv").exists()
    m = payload["metrics"]
    for p, pt in m["surface"]["d=3"].items():
        dec = pt["decoders"]
        assert dec["mwpm"]["ler"] < dec["none"]["ler"] and dec["mwpm_corr"]["ler"] < dec["none"]["ler"]
        assert dec["bposd_cs"]["ler"] < dec["none"]["ler"]
        assert 0.4 < dec["random"]["ler"] < 0.6          # a random consistent correction is a coin flip
        assert pt["gap_to_ilp"]["bposd_cs"]["frac_weight_below_optimum"] == 0.0
    for pt in m["bb"]["[[72,12,6]]"].values():
        assert "at most two ones per column" in pt["problem"]["mwpm"]
