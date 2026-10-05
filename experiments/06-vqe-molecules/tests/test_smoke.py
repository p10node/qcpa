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
    assert (tmp_path / "dissociation.png").exists()
    assert (tmp_path / "error_vs_bond.png").exists()
    assert (tmp_path / "barren_plateau.png").exists()
    # UCCSD must stay chemically accurate on H2 at every sampled geometry
    for row in payload["curves"]["H2"]:
        assert abs(row["methods"]["UCCSD"]["error_mHa"]) < 1.6
    assert payload["metrics"]["barren_plateau"]
    assert payload["metrics"]["shot_noise_h2_equilibrium"]
