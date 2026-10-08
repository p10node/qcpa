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
    for fk in ("xxz_d1", "tfim_h1_z"):
        res = m["families"][fk]["12"]
        assert res["referee"]["method"].startswith("ED")
        for arm in ("gs_exact", "trotter_noiseless", "uniform_sector", "noise_model"):
            fp = res["arms"][arm]["full_pool"]
            assert fp["err"] >= -1e-8                                # variational: never below E0
        assert res["classical"]["cipsi"]["err"][-1] >= -1e-8
    assert m["families"]["xxz_d1"]["12"]["arms"]["noise_model"]["quality"]["in_sector"] < 1.0
    for f in ("energy_vs_size.png", "sample_quality.png", "dt_sweep.png", "d_dependence.png", "summary.csv"):
        assert (tmp_path / f).exists()
