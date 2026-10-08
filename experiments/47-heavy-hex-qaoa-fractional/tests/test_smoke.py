import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_smoke_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    d = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in d
    m = d["metrics"]
    assert m["plan_identical_for_both_compilations"]
    inst = m["instances"]["pmJ0_n020"]
    assert inst["ground"] == inst["bruteforce"]                      # ILP == enumeration
    c = m["circuits"]["pmJ0_n020_p1_opt"]
    assert c["frac"]["isa"]["rzz"] == 20 and c["cz"]["isa"]["cz"] == 40
    assert abs(c["ideal_sample"]["mean"] - c["exact_energy"]) < 5 * c["ideal_sample"]["se"] + 1e-9
    for comp in ("cz", "frac"):
        pr, rh = c[comp]["prediction"], c[comp]["rehearsal"]
        assert 0.3 < pr["retention"] < 1.0                             # noise shrinks |⟨H⟩| but not to zero
        assert abs(rh["z_vs_prediction"]) < 4                          # sampled rehearsal agrees with the light-cone model
    assert m["fractional_vs_cz_prediction"]["rows"][0]["pred_eta"] < 1.0
    for f in ("retention_fractional_vs_cz.png", "ratio_vs_n.png", "circuits.csv"):
        assert (tmp_path / f).exists()
