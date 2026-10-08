import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_quick_smoke(tmp_path):
    """run.py --quick end to end (reduced shots / context), results.json has the contract keys and sane numbers."""
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--shots", "400", "--n-boot", "4",
                        "--context-reals", "3", "--no-figures", "--out", str(out)], capture_output=True, text=True,
                       timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in res
    m = res["metrics"]
    assert all(row["swaps"] == 0 for row in m["dry_run"]["rows"])
    ideal = m["controls"]["ideal_sampler"]
    assert all(c["det_acc"] in (None, 1.0) and c["mid_inc"] in (None, 0.0) and c["p_consistent"] == 1.0 for c in ideal)
    unif = [c["det_acc"] for c in m["controls"]["uniform_sampler"] if c["det_acc"] is not None]
    assert all(0.4 < a < 0.6 for a in unif)
    reh = [r_["det_final"]["accuracy"] for r_ in m["rehearsal"]["per_circuit"] if r_["det_final"]]
    assert all(0.8 < a < 1.0 for a in reh)
