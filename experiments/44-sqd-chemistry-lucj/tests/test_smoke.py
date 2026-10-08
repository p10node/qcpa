import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--shots", "4000", "--traj", "1",
                        "--n-boot", "1", "--out", str(out)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads((out / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in R
    s = R["metrics"]["systems"]["10o_eq"]
    assert s["circuit_r1"]["swaps"] == 0 and s["circuit_r1"]["n_2q_isa"] > 0
    assert abs(s["referees"]["E_FCI"] - (-108.9775270)) < 1e-6
    for arm in ("lucj_ideal", "device_model", "fake_fez_aer", "cisd", "uniform", "fci_oracle"):
        assert arm in s["arms"]
        for v in s["arms"][arm]["per_K"].values():
            if v.get("energy") is not None:
                assert v["energy"] >= s["referees"]["E_FCI"] - 1e-9
