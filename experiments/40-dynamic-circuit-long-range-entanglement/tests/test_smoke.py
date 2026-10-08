"""Smoke tests: run.py end to end at toy scale, and the hardware script's dry run on fake:fez (no key, no job)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_py_smoke(tmp_path):
    sys.path.insert(0, str(ROOT))
    import run
    res = run.main(["--smoke", "--out", str(tmp_path)])
    data = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics"):
        assert k in data
    m = data["metrics"]
    assert m["exact"]["all_ok"]
    assert all(r["swaps"] == 0 for r in m["dry_run"])
    for lab, v in m["exact"]["noiseless_sampled"].items():           # noiseless: every bound is exactly 1
        assert v["F_TG"] == 1.0 and v["F_pop"] == 1.0, lab
    p = m["predictions"]
    assert p["unitary_n8"]["all"]["raw"]["F_pop"] > p["dynamic_n8"]["all"]["raw"]["F_pop"]   # idle cost of mid-circuit readout
    assert (tmp_path / "fidelity_vs_n.png").exists() and res["metrics"]["qpu_seconds_estimate"] > 0


def test_hardware_script_dry_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez",
                        "--sizes", "8", "16", "--path-budget", "2000", "--out", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "exp40-dynamic-ghz_dry_run.json").read_text())
    labels = [it["label"] for it in rec["items"]]
    assert len(labels) == 12 and all(it["swaps"] == 0 for it in rec["items"])
    dyn = next(it for it in rec["items"] if it["label"].startswith("dynamic_n016_Z@"))
    assert dyn["ops"].get("if_else") == 7 and dyn["ops"].get("reset") == 7 and dyn["meta"]["cost_factor"] == 1.25
    # the circuits sit on the window chosen at build time (the trivial layout is kept; only touched qubits reported)
    assert sorted(dyn["physical_qubits"]) == sorted(dyn["meta"]["window"])
