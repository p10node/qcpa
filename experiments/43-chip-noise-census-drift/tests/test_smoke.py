"""Smoke test: the hardware script end to end on fake:fez with a small census (dry run, local twin rehearsal through
the qcore.hwjob harness), then the aggregation of the resulting record."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMALL = ["--rb-lengths", "1", "8", "--rb-seqs", "1", "--mirror-depths", "1", "3", "--mirror-all-depths",
         "--readout-random", "1", "--taus-us", "5", "40", "--no-witness", "--n-boot", "20"]


def run(args, tmp):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez",
                        "--out", str(tmp), *SMALL, *args], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def test_hardware_script_dry_run_and_rehearsal(tmp_path):
    out = run([], tmp_path)
    assert "perfect" in out and "ROUTED" not in out
    dry = json.loads((tmp_path / "exp43-noise-census_dry_run.json").read_text())
    assert dry["shots"] == 1000 and dry["opt_level"] == 1
    assert all(it["swaps"] == 0 for it in dry["items"])
    run(["--submit", "--shots", "60", "--tag", "smoke"], tmp_path)
    rec = json.loads((tmp_path / "exp43-noise-census_fake_fez_local.json").read_text())
    h = rec["metrics"]["headline"]
    assert rec["args"]["tag"] == "smoke" and rec["metrics"]["layout_trivial"]
    assert 0 < h["readout_median_e10"] < 0.1 and h["mirror_median_edge_error_per_layer"] > 0
    from noise_census.aggregate import aggregate
    s = aggregate(tmp_path, tmp_path / "agg", figures=False, n_boot=20)
    assert s["n_records"] == 1 and s["series"] == {"rehearsal": ["smoke"]}
