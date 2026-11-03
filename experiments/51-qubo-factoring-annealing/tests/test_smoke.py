import json, subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "results.json").read_text())
    for k in ("seed", "backend", "qcore_version", "timestamp", "config", "metrics", "wall_clock_s"):
        assert k in res
    m = res["metrics"]
    assert m["per_n"] and m["named"] and m["encoding_summary"]
    assert all(v["planted_energy_zero"] and v["planted_decodes"] for e in m["encoding_summary"].values()
               for k, v in e.items() if isinstance(v, dict))
    au = m["audit_summary"]
    assert au["pooled"]["all_ground_are_factors"] and au["pooled"]["n_audited"] > 0
    assert all(d.get("all_ground_are_factors", True) for n, a in au.items() if n != "pooled" for d in a.values())
    for png in ("encoding_scaling.png", "p_success_vs_bits.png", "tts_scaling.png", "landscape.png"):
        assert (tmp_path / png).exists()
    assert (tmp_path / "run.log").exists()
