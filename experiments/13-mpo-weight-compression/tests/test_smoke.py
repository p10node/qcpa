import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    out = json.loads((tmp_path / "results.json").read_text())
    assert out["metrics"]["baseline"]["small"]["acc_mean"] > 0.9
    for f in ("accuracy_vs_compression.png", "ablation_heatmap.png", "healing_vs_chi.png"):
        assert (tmp_path / f).exists()
    # healing must recover accuracy for at least one bond dimension, and the random-MPO
    # control must stay at chance level (the SVD structure, not the tensor shape, matters)
    curve = out["metrics"]["curve"]
    assert any(v["acc_healed_mean"] > v["acc_mean"] for v in curve["mpo"].values())
    assert all(v["acc_mean"] < 0.5 for v in curve["random_mpo"].values())
