import subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_quick_run(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "run.py"), "--quick", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
    for f in ("error_vs_step.png", "divergence_vs_step.png", "vqls_convergence.png",
              "residual_vs_terms.png"):
        assert (tmp_path / f).exists(), f
