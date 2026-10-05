"""Shared helpers for run.py: arg parsing + result writing. Copied from the
experiments/01-qaoa-maxcut-scaling pattern and adapted: no qcore backend selection
here (this experiment calls quimb/cotengra directly, see README Method), so there is
no `--backend` flag. Kept independent per the experiment contract (copy, don't share)."""
from __future__ import annotations
import argparse, json, platform, time
from datetime import datetime, timezone
from pathlib import Path


def parse_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small sizes, < 2 min")
    p.add_argument("--out", default="results")
    p.add_argument("--opt-time", type=float, default=5.0, help="cotengra hyper-optimizer time budget per contraction path search (s)")
    if extra:
        extra(p)
    return p.parse_args()


def write_results(out_dir: str | Path, config: dict, metrics: dict, seed: int, t0: float, extra: dict | None = None):
    import qcore
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "backend": "quimb+cotengra (direct; no qcore Circuit/Backend involved, see README Method)",
        "qcore_version": qcore.__version__,
        "platform": platform.platform(), "python": platform.python_version(),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "config": config, "metrics": metrics, **(extra or {}),
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps({"wall_clock_s": payload["wall_clock_s"]}, indent=2))
    return payload
