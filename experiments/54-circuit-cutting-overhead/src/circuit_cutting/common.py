"""Shared helpers for run.py: arg parsing + result writing. Copy into each experiment (keep experiments independent)."""
from __future__ import annotations
import argparse, json, platform, time
from datetime import datetime, timezone
from pathlib import Path


def parse_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--backend", default=None, help="qcore backend name (default: best available)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small sizes, < 2 min")
    p.add_argument("--out", default="results")
    if extra:
        extra(p)
    return p.parse_args()


def write_results(out_dir: str | Path, config: dict, metrics: dict, backend: str, seed: int, t0: float, extra: dict | None = None):
    import qcore
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "backend": backend, "qcore_version": qcore.__version__,
        "platform": platform.platform(), "python": platform.python_version(),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "config": config, "metrics": metrics, **(extra or {}),
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps(payload["metrics"].get("headline", {}), indent=2, default=float))
    return payload
