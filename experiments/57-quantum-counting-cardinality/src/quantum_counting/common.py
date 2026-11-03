"""Shared helpers for run.py: arg parsing, result writing (NaN-safe JSON) and a tee logger.
Copied from experiments/_template (experiments stay independent)."""
from __future__ import annotations
import argparse, json, math, platform, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--backend", default=None, help="qcore backend name (default: best available)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="small sizes, < 2 min")
    p.add_argument("--out", default="results")
    if extra:
        extra(p)
    return p.parse_args()


def clean(obj):
    """Recursively convert numpy scalars/arrays and replace NaN/inf by None (standard JSON)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_results(out_dir: str | Path, config: dict, metrics: dict, backend: str, seed: int, t0: float,
                  extra: dict | None = None):
    import qcore
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "backend": backend, "qcore_version": qcore.__version__,
        "platform": platform.platform(), "python": platform.python_version(),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "config": config, "metrics": metrics, **(extra or {}),
    }
    payload = clean(payload)
    (out / "results.json").write_text(json.dumps(payload, indent=1, allow_nan=False))
    return payload


class Log:
    """print + keep every line for results/run.log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lines: list[str] = []
        self.t0 = time.perf_counter()

    def __call__(self, *parts) -> None:
        s = " ".join(str(p) for p in parts)
        print(s, flush=True)
        self.lines.append(s)

    def stamp(self, msg: str) -> None:
        self(f"[{time.perf_counter() - self.t0:7.1f} s] {msg}")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n")
