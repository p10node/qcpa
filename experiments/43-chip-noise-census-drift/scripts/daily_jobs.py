"""Helper of scripts/qpu_daily.sh (experiment 43): bookkeeping of the daily census jobs in results/hardware/.

    python scripts/daily_jobs.py ready                     # "JOB BACKEND" per submitted job that is DONE and not yet collected
    python scripts/daily_jobs.py list                      # every pending job and its status (needs the key for status)
    python scripts/daily_jobs.py has-today --backend B --tag T   # exit 0 if a job for (B, T) was already submitted/collected
    python scripts/daily_jobs.py budget --need S [--reserve R]   # exit 0 if the instance has ≥ S + R QPU seconds left

Credentials as for every hardware script (QISKIT_IBM_TOKEN, optional QISKIT_IBM_INSTANCE); nothing is written."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "results" / "hardware"
NAME = "exp43-noise-census"


def pending() -> list[dict]:
    out = []
    for p in sorted(HW.glob(f"{NAME}_pending_*.json")):
        d = json.loads(p.read_text())
        jid = d.get("job_id") or p.stem.split("_pending_")[1]
        final = HW / f"{NAME}_{d['backend']}_{jid}.json"
        out.append({"job": jid, "backend": d["backend"], "tag": (d.get("args") or {}).get("tag"),
                    "collected": final.exists() or Path(str(final) + ".gz").exists()})
    return out


def status(jobs: list[dict]) -> None:
    from qcore.hwjob import get_service
    svc = get_service()
    for j in jobs:
        try:
            st = svc.job(j["job"]).status()
            j["status"] = getattr(st, "name", str(st))
        except Exception as e:                               # unknown job / network: leave it for the next run
            j["status"] = f"unknown ({type(e).__name__})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["ready", "list", "has-today", "budget"])
    ap.add_argument("--backend")
    ap.add_argument("--tag")
    ap.add_argument("--need", type=float, default=12.0)
    ap.add_argument("--reserve", type=float, default=60.0)
    a = ap.parse_args()
    if a.cmd in ("ready", "list"):
        jobs = [j for j in pending() if a.cmd == "list" or not j["collected"]]
        if jobs:
            status(jobs)
        for j in jobs:
            if a.cmd == "list":
                print(f"{j['job']}  {j['backend']}  tag {j['tag']}  {'collected' if j['collected'] else j['status']}")
            elif j["status"] == "DONE":
                print(j["job"], j["backend"])
            else:
                print(f"[daily_jobs] {j['job']} ({j['backend']}, {j['tag']}): {j['status']}", file=sys.stderr)
        return 0
    if a.cmd == "has-today":
        for p in HW.glob(f"{NAME}_*.json"):
            if "_dry_run" in p.name:
                continue
            try:
                d = json.loads(p.read_text())
            except ValueError:
                continue
            if d.get("backend") == a.backend and (d.get("args") or {}).get("tag") == a.tag and not d.get("fake"):
                return 0
        return 1
    if a.cmd == "budget":
        from qcore.hwjob import get_service, usage
        u = usage(get_service()) or {}
        left = u.get("usage_remaining_seconds")
        print(f"[daily_jobs] usage remaining {left} s (need {a.need:.0f} s + reserve {a.reserve:.0f} s)", file=sys.stderr)
        return 0 if left is None or float(left) >= a.need + a.reserve else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
