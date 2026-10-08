"""Experiment 38's 21-qubit patch numbers (read-only): the laptop utility comparison
(`results/results.json["metrics"]["utility"]`) and the hardware runs of its §5.8 (`results/hardware/ibm_*.json`).
This experiment extends that patch to the whole chip; these are the numbers it is compared with."""
from __future__ import annotations

import json
from pathlib import Path

EXP38 = "38-ising-dynamics-trotter-utility"


def exp38_root(here: Path) -> Path:
    return here.resolve().parent / EXP38


def exp38_baseline(exp39_root: Path) -> dict | None:
    root = exp38_root(exp39_root)
    path = root / "results" / "results.json"
    if not path.exists():
        return None
    R = json.loads(path.read_text())
    ut = R["metrics"]["utility"]
    out = {"source": f"experiments/{EXP38}/results/results.json (metrics.utility) and results/hardware/ibm_*.json",
           "lattice": ut.get("lattice"), "n": ut.get("n"), "laptop": {}, "hardware": []}
    for th, rec in ut["per_theta"].items():
        row = {"exact": rec.get("exact"), "mps_err_z_bulk": rec.get("mps_err"), "spd_err_z_bulk": rec.get("spd_err"),
               "noisy_sim": {p: {s: {k: v.get(k) for k in ("z_bulk", "m", "se_z_bulk", "se_m", "err_z_bulk", "err_m")}
                                 for s, v in d.items()} for p, d in (rec.get("noisy") or {}).items()},
               "zne_sim": rec.get("zne")}
        out["laptop"][th] = row
    for f in sorted((root / "results" / "hardware").glob("ibm_ibm_*.json")):
        try:
            H = json.loads(f.read_text())
        except Exception:
            continue
        rows = []
        for r in H.get("rows", []):
            d, e = r["device"], r["exact"]
            rows.append({"theta": r["theta"], "steps": r["steps"], "scale": r["scale"], "n_2q": r.get("n_2q"),
                         "z_bulk": d["z_bulk"], "se_z_bulk": d["se_z_bulk"], "m": d["m"], "exact_z_bulk": e["z_bulk"],
                         "exact_m": e["m"], "err_z_bulk": abs(d["z_bulk"] - e["z_bulk"]),
                         "m_retention": d["m"] / e["m"] if e["m"] else None})
        out["hardware"].append({"file": f.name, "backend": H.get("backend"), "job_id": H.get("job_id"),
                                "dd": H.get("dynamical_decoupling"), "calibration": H.get("calibration"),
                                "rows": rows, "zne": H.get("zne")})
    return out
