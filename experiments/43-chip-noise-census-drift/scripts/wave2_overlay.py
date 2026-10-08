"""Overlay one census day on the qubits of the other hardware jobs of the same day (wave 2, experiments 39–49).

For every `ibm_*` job of experiments 39–49 (final record, or the pending record if not yet collected) submitted on the
census day, this takes the physical qubits its circuits used and reads, from the census record of that day, on those
qubits only: RB error per Clifford / calibration n̄·e_sx, CZ-layer mirror error / calibration (census edges with both
ends in the set), the same two against the fake twin's pseudo-day (`fake_<device>_local` record), apparent T2* /
calibration T2, the spectator excess, and the census's bad-readout qubits in the set. Medians with bootstrap 95 % CIs
over qubits or edges (500 replicas, seed 0, `stats.median_ratio_boot` / `median_boot`). Read-only on the other folders.

    uv run python scripts/wave2_overlay.py [--census results/hardware/exp43-noise-census_ibm_fez_<JOB>.json]
                                           [--out results/wave2_overlay.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from noise_census.stats import median_boot, median_ratio_boot, nan_to_none

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent
WAVE2 = [f"{k}-" for k in range(39, 50) if k != 43]


def arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def jobs_of_day(backend: str, day: str) -> list[dict]:
    """Final records (or pending ones if not collected) of experiments 39–49 on `backend`, submitted on `day` (UTC)."""
    out = {}
    for d in sorted(p for p in EXPERIMENTS.iterdir() if p.is_dir() and any(p.name.startswith(w) for w in WAVE2)):
        for p in sorted((d / "results" / "hardware").rglob("*.json")):
            if "_pending_" not in p.name and f"_{backend}_" not in p.name:
                continue
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            jid = r.get("job_id")
            if not jid or r.get("backend") != backend or r.get("fake") or not r.get("items"):
                continue
            pending = "_pending_" in p.name
            status = "failed (not run)" if "failed" in p.parts else "pending" if pending else "collected"
            if jid in out and out[jid]["status"] == "collected":
                continue
            ts = r.get("timestamp", "")
            if pending and not ts.startswith(day):
                continue
            qs = sorted({q for it in r["items"] for q in (it.get("physical_qubits") or [])})
            out[jid] = {"experiment": d.name, "job_id": jid, "status": status, "file": str(p.relative_to(EXPERIMENTS)),
                        "submitted_or_collected": ts, "quantum_seconds": r.get("quantum_seconds"),
                        "shots": r.get("shots"), "mode": r.get("mode"), "qubits": qs,
                        "calibration_last_update": (r.get("calibration") or {}).get("last_update")}
    # pending records carry the submission time and calibration; prefer them for those two fields
    for d in sorted(p for p in EXPERIMENTS.iterdir() if p.is_dir() and any(p.name.startswith(w) for w in WAVE2)):
        for p in (d / "results" / "hardware").rglob("*_pending_*.json"):
            r = json.loads(p.read_text())
            if r.get("job_id") in out:
                out[r["job_id"]]["submitted"] = r.get("timestamp")
                out[r["job_id"]]["calibration_at_submission"] = (r.get("calibration") or {}).get("last_update")
                out[r["job_id"]]["estimated_qpu_s"] = r.get("estimated_qpu_s")
    return sorted((j for j in out.values() if (j.get("submitted") or "").startswith(day)), key=lambda j: j["submitted"])


def overlay(census: dict, twin: dict | None, qubits: list[int]) -> dict:
    m = census["metrics"]
    Q = m["qubits"]
    sel = np.array([q in set(qubits) for q in Q])
    E = [tuple(e) for e in m["edges"]]
    esel = np.array([u in set(qubits) and v in set(qubits) for u, v in E])
    rb, mir, idle, ro = m["rb"], m["mirror"], m["idle"], m["readout"]
    res = {"n_qubits": int(sel.sum()), "n_edges": int(esel.sum())}
    epc, epc_cal = arr(rb["epc"]), arr(rb["epc_calibration"])
    res["rb_over_calibration"] = median_ratio_boot(epc[sel], epc_cal[sel])
    el, el_cal = arr(mir["edge_error_per_layer"]), arr(mir["edge_error_per_layer_calibration"])
    res["mirror_over_calibration"] = median_ratio_boot(el[esel], el_cal[esel])
    res["mirror_median_edge_error"] = median_boot(el[esel])
    t2, t2_cal = arr(idle["t2"]["T2star_apparent_us"]), arr(m["calibration"]["t2_us"])
    res["t2star_over_calibration_t2"] = median_ratio_boot(t2[sel], t2_cal[sel])
    res["spectator_excess"] = median_boot(arr(mir["spectator_excess_over_rb"])[sel])
    res["bad_readout_qubits"] = [q for q in ro["bad_qubits_2x_median"] if q in set(qubits)]
    res["broken_qubits"] = [b["qubit"] for b in m.get("calibration_broken_qubits", []) if b["qubit"] in set(qubits)]
    if twin is not None:
        mt = twin["metrics"]
        pt = {q: j for j, q in enumerate(mt["qubits"])}
        et = {tuple(e): j for j, e in enumerate(mt["edges"])}
        epc_t = arr(mt["rb"]["epc"])
        a = np.array([epc[j] for j, q in enumerate(Q) if sel[j] and q in pt])
        b = np.array([epc_t[pt[q]] for j, q in enumerate(Q) if sel[j] and q in pt])
        res["rb_device_over_twin"] = median_ratio_boot(a, b)
        el_t = arr(mt["mirror"]["edge_error_per_layer"])
        a = np.array([el[i] for i, e in enumerate(E) if esel[i] and e in et])
        b = np.array([el_t[et[e]] for i, e in enumerate(E) if esel[i] and e in et])
        res["mirror_device_over_twin"] = median_ratio_boot(a, b)
    return res


def fmt(r: dict | None, digits: int = 2) -> str:
    if not r:
        return "–"
    v = r.get("median")
    lo, hi = r["ci"]
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--census", default=None, help="census record of the day (default: the latest ibm_* record)")
    ap.add_argument("--out", default=str(ROOT / "results" / "wave2_overlay.json"))
    args = ap.parse_args(argv)
    hw = ROOT / "results" / "hardware"
    path = Path(args.census) if args.census else sorted(
        (p for p in hw.glob("exp43-noise-census_ibm_*.json") if "_pending_" not in p.name),
        key=lambda p: json.loads(p.read_text())["metrics"]["tag"])[-1]
    census = json.loads(path.read_text())
    day, backend = census["metrics"]["tag"], census["backend"]
    tw_path = hw / f"exp43-noise-census_fake_{backend.replace('ibm_', '')}_local.json"
    twin = json.loads(tw_path.read_text()) if tw_path.exists() else None
    rows = []
    allq = census["metrics"]["qubits"]
    pend = hw / f"exp43-noise-census_pending_{census['job_id']}.json"
    sub = json.loads(pend.read_text()).get("timestamp") if pend.exists() else None
    me = {"experiment": "43 (whole chip)", "job_id": census["job_id"], "status": "collected", "file": path.name,
          "submitted": sub, "calibration_at_submission": census["metrics"]["calibration"].get("last_update"),
          "quantum_seconds": census.get("quantum_seconds"), "qubits": allq}
    for j in [me] + jobs_of_day(backend, day):
        rows.append({**{k: v for k, v in j.items() if k != "qubits"}, "physical_qubits": j["qubits"],
                     **overlay(census, twin, j["qubits"])})
    out = nan_to_none({"census_record": path.name, "census_day": day, "backend": backend,
                       "twin_record": tw_path.name if twin else None, "rows": rows})
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"census {path.name} ({day}); twin {tw_path.name if twin else None}")
    print("| experiment | job | qubits / edges | RB / cal | CZ layer / cal | RB / twin | CZ layer / twin | T2* / T2 | bad readout |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        st = "" if r.get("status") == "collected" else f" ({r.get('status')})"
        print(f"| {r['experiment']} | {r['job_id']}{st} | {r['n_qubits']} / {r['n_edges']} | "
              f"{fmt(r['rb_over_calibration'])} | {fmt(r['mirror_over_calibration'])} | {fmt(r.get('rb_device_over_twin'))} | "
              f"{fmt(r.get('mirror_device_over_twin'))} | {fmt(r['t2star_over_calibration_t2'])} | "
              f"{len(r['bad_readout_qubits'])}{' + dead ' + str(r['broken_qubits']) if r['broken_qubits'] else ''} |")
    print(f"wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
