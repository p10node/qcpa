"""Classical referees and calibration-model predictions for every hardware point (θ_h, k, fold scale).

Referee classes (README §3):
  exact      — θ_h a multiple of π/2: Stim tableau (Gottesman–Knill, any n); or a light cone that fits a statevector
               (≤ `lc_max_qubits`). These certify the device.
  bounded    — no exact referee, but both approximate referees returned a value — sparse Pauli dynamics at its
               smallest completed δ (not collapsed) and the MPS at its largest χ that reached the step — and they agree:
               referee value = SPD, uncertainty = max(|SPD − MPS|, SPD δ-spread) ≤ BAND_MAX (0.05 ≈ 3 shot SEs at 4 000
               shots, the device's own resolution).
  unreferenced — everything else: a referee missing (budget, time limit, SPD collapse to exactly 0) or the two
               disagreeing by more than BAND_MAX. The numbers are still reported; they just cannot check the device.
A folded circuit C(C†C)^m implements the same unitary as C, so it has the same referee.

Predictions ("fake device"): the calibration Pauli model (noise.py) through the noisy SPD at any n and θ, through
Stim (sampled, Clifford points) and, for the shallow non-Clifford points, the full fake-backend Aer noise model on
the light cone (rehearsal.py)."""
from __future__ import annotations

import math
import time

import numpy as np

from .circuits import circuit_layers, is_clifford_angle
from .device import ChipGraph
from .lightcone import cone, cone_size_table, exact_values, mps_values
from .observables import NAMES, stim_exact, supports, z_stabilisers
from .spd import PauliSumW, evolve_layers, evolve_series

BAND_MAX = 0.05
DEFAULTS = {
    "spd_deltas_site": [1e-2, 3e-3, 1e-3, 3e-4],
    "spd_deltas_m": [1e-2, 3e-3],
    "spd_deltas_str": [1e-2, 1e-3],
    "spd_max_terms": 2_000_000,
    "spd_time_limit": 150.0,
    "mps_chis": [32, 128],
    "mps_big_chi_thetas": [0.8],         # the largest χ only for these θ_h (cost)
    "mps_time_limit": 3600.0,
    "lc_max_qubits": 24,
    "ladder_k": 7,
    "noisy_delta_site": 1e-3,
    "noisy_delta_m": 3e-3,
    "noisy_delta_str": 1e-3,
    "lc_mps_chi": 256,                   # light-cone MPS for cones too big for a statevector
    "lc_mps_max_qubits": 64,
    "lc_mps_tol": 0.01,                  # error bound 2√(1−F) below which a light-cone MPS counts as exact
}


def tkey(theta: float) -> str:
    return f"{theta:.4f}"


def _log(msg, log):
    if log:
        print(msg, flush=True)


# ---------------------------------------------------------------------- noiseless referees
def classical_referees(cg: ChipGraph, thetas, ks, cfg: dict | None = None, log: bool = True) -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    ks = sorted(set(int(k) for k in ks))
    sup = supports(cg)
    ladder = list(range(1, int(cfg["ladder_k"]) + 1))
    out = {"config": cfg, "steps": ks, "ladder_steps": ladder,
           "cone_sizes": cone_size_table(cg, sup, sorted(set(ks) | set(ladder))), "per_theta": {}}
    for th in thetas:
        t0 = time.perf_counter()
        rec = {"theta": float(th), "clifford": is_clifford_angle(th)}
        if rec["clifford"]:
            rec["stim"] = {}
            rec["zstab"] = {}
            for k in ks:
                v = stim_exact(cg, th, k)
                rec["stim"][str(k)] = {n: v[n] for n in NAMES}
                rec["zstab"][str(k)] = z_stabilisers(cg, th, k)
            rec["time_s"] = time.perf_counter() - t0
            _log(f"  θ={th:.3f}: Clifford, Stim exact for k={ks} "
                 f"(Z-stabiliser dims {[rec['zstab'][str(k)]['dimension'] for k in ks]}) {rec['time_s']:.1f}s", log)
            out["per_theta"][tkey(th)] = rec
            continue
        # ---- light-cone exact
        lc = {}
        for k in sorted(set(ks) | set(ladder)):
            obs = {"z_bulk": sup["z_bulk"]} if k not in ks else sup
            r = exact_values(cg, th, k, obs, all_sites=(k in ks), max_qubits=cfg["lc_max_qubits"])
            vals = dict(r["values"])
            vals["m"] = r["m"]
            lc[str(k)] = {"values": vals, "cone_sizes": r["cone_sizes"], "site_cone_max": r["site_cone_max"],
                          "n_simulations": r["n_simulations"], "time_s": r["time_s"]}
        rec["lightcone"] = lc
        _log(f"  θ={th:.3f}: light cone exact z_bulk k≤{max([int(k) for k, v in lc.items() if v['values'].get('z_bulk') is not None], default=0)}"
             f", M k≤{max([int(k) for k, v in lc.items() if v['values'].get('m') is not None], default=0)} "
             f"({sum(v['time_s'] for v in lc.values()):.1f}s)", log)
        # ---- sparse Pauli dynamics
        K = max(ks + ladder)
        spd = {}
        jobs = [("z_bulk", [sup["z_bulk"]], None, cfg["spd_deltas_site"]),
                ("z10", [sup["z10"]], None, cfg["spd_deltas_str"]),
                ("z17", [sup["z17"]], None, cfg["spd_deltas_str"]),
                ("m", [[q] for q in range(cg.n)], cg.n, cfg["spd_deltas_m"])]
        for name, sups, norm, deltas in jobs:
            spd[name] = {}
            for d in deltas:
                r = evolve_series(PauliSumW.z_strings(cg.n, sups), cg.colours, th, K, d,
                                  max_terms=cfg["spd_max_terms"], time_limit=cfg["spd_time_limit"])
                if norm:
                    r["values"] = [v / norm for v in r["values"]]
                spd[name][f"{d:g}"] = {k: r[k] for k in ("values", "status", "steps_done", "peak_terms", "collapsed_at_step",
                                                          "total_time_s", "terms")}
                spd[name][f"{d:g}"]["dropped_l2_final"] = r["dropped_l2"][-1] if r["dropped_l2"] else None
                _log(f"  θ={th:.3f}: SPD {name} δ={d:g}: {r['status']}, {r['steps_done']} steps, peak {r['peak_terms']:,} terms, "
                     f"{r['total_time_s']:.1f}s" + (f", collapsed at step {r['collapsed_at_step']}" if r['collapsed_at_step'] else ""), log)
                if r["status"] != "ok":
                    break                                      # smaller δ would be over budget too
        rec["spd"] = spd
        rec["time_s"] = time.perf_counter() - t0
        out["per_theta"][tkey(th)] = rec
    return out


def mps_referees(cg: ChipGraph, thetas, ks, cfg: dict | None = None, log: bool = True) -> dict:
    """MPS runs (quimb CircuitMPS, RCM order) per θ and χ, recording the hardware steps and the light-cone ladder."""
    from .mps import run_mps
    cfg = {**DEFAULTS, **(cfg or {})}
    sup = supports(cg)
    strings = {"z10": sup["z10"], "z17": sup["z17"]}
    rec_steps = sorted(set(int(k) for k in ks) | set(range(1, int(cfg["ladder_k"]) + 1)))
    out = {}
    for th in thetas:
        if is_clifford_angle(th):
            continue
        out[tkey(th)] = {}
        for chi in cfg["mps_chis"]:
            if chi == max(cfg["mps_chis"]) and len(cfg["mps_chis"]) > 1 and \
                    not any(abs(th - t) < 1e-9 for t in cfg["mps_big_chi_thetas"]):
                continue
            r = run_mps(cg, th, chi, rec_steps, strings, time_limit=cfg["mps_time_limit"])
            per = {}
            for k, v in r["per_step"].items():
                per[k] = {"z_bulk": v["z"][cg.bulk], "m": v["m"], "z10": v["strings"]["z10"], "z17": v["strings"]["z17"],
                          "fidelity_estimate": v["fidelity_estimate"], "max_bond": v["max_bond"], "time_s": v["time_s"]}
            out[tkey(th)][str(chi)] = {"status": r["status"], "per_step": per, "total_time_s": r["total_time_s"]}
            _log(f"  θ={th:.3f}: MPS χ={chi}: {r['status']}, steps {sorted(int(k) for k in per)}, {r['total_time_s']:.0f}s, "
                 f"F(k={max(int(k) for k in per)}) = {per[str(max(int(k) for k in per))]['fidelity_estimate']:.3g}", log)
    return out


# ---------------------------------------------------------------------- classification
def _spd_value(rec_spd: dict, obs: str, k: int):
    """(value at the smallest completed, non-collapsed δ, δ, value at the next δ) or None."""
    rows = []
    for d, r in (rec_spd.get(obs) or {}).items():
        if r["steps_done"] >= k and (r["collapsed_at_step"] is None or r["collapsed_at_step"] > k):
            rows.append((float(d), r["values"][k - 1]))
    if not rows:
        return None
    rows.sort()
    return rows[0][1], rows[0][0], (rows[1][1] if len(rows) > 1 else None), (rows[1][0] if len(rows) > 1 else None)


def _mps_value(rec_mps: dict, obs: str, k: int):
    best = None
    for chi, r in (rec_mps or {}).items():
        v = r["per_step"].get(str(k))
        if v is not None and (best is None or int(chi) > best[1]):
            best = (v[obs], int(chi), v["fidelity_estimate"])
    return best


def point_referee(ref: dict, mps: dict, theta: float, k: int, obs: str) -> dict:
    rec = ref["per_theta"][tkey(theta)]
    if rec["clifford"]:
        return {"class": "exact", "value": rec["stim"][str(k)][obs], "source": "stim", "uncertainty": 0.0}
    lc = rec["lightcone"].get(str(k), {}).get("values", {})
    if lc.get(obs) is not None:
        cs = rec["lightcone"][str(k)]["cone_sizes"].get(obs) if obs != "m" else rec["lightcone"][str(k)]["site_cone_max"]
        return {"class": "exact", "value": lc[obs], "source": f"light cone ({cs} qubits)", "uncertainty": 0.0}
    lm = (rec.get("lightcone_mps") or {}).get(str(k), {}).get(obs)
    tol = ref.get("config", {}).get("lc_mps_tol", DEFAULTS["lc_mps_tol"])
    if lm and lm.get("status") == "ok" and lm["error_bound"] <= tol:
        return {"class": "exact", "value": lm["value"], "uncertainty": lm["error_bound"],
                "source": f"light-cone MPS ({lm['cone']} qubits, χ={lm['chi']}, F={lm['fidelity_estimate']:.7f})"}
    s = _spd_value(rec["spd"], obs, k)
    m = _mps_value(mps.get(tkey(theta), {}), obs, k)
    out = {"spd": None if s is None else {"value": s[0], "delta": s[1], "next_value": s[2], "next_delta": s[3]},
           "mps": None if m is None else {"value": m[0], "chi": m[1], "fidelity_estimate": m[2]}}
    if s is not None and m is not None:
        vals = [s[0], m[0]] + ([s[2]] if s[2] is not None else [])
        unc = max(abs(s[0] - m[0]), abs(s[0] - s[2]) if s[2] is not None else 0.0)
        ok = unc <= BAND_MAX
        out.update({"class": "bounded" if ok else "unreferenced", "value": s[0], "band": [min(vals), max(vals)],
                    "uncertainty": unc, "source": f"SPD δ={s[1]:g} vs MPS χ={m[1]}"
                    + ("" if ok else f" disagree by {unc:.3f} > {BAND_MAX}")})
    else:
        out.update({"class": "unreferenced", "value": s[0] if s is not None else (m[0] if m is not None else None),
                    "uncertainty": None, "source": ("SPD only" if s is not None else ("MPS only" if m is not None else "none"))
                    + ("" if s is not None else " (SPD collapsed or over budget)")})
    return out


def ladder_errors(ref: dict, mps: dict, theta: float) -> dict:
    """Errors of every SPD δ and MPS χ on the exact light-cone ⟨Z_b⟩ for k = 1..ladder_k (the referees' track record)."""
    rec = ref["per_theta"][tkey(theta)]
    out = {"k": [], "exact": [], "spd": {}, "mps": {}}
    for k in ref["ladder_steps"]:
        v = rec["lightcone"].get(str(k), {}).get("values", {}).get("z_bulk")
        if v is None:
            continue
        out["k"].append(k)
        out["exact"].append(v)
        for d, r in rec["spd"]["z_bulk"].items():
            out["spd"].setdefault(d, []).append(abs(r["values"][k - 1] - v) if r["steps_done"] >= k else None)
        for chi, r in (mps.get(tkey(theta)) or {}).items():
            w = r["per_step"].get(str(k))
            out["mps"].setdefault(chi, []).append(abs(w["z_bulk"] - v) if w else None)
    return out


# ---------------------------------------------------------------------- calibration-model predictions
def noisy_predictions(cg: ChipGraph, noise, thetas, ks, folds: dict, cfg: dict | None = None, zstab: dict | None = None,
                      log: bool = True) -> dict:
    """Noisy-SPD expectation values under the calibration Pauli model for every (θ, k, scale)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    sup = supports(cg)
    K = max(ks)
    offs = noise.ro_p10 - noise.ro_p01
    out = {}
    for th in thetas:
        t0 = time.perf_counter()
        res = {}
        series = {}
        for name, sups, d in (("z_bulk", [sup["z_bulk"]], cfg["noisy_delta_site"]), ("z10", [sup["z10"]], cfg["noisy_delta_str"]),
                              ("z17", [sup["z17"]], cfg["noisy_delta_str"]),
                              ("m", [[q] for q in range(cg.n)], cfg["noisy_delta_m"])):
            r = evolve_series(PauliSumW.z_strings(cg.n, sups), cg.colours, th, K, d, noise=noise,
                              max_terms=cfg["spd_max_terms"], time_limit=cfg["spd_time_limit"])
            vals = list(r["values"])
            if name == "m":
                vals = [v / cg.n + float(np.mean(offs)) for v in vals]
            elif name == "z_bulk":
                vals = [v + float(offs[cg.bulk]) for v in vals]
            series[name] = {"values": vals, "status": r["status"], "delta": d, "peak_terms": r["peak_terms"],
                            "collapsed_at_step": r["collapsed_at_step"]}
        for k in ks:
            row = {}
            for name in NAMES:
                s = series[name]
                row[name] = s["values"][k - 1] if len(s["values"]) >= k else None
                if s["collapsed_at_step"] is not None and s["collapsed_at_step"] <= k:
                    row[f"{name}_collapsed"] = True          # |value| below δ: "≈ 0 within the truncation"
            if zstab and str(k) in zstab and zstab[str(k)]["checks"]:
                pv = []
                for c in zstab[str(k)]["checks"]:
                    r = evolve_series(PauliSumW.z_strings(cg.n, [c["support"]], [c["sign"]]), cg.colours, th, k, 0.0,
                                      noise=noise, max_terms=cfg["spd_max_terms"])
                    pv.append(r["values"][-1])
                row["plaquettes"] = pv
                row["plaquette_mean"] = float(np.mean(pv))
            res[f"{k}_1"] = row
        for scale in folds.get(tkey(th), []):
            for k in ks:
                layers = circuit_layers(th, k, scale)
                row = {}
                for name, sups, d in (("z_bulk", [sup["z_bulk"]], cfg["noisy_delta_site"]),
                                      ("z10", [sup["z10"]], cfg["noisy_delta_str"]), ("z17", [sup["z17"]], cfg["noisy_delta_str"]),
                                      ("m", [[q] for q in range(cg.n)], cfg["noisy_delta_m"])):
                    r = evolve_layers(PauliSumW.z_strings(cg.n, sups), cg.colours, layers, d, noise=noise,
                                      max_terms=cfg["spd_max_terms"], time_limit=cfg["spd_time_limit"])
                    v = r["value"]
                    if r.get("collapsed"):
                        row[f"{name}_collapsed"] = True
                    if v is not None and name == "m":
                        v = v / cg.n + float(np.mean(offs))
                    elif v is not None and name == "z_bulk":
                        v = v + float(offs[cg.bulk])
                    row[name] = v
                res[f"{k}_{scale}"] = row
        out[tkey(th)] = {"per_point": res, "series_status": {n: series[n]["status"] for n in series},
                         "series": {n: series[n]["values"] for n in series}, "time_s": time.perf_counter() - t0}
        _log(f"  θ={th:.3f}: noisy SPD (calibration model) {time.perf_counter() - t0:.1f}s, "
             f"status {out[tkey(th)]['series_status']}", log)
    return out


def lightcone_mps_referees(cg: ChipGraph, theta: float, ks, ref_theta: dict, cfg: dict | None = None, log: bool = True) -> dict:
    """Light-cone MPS for the named Z observables whose cone is too big for the statevector but ≤ lc_mps_max_qubits."""
    cfg = {**DEFAULTS, **(cfg or {})}
    sup = supports(cg)
    out = {}
    for k in sorted(set(int(k) for k in ks)):
        lc = ref_theta["lightcone"].get(str(k), {}).get("values", {})
        todo = {n: sup[n] for n in ("z_bulk", "z10", "z17") if lc.get(n) is None}
        if not todo:
            continue
        r = mps_values(cg, theta, k, todo, chi=cfg["lc_mps_chi"], max_qubits=cfg["lc_mps_max_qubits"])
        out[str(k)] = r
        for n, v in r.items():
            if v.get("status") == "ok":
                _log(f"  θ={theta:.3f}: light-cone MPS {n} k={k}: {v['value']:+.5f}, cone {v['cone']}, χ={v['chi']} "
                     f"(max bond {v['max_bond']}), F = {v['fidelity_estimate']:.8f}, bound {v['error_bound']:.1e}, {v['time_s']:.0f}s", log)
    return out
