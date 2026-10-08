"""Offline analysis of the three finished `ibm_fez` Estimator jobs of experiment 48 (raw, TREX, ZNE): no network, no IBM
account, nothing submitted.

    uv run python scripts/analyse_hardware_offline.py --model   # once (≈ 5–10 min): Pauli model on the device lattices
    uv run python scripts/analyse_hardware_offline.py           # analysis + figures (≈ 1 min)

Inputs (all read-only):
  results/hardware/<arm>/exp48-mitigation_ibm_fez_<job>.json   the records written by `hardware_run_ibm.py --job`
  results/hardware/<arm>/exp48-mitigation_pending_<job>.json   the submitted lattices and the submission-time calibration
  results/results.json                                         the fake:fez model (README §5.3) for the 21-qubit rows
  ../43-chip-noise-census-drift/results/hardware/exp43-noise-census_ibm_fez_db3la6slf4us73c1ha70.json
        per-qubit / per-coupler `backend.properties()` of ibm_fez with last_update 2026-10-08 15:06:49+07:00, the same
        snapshot as this experiment's pending records (identical medians and maxima on the 100 qubits and 108 couplers
        used). Copied once into results/hardware/ibm_fez_calibration_2026-10-08.json (only the qubits used).

What it does:
  1. checks that the three jobs ran the same lattices / labels / qubits and that every `metrics.rows` value is reproduced
     from `items[*].evs/stds/extra` (no parsing problem in qcore.hwjob.item_evs_from_pub);
  2. ZNE diagnostics for every observable: which extrapolator the runtime reported, the runtime's `stds` against
     (a) the absolute-σ propagation of the per-factor standard errors (`stds_noise_factors`) through the same weighted
     fit and (b) the residual-scaled (χ²/dof) covariance; detects the degenerate "growing exponential" fits that return
     ≈ 0 ± 0;
  3. an offline re-fit of every ZNE observable (decaying exponential A·e^{−rλ}, r > 0, |A| ≤ 1, SE ≤ 1, else linear;
     weighted by the per-factor SEs, absolute σ) and a parametric bootstrap of it (B resamples, seeded) for ⟨Z_b⟩, W10
     and the stabilizer; M is propagated from the per-qubit re-fits (independent single-Z estimates, as in run.py);
  4. per (lattice, θ_h, k, observable, arm): bias with 95 % CI, total error |bias| + 1.96 SE at 4 000 shots, and the QPU
     seconds to reach |bias| + 1.96 SE ≤ 0.02 from the measured variance and the billed seconds per circuit
     (quantum_seconds / 12);
  5. the laptop Pauli model (README §2) on the lattices that actually ran, with the day's calibration (--model, cached in
     results/hardware/model_ibm_fez_2026-10-08.json), next to the fake:fez model attached to the 21-qubit rows;
  6. verdict per (n, k), zero-valued controls, the Clifford-stabilizer floor, cost; writes
     results/hardware/analysis_ibm_fez.json, results/hardware/table_ibm_fez.csv, results/ibm_fez_zne_curves.png and
     redraws results/pareto_bias_vs_cost.png with the device points (run.py --replot does the same)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mitigation_showdown import pipeline as PL  # noqa: E402
from mitigation_showdown.analysis import estimator_point  # noqa: E402
from mitigation_showdown.lattices import Lattice  # noqa: E402
from mitigation_showdown.predict import EPS_TARGET, Z95, lattice_noise_from_calibration  # noqa: E402

NAME = "exp48-mitigation"
BACKEND = "ibm_fez"
HW = ROOT / "results" / "hardware"
JOBS = {"raw": "db3lld84qg6s73c0vog0", "trex": "db3llhsvf2bc73ctdfng", "zne": "db3llmslf4us73c1hq20"}
ARMS = tuple(JOBS)
EXP43_REC = (ROOT.parent / "43-chip-noise-census-drift" / "results" / "hardware"
             / "exp43-noise-census_ibm_fez_db3la6slf4us73c1ha70.json")
CAL_PATH = HW / "ibm_fez_calibration_2026-10-08.json"
MODEL_PATH = HW / "model_ibm_fez_2026-10-08.json"
OUT_JSON = HW / "analysis_ibm_fez.json"
OUT_CSV = HW / "table_ibm_fez.csv"
FIG_CURVES = ROOT / "results" / "ibm_fez_zne_curves.png"
CERTIFYING = ("exact", "clifford", "lightcone")
XS = np.array([1.0, 3.0, 5.0])                         # the ZNE arm's noise factors
T1DOF_68 = math.tan(math.pi * (0.8413447460685429 - 0.5))   # Student-t, 1 dof, ±1σ (68.27 %) quantile = 1.8373
NAMED = ("zb", "w10", "stab")
OBS_ORDER = {"zb": 0, "m": 1, "w10": 2, "stab": 3}


def tkey(theta: float) -> str:
    return f"{theta:.4f}"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if math.isnan(v) else (v if math.isfinite(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def unjson(v):
    return math.inf if v == "inf" else (-math.inf if v == "-inf" else (math.nan if v is None else v))


# ============================================================================================ records
def load_records() -> tuple[dict, dict]:
    recs, pend = {}, {}
    for arm, job in JOBS.items():
        recs[arm] = json.loads((HW / arm / f"{NAME}_{BACKEND}_{job}.json").read_text())
        pend[arm] = json.loads((HW / arm / f"{NAME}_pending_{job}.json").read_text())
    return recs, pend


def device_lattices(pend: dict) -> dict[str, Lattice]:
    out = {}
    for it in pend["raw"]["items"]:
        d = it["meta"]["lattice_dict"]
        out.setdefault(d["name"], Lattice.from_dict(d))
    return out


def consistency(recs: dict, pend: dict, lats: dict) -> dict:
    """Same circuits in every job; metrics.rows reproduced from the stored evs/stds/extra."""
    labels = {a: [it["label"].rsplit("-", 1)[0] for it in r["items"]] for a, r in recs.items()}
    sigs = {a: sorted({it["meta"]["signature"] for it in r["items"]}) for a, r in recs.items()}
    qubits = {a: sorted({q for it in r["items"] for q in it["physical_qubits"]}) for a, r in recs.items()}
    phys = {a: {it["meta"]["lattice"]: it["meta"]["phys"] for it in r["items"]} for a, r in recs.items()}
    max_dev = 0.0
    n_cmp = 0
    for a, r in recs.items():
        rows = {(x["lattice"], round(x["theta"], 4), x["k"], x["obs"]): x for x in r["metrics"]["rows"]}
        for it in r["items"]:
            lat = lats[it["meta"]["lattice"]]
            pt = estimator_point(lat, it["meta"]["obs_names"], it["evs"], it["stds"], it["extra"])
            for nm, v in pt.items():
                x = rows[(lat.name, round(it["meta"]["theta"], 4), it["meta"]["k"], nm)]
                max_dev = max(max_dev, abs(x["value"] - v["value"]), abs(x["se"] - v["se"]))
                n_cmp += 1
    edges = sorted({tuple(sorted(e)) for it in recs["raw"]["items"] for e in it["meta"]["edges_used"]})
    return {"same_labels": all(labels[a] == labels["raw"] for a in ARMS),
            "same_signatures": all(sigs[a] == sigs["raw"] for a in ARMS),
            "same_qubits": all(qubits[a] == qubits["raw"] for a in ARMS),
            "same_phys_per_lattice": all(phys[a] == phys["raw"] for a in ARMS),
            "lattices_from_pending_equal": all(lats[n].to_dict()["phys"] == phys["raw"][n] for n in lats),
            "rows_reproduced_max_abs_dev": max_dev, "rows_compared": n_cmp,
            "n_qubits": len(qubits["raw"]), "qubits": qubits["raw"], "n_couplers": len(edges), "couplers": edges,
            "labels": labels["raw"]}


# ============================================================================================ calibration + model
def extract_calibration(qubits: list[int], couplers: list[tuple[int, int]], pend_cal: dict) -> dict:
    d = json.loads(EXP43_REC.read_text())
    c = d["metrics"]["calibration"]
    qi = {q: i for i, q in enumerate(c["qubits"])}
    ei = {tuple(sorted(e)): i for i, e in enumerate(c["edges"])}
    cal = {"source": (f"ibm_fez backend.properties(), last_update {c['last_update']}; copied from experiment 43's record "
                      f"{EXP43_REC.name} (metrics.calibration), restricted to the qubits / couplers experiment 48 used"),
           "last_update": c["last_update"],
           "qubits": qubits, "couplers": [list(e) for e in couplers],
           "sx_error": {str(q): c["sx_error"][qi[q]] for q in qubits},
           "readout_error": {str(q): c["readout_error"][qi[q]] for q in qubits},
           "p1_given_0": {str(q): c["p1_given_0"][qi[q]] for q in qubits},
           "p0_given_1": {str(q): c["p0_given_1"][qi[q]] for q in qubits},
           "t1_us": {str(q): c["t1_us"][qi[q]] for q in qubits},
           "t2_us": {str(q): c["t2_us"][qi[q]] for q in qubits},
           "cz_error": {f"{a}-{b}": c["cz_error"][ei[(a, b)]] for a, b in couplers}}
    med = {"readout_error_median": float(np.median(list(cal["readout_error"].values()))),
           "readout_error_max": float(max(cal["readout_error"].values())),
           "t1_median_us": float(np.median(list(cal["t1_us"].values()))),
           "t2_median_us": float(np.median(list(cal["t2_us"].values()))),
           "two_qubit_error_median": float(np.median(list(cal["cz_error"].values()))),
           "two_qubit_error_max": float(max(cal["cz_error"].values())),
           "sx_error_median": float(np.median(list(cal["sx_error"].values())))}
    match = all(abs(med[k] - pend_cal[k]) < 1e-12 for k in med if k in pend_cal)
    cal["check_vs_pending_record_snapshot"] = {"medians": med, "pending": pend_cal, "identical": match}
    if not match:
        raise SystemExit(f"calibration from {EXP43_REC.name} does not match the pending record's snapshot: {med} vs {pend_cal}")
    return cal


def compute_model(lats: dict, cal: dict, log=print) -> dict:
    """README §2 Pauli model on the lattices that ran, with the day's calibration (same Config as run.py)."""
    cfg = PL.Config()
    out = {"calibration": cal["source"], "config": {k: (list(v) if isinstance(v, tuple) else v)
                                                     for k, v in cfg.__dict__.items()}, "lattices": {}}
    for name, lat in lats.items():
        t0 = time.perf_counter()
        obs_by_k = PL.observables_for(lat, [5, 10])
        rep = {"signature": lat.signature(), "noise": {}, "predictions": {}}
        for th in (0.8, math.pi / 2):
            nm = lattice_noise_from_calibration(lat, cal, th)
            pred = PL.predictions_lattice(lat, None, th, [5, 10], obs_by_k, cfg, log=log, noise=nm)
            rep["noise"][tkey(th)] = pred.pop("noise")
            pred.pop("time_s")
            rep.setdefault("spd_status", {})[tkey(th)] = pred.pop("spd_status")
            per = {}
            for k in (5, 10):
                per[str(k)] = {o: {"E": p["E"], "R": p["R"], "delta": p["delta"], "collapsed": p["collapsed"],
                                   "arms": {a: {kk: p["arms"][a][kk] for kk in ("value", "bias", "se", "qpu_s",
                                                                                 "qpu_s_to_target", "extrapolator")}
                                            for a in p["arms"]}}
                               for o, p in pred[k].items()}
            rep["predictions"][tkey(th)] = per
            log(f"[model] {name} θ={th:.2f}: " + "; ".join(
                f"k={k} " + ", ".join(f"{o} raw {per[str(k)][o]['arms']['raw']['bias']:+.3f} zne "
                                      f"{per[str(k)][o]['arms']['zne']['bias']:+.3f}" for o in per[str(k)])
                for k in (5, 10)))
        rep["time_s"] = time.perf_counter() - t0
        out["lattices"][name] = rep
    return out


# ============================================================================================ ZNE fits
def _lin(y, s):
    W = 1.0 / s ** 2
    A = np.vstack([np.ones_like(XS), XS]).T
    C = np.linalg.inv(A.T @ (W[:, None] * A))
    p = C @ A.T @ (W * y)
    chi2 = float(np.sum(W * (y - A @ p) ** 2))
    return float(p[0]), float(math.sqrt(C[0, 0])), chi2, p


def _exp(y, s, decay_only: bool):
    """Weighted least squares of A·exp(−r·λ) (r ≥ 0 if decay_only). Returns (A, SE_abs(A), χ², r) or None."""
    from scipy.optimize import curve_fit
    f = lambda x, A, r: A * np.exp(-r * x)
    if np.all(y > 0) or np.all(y < 0):
        c1, c0 = np.polyfit(XS, np.log(np.abs(y)), 1)
        p0 = (float(np.sign(y[0]) * math.exp(c0)), float(-c1))
    else:
        p0 = (float(y[0]) if y[0] != 0 else 1e-3, 0.3)
    if decay_only:
        p0 = (p0[0], max(p0[1], 1e-3))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = {"bounds": ([-np.inf, 0.0], [np.inf, np.inf])} if decay_only else {"maxfev": 20000}
            p, C = curve_fit(f, XS, y, p0=p0, sigma=s, absolute_sigma=True, **kw)
    except Exception:
        return None
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(C)):
        return None
    chi2 = float(np.sum(((y - f(XS, *p)) / s) ** 2))
    return float(p[0]), float(math.sqrt(max(C[0, 0], 0.0))), chi2, float(p[1])


def refit(y, s) -> dict:
    """The offline ZNE estimate, with run.py's acceptance rule for the exponential (predict.extrapolate_exponential:
    every value of one sign, decaying, |A| ≤ 1; here also SE ≤ 1) but the runtime's weighted fit; else linear. SEs are
    the absolute-σ propagation of the per-factor standard errors."""
    same_sign = bool(np.all(y > 0) or np.all(y < 0))
    e = _exp(y, s, decay_only=True) if same_sign else None
    if e is not None and e[3] > 1e-6 and abs(e[0]) <= 1.0 and e[1] <= 1.0:
        return {"value": e[0], "se": e[1], "extrapolator": "exponential", "chi2": e[2], "rate": e[3]}
    v, se, chi2, _ = _lin(y, s)
    return {"value": v, "se": se, "extrapolator": "linear", "chi2": chi2, "rate": None}


def runtime_like(y, s) -> float:
    """The runtime's selection as the record shows it: the weighted (unconstrained) exponential A·e^{−rλ} unless
    |A| > 1 or its reported std (t(1 dof) × residual-scaled SE) > 1, then linear (explains all 69 linear choices)."""
    fe = _exp(y, s, decay_only=False)
    if fe is not None and abs(fe[0]) <= 1.0 and T1DOF_68 * fe[1] * math.sqrt(fe[2]) <= 1.0:
        return fe[0]
    return _lin(y, s)[0]


def zne_diagnostics(rec: dict, lats: dict, B: int, seed: int) -> dict:
    """Per item and observable: runtime value/std, chosen extrapolator, the fit's χ², the absolute-σ and residual-scaled
    SEs of the runtime's own extrapolators, the degenerate-fit flag, and the offline re-fit (+ bootstrap for NAMED)."""
    rng = np.random.default_rng(seed)
    per_item, ratio_rel, flat = {}, [], []
    for it in rec["items"]:
        names, ex = it["meta"]["obs_names"], it["extra"]
        lat = lats[it["meta"]["lattice"]]
        ev, sd = np.asarray(it["evs"], float), np.asarray(it["stds"], float)
        nf, snf = np.asarray(ex["evs_noise_factors"], float), np.asarray(ex["stds_noise_factors"], float)
        ens = np.asarray(ex["ensemble_stds_noise_factors"], float)
        ee, se = np.asarray(ex["evs_extrapolated"], float), np.asarray(ex["stds_extrapolated"], float)
        rows = []
        for i, nm in enumerate(names):
            y, s = nf[i], snf[i]
            chosen = ("exponential" if ev[i] == ee[i, 0, 0] else "linear" if ev[i] == ee[i, 1, 0] else "other")
            j = 0 if chosen == "exponential" else 1
            fit_e = _exp(y, s, decay_only=False)
            lin_v, lin_se, lin_chi2, _ = _lin(y, s)
            chi2_rt = [float(np.sum(((ee[i, m, 1:] - y) / s) ** 2)) for m in (0, 1)]
            curve_grows = bool(abs(ee[i, 0, 3]) > abs(ee[i, 0, 1]))
            degenerate = bool(chosen == "exponential" and curve_grows and abs(ev[i]) < 1e-6)
            se_abs_rt = (lin_se if chosen == "linear" else (fit_e[1] if fit_e and abs(fit_e[0] - ev[i]) < 1e-3 else math.nan))
            se_rel_rt = se_abs_rt * math.sqrt(chi2_rt[j]) if np.isfinite(se_abs_rt) else math.nan
            if np.isfinite(se_rel_rt) and se_rel_rt > 1e-9 and not degenerate:
                ratio_rel.append(sd[i] / se_rel_rt)
            rf = refit(y, s)
            # the estimator whose value is reported: the runtime's own fit, unless it is a degenerate growing exponential
            used = "refit" if degenerate else ("runtime-exponential" if chosen == "exponential" else "runtime-linear")
            row = {"obs": nm, "value_rt": float(ev[i]), "se_rt": float(sd[i]), "chosen_rt": chosen, "used": used,
                   "noise_factor_values": y.tolist(), "noise_factor_ses": s.tolist(), "ensemble_ses": ens[i].tolist(),
                   "exp_rt": [float(ee[i, 0, 0]), float(se[i, 0, 0])], "lin_rt": [float(ee[i, 1, 0]), float(se[i, 1, 0])],
                   "exp_rt_curve": ee[i, 0].tolist(), "chi2_rt": chi2_rt, "exp_curve_grows": curve_grows,
                   "degenerate_growing_exp": degenerate, "se_abs_of_rt_fit": se_abs_rt, "se_rel_of_rt_fit": se_rel_rt,
                   "refit": rf}
            if (nm in NAMED or nm == f"z{lat.bulk}") and B:
                # parametric bootstrap of the reported estimator: y_b ~ N(y, s²) per noise factor, same fit form
                def est(yb):
                    if used.startswith("runtime"):
                        return runtime_like(yb, s)
                    return refit(yb, s)["value"]
                bs = np.array([est(y + s * rng.standard_normal(3)) for _ in range(B)])
                ok = bs[np.isfinite(bs)]
                row["bootstrap"] = {"B": B, "estimator": used, "n_failed_fits": int(B - len(ok)),
                                    "std": float(np.std(ok, ddof=1)), "median": float(np.median(ok)),
                                    "ci95": [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))]}
            rows.append(row)
            flat.append((it["label"], row))
        per_item[it["label"]] = rows
    deg = [(lab, r["obs"], r["value_rt"], r["se_rt"]) for lab, r in flat if r["degenerate_growing_exp"]]
    lin = [(lab, r["obs"]) for lab, r in flat if r["chosen_rt"] == "linear"]
    summary = {"n_observables": len(flat), "n_exponential": sum(r["chosen_rt"] == "exponential" for _, r in flat),
               "n_linear": len(lin), "n_degenerate_growing_exp": len(deg),
               "degenerate_named": [d for d in deg if not d[1].startswith("z") or d[1] == "zb"],
               "degenerate_max_abs_value": max((abs(d[2]) for d in deg), default=None),
               "degenerate_max_se": max((d[3] for d in deg), default=None),
               "linear_chosen_when_exp_unphysical": sum(
                   1 for _, r in flat if r["chosen_rt"] == "linear" and (abs(r["exp_rt"][0]) > 1 or r["exp_rt"][1] > 1
                                                                          or not np.isfinite(r["exp_rt"][0]))),
               "runtime_std_over_residual_scaled_se": {"median": float(np.median(ratio_rel)),
                                                       "p5": float(np.percentile(ratio_rel, 5)),
                                                       "p95": float(np.percentile(ratio_rel, 95)),
                                                       "n": len(ratio_rel), "t_1dof_68": T1DOF_68}}
    return {"per_item": per_item, "summary": summary}


# ============================================================================================ rows
def build_rows(recs: dict, lats: dict, zd: dict, model: dict | None, fake_model: dict) -> list[dict]:
    qpu_point = {a: recs[a]["quantum_seconds"] / len(recs[a]["items"]) for a in ARMS}
    zrows = {}
    for it in recs["zne"]["items"]:
        lat = lats[it["meta"]["lattice"]]
        rows = {r["obs"]: r for r in zd["per_item"][it["label"]]}
        n = lat.n
        singles = [rows[f"z{q}"] for q in range(n)]
        m_val_rf = float(np.mean([r["refit"]["value"] for r in singles]))
        m_se_rf = float(math.sqrt(sum(r["refit"]["se"] ** 2 for r in singles)) / n)
        m_se_corr = float(sum(r["refit"]["se"] for r in singles) / n)
        key = (lat.name, round(it["meta"]["theta"], 4), it["meta"]["k"])
        zrows[key] = {"zb": rows[f"z{lat.bulk}"], "w10": rows["w10"], "stab": rows.get("stab"),
                      "m": {"refit": {"value": m_val_rf, "se": m_se_rf, "se_upper_correlated": m_se_corr},
                            "n_degenerate": sum(r["degenerate_growing_exp"] for r in singles),
                            "n_linear": sum(r["chosen_rt"] == "linear" for r in singles)}}
    out = []
    for a in ARMS:
        for r in recs[a]["metrics"]["rows"]:
            key = (r["lattice"], round(r["theta"], 4), r["k"])
            ref, cls = r["referee"], r["referee_class"]
            row = {"lattice": r["lattice"], "n": r["n"], "theta": round(r["theta"], 4), "k": r["k"], "obs": r["obs"],
                   "arm": a, "referee": ref, "referee_class": cls, "certified": cls in CERTIFYING,
                   "informative": ref is not None and abs(ref) >= 0.05,
                   "referee_bracket_spread": r.get("referee_bracket_spread"),
                   "value": r["value"], "se_runtime": r["se"], "se_upper_correlated": r.get("se_upper_correlated")}
            row["value_reported"] = r["value"]
            if a == "zne":
                z = zrows[key][r["obs"]]
                rf = z["refit"]
                row.update({"value_refit": rf["value"], "se_refit": rf["se"], "zne_estimator_used": z.get("used"),
                            "refit_extrapolator": rf.get("extrapolator"),
                            "runtime_extrapolator": z.get("chosen_rt"),
                            "degenerate_growing_exp": z.get("degenerate_growing_exp", False),
                            "noise_factor_values": z.get("noise_factor_values", r.get("noise_factor_values")),
                            "noise_factor_ses": z.get("noise_factor_ses"), "exp_rt_curve": z.get("exp_rt_curve"),
                            "se_abs_of_runtime_fit": z.get("se_abs_of_rt_fit"),
                            "bootstrap": z.get("bootstrap")})
                if r["obs"] == "m":
                    row["noise_factor_values"] = r.get("noise_factor_values")
                    row["m_singles_degenerate"] = z["n_degenerate"]
                    row["m_singles_linear"] = z["n_linear"]
                    row["se_upper_correlated"] = rf["se_upper_correlated"]
                # value used: the runtime's, unless its fit is degenerate (then the offline re-fit); SE: propagated
                deg = row["degenerate_growing_exp"]
                row["value"] = rf["value"] if deg else r["value"]
                se_abs = row["se_abs_of_runtime_fit"]
                row["se"] = rf["se"] if (deg or r["obs"] == "m" or se_abs is None or not np.isfinite(se_abs)) else se_abs
                if r["obs"] == "m":            # M = the runtime's mean of n single-Z values; SE from their re-fits
                    row["zne_estimator_used"] = "runtime (per qubit)"
                row["se_source"] = "absolute-σ propagation of stds_noise_factors through the fit"
            else:
                row["se"] = r["se"]
                row["se_source"] = "runtime stds (shot / twirl ensemble)"
            v, se = row["value"], row["se"]
            row["ci95"] = [v - Z95 * se, v + Z95 * se]
            if ref is not None:
                b = v - ref
                row["bias"] = b
                row["bias_ci95"] = [b - Z95 * se, b + Z95 * se]
                bt = row.get("bootstrap")
                if bt:
                    row["bias_ci95_bootstrap"] = [bt["ci95"][0] - ref, bt["ci95"][1] - ref]
                row["z"] = b / se if se > 0 else math.nan
                row["total_error_95"] = abs(b) + Z95 * se
                row["qpu_s_point"] = qpu_point[a]
                row["meets_target_at_4000"] = row["total_error_95"] <= EPS_TARGET
                if abs(b) < EPS_TARGET:
                    row["qpu_s_to_target"] = qpu_point[a] * (Z95 * se / (EPS_TARGET - abs(b))) ** 2
                else:
                    row["qpu_s_to_target"] = math.inf
                lo = abs(b) - Z95 * se
                row["target_status"] = ("met at 4 000 shots" if row["meets_target_at_4000"] else
                                        "reachable" if abs(b) < EPS_TARGET else
                                        "bias > 0.02 (95 %)" if lo > EPS_TARGET else "bias ≥ 0.02 (not significant)")
            # models
            fm = r.get("prediction_laptop_model")
            row["model_fakefez_bias"] = None if fm is None else fm["bias"]
            row["model_fakefez_se"] = None if fm is None else fm["se"]
            fk = fake_model.get((r["n"], round(r["theta"], 4), r["k"], r["obs"], a))
            row["model_fakefez_table_bias"] = None if fk is None else fk
            if model:
                P = (model["lattices"].get(r["lattice"], {}).get("predictions", {}).get(tkey(r["theta"]), {})
                     .get(str(r["k"]), {}).get(r["obs"]))
                if P:
                    pa = P["arms"][a]
                    row["model_cal_bias"] = pa["bias"]
                    row["model_cal_se"] = pa["se"]
                    row["model_cal_qpu_s_to_target"] = unjson(pa["qpu_s_to_target"])
                    row["model_cal_zne_bias"] = P["arms"]["zne"]["bias"]
                    row["model_cal_pea_bias"] = P["arms"]["pea"]["bias"]
                    row["model_cal_ideal"] = P["E"]["ideal"]
                    row["model_cal_reliable"] = (ref is not None and row["certified"]
                                                 and abs(P["E"]["ideal"] - ref) <= 0.01)
                    row["model_cal_collapsed"] = P["collapsed"]
            out.append(row)
    out.sort(key=lambda x: (x["n"], x["theta"], x["k"], OBS_ORDER[x["obs"]], ARMS.index(x["arm"])))
    return out


def fake_model_table() -> dict:
    """(n, θ, k, obs, arm) -> model bias from run.py's fake:fez table (README §5.3; different 50/100-qubit balls)."""
    d = json.loads((ROOT / "results" / "results.json").read_text())["metrics"]["table"]
    return {(r["n"], round(r["theta"], 4), r["k"], r["obs"], r["arm"]): r["bias"] for r in d}


# ============================================================================================ summaries
def verdict(rows: list[dict]) -> dict:
    out = {}
    for n in sorted({r["n"] for r in rows}):
        for k in (5, 10):
            sel = [r for r in rows if r["n"] == n and r["k"] == k and r["certified"] and r["informative"]]
            pts = sorted({(r["theta"], r["obs"]) for r in sel}, key=lambda p: (p[0], OBS_ORDER[p[1]]))
            per_point, wins, none = [], {}, []
            for th, ob in pts:
                c = {r["arm"]: r for r in sel if (r["theta"], r["obs"]) == (th, ob)}
                fin = {a: c[a]["qpu_s_to_target"] for a in c if math.isfinite(c[a]["qpu_s_to_target"])}
                w = min(fin, key=fin.get) if fin else None
                if w:
                    wins[w] = wins.get(w, 0) + 1
                else:
                    none.append(f"θ={th:.2f} {ob}")
                lowest = min(c, key=lambda a: abs(c[a]["bias"]))
                per_point.append({"theta": th, "obs": ob, "referee": c["raw"]["referee"],
                                  "referee_class": c["raw"]["referee_class"], "winner_by_qpu_s": w,
                                  "qpu_s_to_target": {a: c[a]["qpu_s_to_target"] for a in c},
                                  "lowest_abs_bias": lowest,
                                  "bias": {a: c[a]["bias"] for a in c}, "se": {a: c[a]["se"] for a in c}})
            per_arm = {}
            for a in ARMS:
                s = [r for r in sel if r["arm"] == a]
                if s:
                    per_arm[a] = {"n_points": len(s), "median_abs_bias": float(np.median([abs(r["bias"]) for r in s])),
                                  "max_abs_bias": float(np.max([abs(r["bias"]) for r in s])),
                                  "n_met_at_4000": int(sum(r["meets_target_at_4000"] for r in s)),
                                  "n_reachable": int(sum(math.isfinite(r["qpu_s_to_target"]) for r in s)),
                                  "n_bias_significantly_above_target": int(sum(
                                      abs(r["bias"]) - Z95 * r["se"] > EPS_TARGET for r in s))}
            if pts:
                out[f"n{n}_k{k}"] = {"points": per_point, "wins": wins, "none_reaches_target": none, "per_arm": per_arm}
    return out


def zero_controls(rows: list[dict]) -> dict:
    out = {}
    for a in ARMS:
        s = [r for r in rows if r["arm"] == a and r["certified"] and r["referee"] == 0.0]
        zs = np.array([r["z"] for r in s if np.isfinite(r["z"])])
        out[a] = {"n_points": len(s), "n_abs_z_gt_2": int(np.sum(np.abs(zs) > 2)),
                  "chi2": float(np.sum(zs ** 2)), "max_abs_value": float(max(abs(r["value"]) for r in s)),
                  "worst": max(s, key=lambda r: abs(r["z"]) if np.isfinite(r["z"]) else 0)["lattice"] + " "
                  + (lambda r: f"θ={r['theta']:.2f} k={r['k']} {r['obs']} {r['value']:+.4f} ± {r['se']:.4f}")(
                      max(s, key=lambda r: abs(r["z"]) if np.isfinite(r["z"]) else 0))}
    return out


def stabilizer_floor(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["arm"] != "zne" or r["obs"] != "stab" or r["referee_class"] != "clifford":
            continue
        rr = next(x for x in rows if x["arm"] == "raw" and (x["lattice"], x["theta"], x["k"], x["obs"])
                  == (r["lattice"], r["theta"], r["k"], r["obs"]))
        out.append({"n": r["n"], "k": r["k"], "referee": r["referee"], "zne": r["value"], "zne_se": r["se"],
                    "zne_bias": r["bias"], "zne_bias_ci95": r["bias_ci95"], "zne_se_runtime": r["se_runtime"],
                    "zne_bias_ci95_bootstrap": r.get("bias_ci95_bootstrap"),
                    "bootstrap": r.get("bootstrap"),
                    "model_cal_zne_bias": r.get("model_cal_bias"), "model_fakefez_zne_bias": r.get("model_fakefez_bias"),
                    "raw_bias": rr["bias"], "model_cal_raw_bias": rr.get("model_cal_bias"),
                    "unamplified_fraction": 1 - abs(r["value"]) / abs(r["referee"]),
                    "noise_factor_values": r.get("noise_factor_values")})
    return out


def model_ratios(rows: list[dict]) -> dict:
    """device bias / model bias on certified, informative, model-reliable points (raw and TREX: the arms whose model
    bias is far from zero)."""
    out = {}
    for which, key in (("model_cal", "model_cal_bias"), ("model_fakefez", "model_fakefez_bias")):
        for a in ("raw", "trex"):
            s = [r for r in rows if r["arm"] == a and r["certified"] and r["informative"] and r.get(key) is not None
                 and abs(r[key]) > 0.01 and (which == "model_fakefez" or r.get("model_cal_reliable"))]
            if not s:
                continue
            rat = [r["bias"] / r[key] for r in s]
            out[f"{which}_{a}"] = {"n_points": len(s), "median_ratio": float(np.median(rat)),
                                   "min_ratio": float(min(rat)), "max_ratio": float(max(rat)),
                                   "n_device_beyond_model_95": int(sum(
                                       (r["bias"] - r[key]) * np.sign(r[key]) > Z95 * r["se"] for r in s)),
                                   "points": [{"lattice": r["lattice"], "theta": r["theta"], "k": r["k"], "obs": r["obs"],
                                               "device_bias": r["bias"], "se": r["se"], "model_bias": r[key]} for r in s]}
    return out


def pareto_points(rows: list[dict]) -> list[dict]:
    pts = []
    for n in sorted({r["n"] for r in rows}):
        for a in ARMS:
            for k in (5, 10):
                s = [r for r in rows if r["n"] == n and r["arm"] == a and r["k"] == k and r["certified"] and r["informative"]]
                if not s:
                    continue
                y = np.array([r["total_error_95"] for r in s])
                pts.append({"n": n, "arm": a, "k": k, "x": s[0]["qpu_s_point"], "y_median": float(np.median(y)),
                            "y_q25": float(np.percentile(y, 25)), "y_q75": float(np.percentile(y, 75)), "n_points": len(s)})
    return pts


# ============================================================================================ figures
def zne_curve_figure(rows: list[dict], path: Path) -> None:
    from mitigation_showdown.plots import ARM_COLOUR, GREY, _setup
    plt = _setup()
    panels = [("heavyhex21", 0.8, 5, "zb"), ("heavyhex21", 1.5708, 5, "stab"), ("ball100", 1.5708, 10, "stab"),
              ("ball100", 0.8, 10, "stab"), ("ball100", 0.8, 10, "w10")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 4.4), squeeze=False)
    xx = np.linspace(0, 5, 200)
    for ax, (lat, th, k, ob) in zip(axes[0], panels):
        r = next(x for x in rows if (x["lattice"], x["theta"], x["k"], x["obs"], x["arm"]) == (lat, th, k, ob, "zne"))
        y, s = np.array(r["noise_factor_values"]), np.array(r["noise_factor_ses"])
        ax.errorbar(XS, y, yerr=Z95 * s, fmt="o", color=ARM_COLOUR["zne"], ms=5, capsize=2, label="device E(λ) ± 1.96 SE")
        c = r.get("exp_rt_curve")                 # the runtime's own exponential, evaluated at λ = 0, 1, 3, 5
        if c and c[0] != 0 and c[1] / c[0] > 0:
            rate = math.log(c[0] / c[1])          # negative = a growing exponential (the degenerate fits)
            ax.plot(xx, c[0] * np.exp(-rate * xx), color=ARM_COLOUR["zne"], lw=1, ls=":",
                    label=f"runtime exponential → {c[0]:+.3f} (runtime ± {r['se_runtime']:.3f})")
        lv, lse, _, lp = _lin(y, s)
        ax.plot(xx, lp[0] + lp[1] * xx, color=GREY, lw=1, ls="--", label=f"linear → {lv:+.3f} ± {lse:.3f}")
        ax.errorbar([0], [r["value"]], yerr=[[Z95 * r["se"]], [Z95 * r["se"]]], fmt="^", color=ARM_COLOUR["zne"],
                    ms=7, capsize=3, label=f"used {r['value']:+.3f} ± {r['se']:.3f} (prop.)")
        raw = next(x for x in rows if (x["lattice"], x["theta"], x["k"], x["obs"], x["arm"]) == (lat, th, k, ob, "raw"))
        ax.plot([1], [raw["value"]], "o", mfc="white", color=ARM_COLOUR["raw"], ms=6, label=f"raw {raw['value']:+.3f}")
        ax.axhline(r["referee"], color="#0b0b0b", lw=0.8, ls="--", label=f"referee {r['referee']:+.3f} ({r['referee_class']})")
        ax.set_xlabel("noise factor λ")
        nm = {"zb": "⟨Z_b⟩", "stab": "stabilizer", "w10": "W10"}[ob]
        ax.set_title(f"{lat} θ_h={th:.2f} k={k} {nm}", fontsize=8)
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
        ax.grid(True)
    axes[0][0].set_ylabel("⟨O⟩ (TREX-corrected, ibm_fez)")
    fig.suptitle("ibm_fez ZNE job db3llmslf4us73c1hq20: device E(λ) at λ = 1, 3, 5 and the extrapolations to λ = 0",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def redraw_pareto() -> None:
    """Redraw results/pareto_bias_vs_cost.png from results.json with the device points (same code path as run.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp48_run", ROOT / "run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    d = json.loads((ROOT / "results" / "results.json").read_text())["metrics"]
    mod.make_figures(d["table"], d["lattices"], ROOT / "results")


# ============================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="store_true", help="(re)compute the Pauli model on the device lattices (slow)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="parametric bootstrap resamples per named ZNE observable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    recs, pend = load_records()
    lats = device_lattices(pend)
    chk = consistency(recs, pend, lats)
    print(f"[check] labels {chk['same_labels']}, signatures {chk['same_signatures']}, qubits {chk['same_qubits']} "
          f"({chk['n_qubits']} qubits, {chk['n_couplers']} couplers); rows reproduced from items: max |Δ| = "
          f"{chk['rows_reproduced_max_abs_dev']:.2e} over {chk['rows_compared']}")
    if CAL_PATH.exists():
        cal = json.loads(CAL_PATH.read_text())
    else:
        cal = extract_calibration(chk["qubits"], [tuple(e) for e in chk["couplers"]], pend["raw"]["calibration"])
        CAL_PATH.write_text(json.dumps(cal, indent=1))
        print(f"[cal] {CAL_PATH.relative_to(ROOT)} written (identical to the pending snapshot: "
              f"{cal['check_vs_pending_record_snapshot']['identical']})")
    if args.model or not MODEL_PATH.exists():
        if not args.model:
            print("[model] no cached model; run with --model to compute it (≈ 5–10 min). Continuing without it.")
            model = None
        else:
            model = compute_model(lats, cal)
            MODEL_PATH.write_text(json.dumps(jsonable(model), indent=1))
            print(f"[model] written {MODEL_PATH.relative_to(ROOT)}")
            model = json.loads(MODEL_PATH.read_text())
    else:
        model = json.loads(MODEL_PATH.read_text())

    zd = zne_diagnostics(recs["zne"], lats, args.bootstrap, args.seed)
    S = zd["summary"]
    print(f"[zne] {S['n_observables']} observables: runtime exponential {S['n_exponential']}, linear {S['n_linear']} "
          f"({S['linear_chosen_when_exp_unphysical']} where the exponential was |A| > 1 or SE > 1); degenerate growing "
          f"exponentials returning ≈ 0 ± 0: {S['n_degenerate_growing_exp']} (|value| ≤ {S['degenerate_max_abs_value']:.1e}, "
          f"std ≤ {S['degenerate_max_se']:.1e}); named: {S['degenerate_named']}")
    print(f"[zne] runtime std / residual-scaled fit SE: median {S['runtime_std_over_residual_scaled_se']['median']:.3f} "
          f"(5–95 %: {S['runtime_std_over_residual_scaled_se']['p5']:.3f}–{S['runtime_std_over_residual_scaled_se']['p95']:.3f}); "
          f"t(1 dof) 68 % quantile = {T1DOF_68:.4f}")
    rows = build_rows(recs, lats, zd, model, fake_model_table())
    V = verdict(rows)
    Z0 = zero_controls(rows)
    SF = stabilizer_floor(rows)
    MR = model_ratios(rows)
    PP = pareto_points(rows)
    cost = {a: {"quantum_seconds": recs[a]["quantum_seconds"], "estimated_qpu_s": recs[a]["estimated_qpu_s"],
                "circuits": len(recs[a]["items"]), "qpu_s_per_circuit": recs[a]["quantum_seconds"] / len(recs[a]["items"]),
                "submitted_utc": pend[a]["timestamp"], "collected_utc": recs[a]["timestamp"],
                "usage_before_submission": {k: pend[a]["usage_before"].get(k) for k in
                                            ("usage_consumed_seconds", "usage_remaining_seconds", "usage_limit_seconds")},
                "usage_at_collection": {k: recs[a]["usage_after"].get(k) for k in
                                        ("usage_consumed_seconds", "usage_remaining_seconds", "usage_limit_seconds")},
                "resilience": recs[a]["resilience"], "zne_factors": recs[a]["zne_factors"], "shots": recs[a]["shots"]}
            for a in ARMS}
    calib = {"submission_snapshot": pend["raw"]["calibration"], "collection_snapshot": recs["raw"]["calibration"],
             "per_qubit_file": str(CAL_PATH.relative_to(ROOT)),
             "fake_fez_model_snapshot": json.loads((ROOT / "results" / "results.json").read_text())["metrics"]
             ["lattices"]["ball100"].get("noise")}
    lat_info = {name: {"n": L.n, "couplers": len(L.edges), "bulk_phys": L.phys[L.bulk], "signature": L.signature(),
                       "phys": L.phys, "path10_phys": [L.phys[i] for i in L.path10],
                       "stabilizer_weight": {str(k): (it["meta"]["stab"] or {}).get("weight")
                                             for it in pend["raw"]["items"] if it["meta"]["lattice"] == name
                                             for k in [it["meta"]["k"]]}}
                for name, L in lats.items()}
    out = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "backend": BACKEND, "jobs": JOBS,
           "target": {"eps": EPS_TARGET, "z95": Z95}, "consistency": chk, "cost": cost, "calibration": calib,
           "lattices": lat_info, "zne_diagnostics_summary": S, "verdict": V, "zero_controls": Z0,
           "stabilizer_floor": SF, "model_ratios": MR, "pareto_points": PP, "rows": rows,
           "zne_per_item": zd["per_item"], "bootstrap": {"B": args.bootstrap, "seed": args.seed}}
    OUT_JSON.write_text(json.dumps(jsonable(out), indent=1))
    cols = ["lattice", "n", "theta", "k", "obs", "arm", "referee", "referee_class", "certified", "informative", "value",
            "se", "se_runtime", "bias", "z", "total_error_95", "qpu_s_point", "qpu_s_to_target", "target_status",
            "model_cal_bias", "model_cal_reliable", "model_fakefez_bias", "value_reported", "value_refit", "se_refit",
            "runtime_extrapolator", "degenerate_growing_exp"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) and math.isfinite(r[c]) else r.get(c)) for c in cols})
    print(f"[out] {OUT_JSON.relative_to(ROOT)}, {OUT_CSV.relative_to(ROOT)}")
    for key, v in V.items():
        print(f"[verdict] {key}: wins {v['wins']}; none reaches 0.02 at {v['none_reaches_target']}; "
              + "; ".join(f"{a} median |bias| {p['median_abs_bias']:.3f} (met {p['n_met_at_4000']}/{p['n_points']}, "
                          f"reachable {p['n_reachable']})" for a, p in v["per_arm"].items()))
    if not args.no_figures:
        zne_curve_figure(rows, FIG_CURVES)
        redraw_pareto()
        print(f"[fig] {FIG_CURVES.relative_to(ROOT)}, results/pareto_bias_vs_cost.png (with device points)")
    print(f"[done] {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
