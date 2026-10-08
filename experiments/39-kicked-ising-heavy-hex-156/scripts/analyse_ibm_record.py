"""Offline analysis of a finished IBM record of experiment 39: no network, no IBM account, nothing submitted.

    uv run python scripts/analyse_ibm_record.py --job db3l144vf2bc73ctclkg --posthoc 0.8   # post-hoc referees, one θ_h
    uv run python scripts/analyse_ibm_record.py --job db3l144vf2bc73ctclkg                 # re-analysis + bootstrap + figures

Input: results/hardware/exp39-kicked-ising-156_<backend>_<JOB>.json (written by `hardware_run_ibm.py --job`: qubit-ordered
counts per item, the referee bundle attached at build time in `items[*].exact`, the analyse() output in `metrics`) and the
pending record next to it (the submitted graph). The graph is rebuilt from the record, never from a backend.

--posthoc θ  computes, on the record's graph, the stronger referees the hardware script's fast set left out: SPD for ⟨Z_b⟩
             at δ = 3·10⁻⁴ and 10⁻⁴ and for M at δ = 10⁻³, MPS χ = 128 (every site, every hardware step) and the exact
             per-site ⟨Z_q⟩ at k = 5 (light-cone statevectors). Cached in results/hardware/posthoc_referees_<sig>_th<θ>.json.
             They are reported next to the build-time classes and never replace them.
default      re-runs analysis.analyse_records on the stored counts and checks that it reproduces the record's `metrics`,
             adds shot-bootstrap 95 % CIs (B resamples of the 4 000 shots of every circuit, seeded) to every observable,
             plaquette mean, ZNE value and effective noise scale λ, compares with the fake_fez pre-registration (README §5.5,
             results/results.json), experiment 38's 21-qubit patch jobs and the post-hoc referees, and writes
             results/hardware/analysis_<JOB>.json plus the figures results/ibm_fez_*.png."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kicked_ising_156.analysis import analyse_records  # noqa: E402
from kicked_ising_156.baseline import exp38_baseline  # noqa: E402
from kicked_ising_156.device import ChipGraph  # noqa: E402
from kicked_ising_156.observables import NAMES, bits_from_counts, supports  # noqa: E402
from kicked_ising_156.referee import tkey  # noqa: E402

NAME = "exp39-kicked-ising-156"
HW = ROOT / "results" / "hardware"
POSTHOC_STEPS = [1, 2, 3, 4, 5, 6, 7, 10, 20]


def _load(job: str, backend: str) -> tuple[dict, dict, ChipGraph]:
    rec = json.loads((HW / f"{NAME}_{backend}_{job}.json").read_text())
    pend = json.loads((HW / f"{NAME}_pending_{job}.json").read_text())
    cg = ChipGraph.from_dict(pend["items"][0]["meta"]["graph"])
    return rec, pend, cg


# ------------------------------------------------------------------------------------------------ post-hoc referees
def posthoc(cg: ChipGraph, theta: float, out: Path, time_limit: float = 900.0) -> dict:
    from kicked_ising_156.lightcone import exact_values
    from kicked_ising_156.mps import run_mps
    from kicked_ising_156.spd import PauliSumW, evolve_series
    sup = supports(cg)
    res = {"signature": cg.signature(), "theta": theta, "steps": POSTHOC_STEPS, "spd": {}, "mps": {}, "sites_exact": {}}

    def save():
        out.write_text(json.dumps(res, indent=1, default=float))

    t = time.perf_counter()
    r = exact_values(cg, theta, 5, sup, all_sites=True, max_qubits=22)
    res["sites_exact"]["5"] = {"sites": r["sites"], "m": r["m"], "values": r["values"], "time_s": time.perf_counter() - t}
    print(f"[posthoc θ={theta}] per-site exact k=5: M = {r['m']:.6f} ({time.perf_counter() - t:.0f} s)", flush=True)
    save()
    jobs = [("z_bulk", [sup["z_bulk"]], 1, [3e-4, 1e-4]), ("m", [[q] for q in range(cg.n)], cg.n, [1e-3])]
    for name, sups, norm, deltas in jobs:
        res["spd"][name] = {}
        for d in deltas:
            r = evolve_series(PauliSumW.z_strings(cg.n, sups), cg.colours, theta, 20, d, max_terms=2_000_000,
                              time_limit=time_limit)
            vals = [v / norm for v in r["values"]]
            res["spd"][name][f"{d:g}"] = {"values": vals, "status": r["status"], "steps_done": r["steps_done"],
                                          "peak_terms": r["peak_terms"], "collapsed_at_step": r["collapsed_at_step"],
                                          "total_time_s": r["total_time_s"]}
            print(f"[posthoc θ={theta}] SPD {name} δ={d:g}: {r['status']}, {r['steps_done']} steps, "
                  f"peak {r['peak_terms']:,} terms, {r['total_time_s']:.0f} s"
                  + (f", k=20: {vals[19]:.4f}" if len(vals) >= 20 else ""), flush=True)
            save()
            if r["status"] != "ok":
                break
    r = run_mps(cg, theta, 128, POSTHOC_STEPS, {"z10": sup["z10"], "z17": sup["z17"]}, time_limit=3600.0)
    res["mps"]["128"] = {"status": r["status"], "total_time_s": r["total_time_s"],
                         "per_step": {k: {"z": v["z"], "z_bulk": v["z"][cg.bulk], "m": v["m"], "z10": v["strings"]["z10"],
                                          "z17": v["strings"]["z17"], "fidelity_estimate": v["fidelity_estimate"],
                                          "max_bond": v["max_bond"], "time_s": v["time_s"]}
                                      for k, v in r["per_step"].items()}}
    print(f"[posthoc θ={theta}] MPS χ=128: {r['status']}, {r['total_time_s']:.0f} s", flush=True)
    save()
    return res


# ------------------------------------------------------------------------------------------------ helpers
def _ci(a: np.ndarray) -> list[float]:
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [float(lo), float(hi)]


def _per_shot(counts: dict, cg: ChipGraph, checks: list[dict] | None) -> dict[str, np.ndarray]:
    spin = (1 - 2 * bits_from_counts(counts, cg.n).astype(np.int8)).astype(np.int8)
    out = {"z_bulk": spin[:, cg.bulk].astype(float), "m": spin.mean(axis=1),
           "z10": np.prod(spin[:, cg.path10], axis=1).astype(float),
           "z17": np.prod(spin[:, cg.cluster17], axis=1).astype(float)}
    if checks:
        out["plaquette_mean"] = np.mean([np.prod(spin[:, c["support"]], axis=1) * c["sign"] for c in checks], axis=0)
    return out


def _lam(dev, ref, model):
    if ref is None or model is None or not ref:
        return None
    rd, rm = np.asarray(dev, dtype=float) / ref, model / ref
    if not 0 < rm < 1:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = np.where((rd > 0) & (rd < 1), np.log(np.clip(rd, 1e-12, None)) / math.log(rm), np.nan)
    return lam


def _posthoc_load(sig: str) -> dict:
    out = {}
    for f in sorted(HW.glob(f"posthoc_referees_{sig}_th*.json")):
        d = json.loads(f.read_text())
        out[tkey(d["theta"])] = d
    return out


def _fake_fez() -> dict:
    """README §5.5's pre-registration on the fake_fez graph (results/results.json): per default-job label (signature
    stripped) the class, referee, calibration-model value and the fake rehearsal values."""
    R = json.loads((ROOT / "results" / "results.json").read_text())["metrics"]
    out = {"signature": R["graph"]["signature"], "n": R["graph"]["n"], "per_label": {}, "zne_model": R["zne_model"],
           "headline": R["headline"]}
    for lab in R["plan"]["default"]:
        out["per_label"][lab.split("_", 1)[1]] = R["predictions"][lab]
    return out


# ------------------------------------------------------------------------------------------------ analysis
def analyse(rec: dict, pend: dict, cg: ChipGraph, n_boot: int, seed: int) -> dict:
    items = rec["items"]
    M0 = rec["metrics"]
    sig = cg.signature()
    # ---- integrity: the record is the job that was submitted, on the graph that was submitted
    g_rec = rec["items"][0]["meta"]["graph"]
    integrity = {"signature_pending": pend["items"][0]["meta"]["graph"]["signature"], "signature_record": g_rec["signature"],
                 "signature_rebuilt": sig, "graph_identical_to_pending": g_rec == pend["items"][0]["meta"]["graph"],
                 "labels_identical_to_pending": [it["label"] for it in items] == pend["labels"],
                 "shots_per_circuit": sorted({sum(it["counts"].values()) for it in items}),
                 "bitstring_length": sorted({len(next(iter(it["counts"]))) for it in items}),
                 "physical_qubits_used": sorted(items[0]["physical_qubits"]),
                 "physical_qubits_identical_in_every_circuit": all(sorted(it["physical_qubits"]) == sorted(items[0]["physical_qubits"])
                                                                   for it in items),
                 "physical_qubits_equal_graph": sorted(items[0]["physical_qubits"]) == sorted(cg.phys),
                 "layout_n_moved": M0["layout"]["n_moved"], "swaps": sorted({it["swaps"] for it in items}),
                 "n_2q_equals_k_x_scale_x_couplers": all(it["n_2q"] == it["meta"]["k"] * it["meta"]["scale"] * len(cg.edges)
                                                         for it in items),
                 "depth_2q_equals_3_per_step": all(it["depth_2q"] == 3 * it["meta"]["k"] * it["meta"]["scale"] for it in items)}
    # ---- re-run the script's own analysis on the stored counts
    recs = [{"label": it["label"], "theta": it["meta"]["theta"], "k": it["meta"]["k"], "scale": it["meta"]["scale"],
             "counts": it["counts"], "exact": it["exact"], "n_2q": it["n_2q"]} for it in items]
    new = analyse_records(recs, cg, None, verbose=False)
    dmax = 0.0
    for lab, row in new["per_circuit"].items():
        old = M0["per_circuit"][lab]
        for n in NAMES:
            dmax = max(dmax, abs(row["device"][n] - old["device"][n]), abs(row["se"][n] - old["se"][n]))
        if "clifford_checks" in row:
            dmax = max(dmax, abs(row["clifford_checks"]["device_mean"] - old["clifford_checks"]["device_mean"]))
    for key, e in new["zne"].items():
        for n in NAMES:
            dmax = max(dmax, abs(e[n]["zne"] - M0["zne"][key][n]["zne"]))
    for a, b in zip(new["effective_noise_scale"], M0["effective_noise_scale"]):
        dmax = max(dmax, abs(a["noise_scale"] - b["noise_scale"]))
    integrity["reanalysis_max_abs_diff_vs_record_metrics"] = dmax
    # ---- per-shot arrays and the shot bootstrap (one resample index per circuit, shared by its observables)
    rng = np.random.default_rng(seed)
    shots, boot = {}, {}
    for it in items:
        chks = ((it["exact"] or {}).get("zstab") or {}).get("checks")
        arr = _per_shot(it["counts"], cg, chks)
        S = len(arr["m"])
        idx = rng.integers(0, S, size=(n_boot, S))
        shots[it["label"]] = arr
        boot[it["label"]] = {n: a[idx].mean(axis=1) for n, a in arr.items()}
    ph = _posthoc_load(sig)
    ff = _fake_fez()
    pc = new["per_circuit"]

    def ff_obs(lab, n):
        return (ff["per_label"].get(lab.split("_", 1)[1]) or {}).get("obs", {}).get(n)

    # ---- the comparison table: every (circuit, observable)
    table = []
    for it in items:
        lab = it["label"]
        row = pc[lab]
        th, k, sc = row["theta"], row["k"], row["scale"]
        for n in NAMES:
            po = row["per_obs"][n]
            f = ff_obs(lab, n) or {}
            e = {"label": lab, "theta": th, "k": k, "scale": sc, "n_cz": row["n_2q"], "observable": n,
                 "device": po["device"], "se": po["se"], "ci95": _ci(boot[lab][n]), "class": po["class"],
                 "referee": po["referee"], "referee_uncertainty": po["referee_uncertainty"],
                 "referee_source": po["referee_source"], "abs_err": po.get("abs_err"), "z_vs_referee": po.get("z_vs_referee"),
                 "spd": ((it["exact"]["observables"][n] or {}).get("spd") or {}).get("value"),
                 "mps32": ((it["exact"]["observables"][n] or {}).get("mps") or {}).get("value"),
                 "model_live": po["prediction"], "z_vs_model_live": po.get("z_vs_prediction"),
                 "fake_fez": {"graph": ff["signature"], "class": f.get("class"), "referee": f.get("referee"),
                              "model": f.get("model"), "fake_aer": f.get("fake_aer"), "fake_aer_se": f.get("fake_aer_se"),
                              "fake_stim": f.get("fake_stim"), "fake_stim_se": f.get("fake_stim_se")}}
            P = ph.get(tkey(th))
            if P is not None and k in (5, 10, 20):
                post = {}
                for d, r in (P["spd"].get(n) or {}).items():
                    if r["steps_done"] >= k:
                        post[f"spd_{d}"] = r["values"][k - 1]
                m128 = (P["mps"].get("128") or {}).get("per_step", {}).get(str(k))
                if m128:
                    post["mps128"] = m128[n]
                    post["mps128_fidelity"] = m128["fidelity_estimate"]
                e["posthoc"] = post
            table.append(e)
    # ---- Clifford checks, uniform control
    cliff = []
    for it in items:
        lab = it["label"]
        c = pc[lab].get("clifford_checks")
        if not c:
            continue
        f = (ff["per_label"].get(lab.split("_", 1)[1]) or {}).get("clifford") or {}
        lam = _lam(boot[lab]["plaquette_mean"], 1.0, c["prediction"])
        cliff.append({"label": lab, "k": pc[lab]["k"], "n_checks": c["n_checks"], "weights": c["weights"],
                      "device_mean": c["device_mean"], "se": c["se"], "ci95": _ci(boot[lab]["plaquette_mean"]),
                      "device_per_check": c["device_per_check"], "exact": 1.0, "model_live": c["prediction"],
                      "lambda": math.log(c["device_mean"]) / math.log(c["prediction"]), "lambda_ci95": _ci(lam),
                      "fake_fez": {"n_checks": f.get("n_checks"), "model": f.get("model"), "stim_sample": f.get("fake_stim"),
                                   "stim_sample_se": f.get("fake_stim_se")}})
    uni = None
    for it in items:
        u = pc[it["label"]].get("uniform_control")
        if u:
            a = np.asarray(cg.calib["readout_p01_p10"], dtype=float)
            off = a[:, 1] - a[:, 0]                          # P(0|1) − P(1|0): ⟨Z_q⟩ of a uniform state under readout
            z = np.asarray(pc[it["label"]]["all_z"])
            S = 4000
            beyond = [int(q) for q in np.where(np.abs(z) > 3 / math.sqrt(S))[0]]
            uni = {**u, "mean_z_ci95": _ci(boot[it["label"]]["m"]), "readout_offset_mean": float(off.mean()),
                   "corr_with_readout_offset": float(np.corrcoef(z, off)[0, 1]),
                   "sites_beyond_3se": [{"logical": q, "physical": cg.phys[q], "z": float(z[q]), "readout_offset": float(off[q]),
                                         "readout_error": float(cg.calib["readout"][q])} for q in beyond]}
    # ---- ZNE
    zne = {}
    for key, e in new["zne"].items():
        th, k = float(key.split("_k")[0]), int(key.split("_k")[1])
        lr = next(lab for lab, r in pc.items() if r["theta"] == th and r["k"] == k and r["scale"] == 1)
        lf = next(lab for lab, r in pc.items() if r["theta"] == th and r["k"] == k and r["scale"] == 3)
        zne[key] = {}
        for n in NAMES:
            zb = 1.5 * boot[lr][n] - 0.5 * boot[lf][n]
            pr, pf = pc[lr]["per_obs"][n]["prediction"], pc[lf]["per_obs"][n]["prediction"]
            fz = (ff["zne_model"].get(key) or {}).get(n) or {}
            zne[key][n] = {**e[n], "ci95": _ci(zb), "model_live_zne": (1.5 * pr - 0.5 * pf) if None not in (pr, pf) else None,
                           "fake_fez_model_zne": fz.get("zne")}
    # ---- effective noise scale: the record's λ (M, plaquettes) with bootstrap CIs, plus every other exact point
    lam_rows = []
    for x in new["effective_noise_scale"]:
        lab = next(lb for lb, r in pc.items() if abs(r["theta"] - x["theta"]) < 1e-9 and r["k"] == x["k"] and r["scale"] == 1)
        if x.get("from"):
            b = _lam(boot[lab]["plaquette_mean"], 1.0, x["retention_model"])
            obs = "plaquettes"
        else:
            b = _lam(boot[lab]["m"], pc[lab]["per_obs"]["m"]["referee"], pc[lab]["per_obs"]["m"]["prediction"])
            obs = "m"
        lam_rows.append({**x, "observable": obs, "in_record": True, "lambda_ci95": _ci(b[np.isfinite(b)]),
                         "boot_fraction_defined": float(np.isfinite(b).mean())})
    for lab, r in pc.items():
        for n in NAMES:
            po = r["per_obs"][n]
            if po["class"] != "exact" or not po["referee"] or po["prediction"] is None or abs(r["theta"] - math.pi / 2) < 1e-9:
                continue
            if n == "m" and r["scale"] == 1:
                continue                                      # already in the record's list
            rd, rm = po["device"] / po["referee"], po["prediction"] / po["referee"]
            b = _lam(boot[lab][n], po["referee"], po["prediction"])
            lam_rows.append({"theta": r["theta"], "k": r["k"], "scale": r["scale"], "observable": n, "in_record": False,
                             "retention_device": rd, "retention_model": rm,
                             "noise_scale": (math.log(rd) / math.log(rm)) if 0 < rd < 1 and 0 < rm < 1 else None,
                             "lambda_ci95": _ci(b[np.isfinite(b)]) if b is not None and np.isfinite(b).any() else None,
                             "boot_fraction_defined": float(np.isfinite(b).mean()) if b is not None else None})
    # ---- per-site view at k = 5 (exact per site from the post-hoc light cones) and readout's share of the loss
    sites = {}
    a = np.asarray(cg.calib["readout_p01_p10"], dtype=float)
    ro_f, ro_off = 1 - (a[:, 0] + a[:, 1]), a[:, 1] - a[:, 0]
    exp38_qubits = {}
    base = exp38_baseline(ROOT)
    for f in sorted((ROOT.parent / "38-ising-dynamics-trotter-utility" / "results" / "hardware").glob("ibm_ibm_*.json")):
        H = json.loads(f.read_text())
        exp38_qubits[H["job_id"]] = {"backend": H["backend"], "physical_qubits": H["physical_qubits"],
                                     "dd": H.get("dynamical_decoupling"),
                                     "m_ret_k5": {f"{r['theta']:.1f}": r["device"]["m"] / r["exact"]["m"] for r in H["rows"]
                                                  if r["steps"] == 5 and r["scale"] == 1},
                                     "ops_k5": next((c["ops"] for c in H["circuits"] if c["steps"] == 5), None),
                                     "depth_2q_k5": next((c["depth_2q"] for c in H["circuits"] if c["steps"] == 5), None),
                                     "duration_s_k5": next((c["duration_s"] for c in H["circuits"] if c["steps"] == 5), None)}
    for tk, P in ph.items():
        ex = np.asarray(P["sites_exact"]["5"]["sites"])
        lab = next(lb for lb, r in pc.items() if tkey(r["theta"]) == tk and r["k"] == 5 and r["scale"] == 1)
        dv = np.asarray(pc[lab]["all_z"])
        m_ro = float(np.mean(ro_f * ex + ro_off))
        d = {"m_exact": float(ex.mean()), "m_device": float(dv.mean()), "m_readout_only": m_ro,
             "retention": float(dv.mean() / ex.mean()), "retention_readout_only": m_ro / float(ex.mean()),
             "retention_after_readout": float(dv.mean() / m_ro),
             "slope_device_on_exact": float(dv @ ex / (ex @ ex)),
             "per_site_diff_quantiles": [float(v) for v in np.percentile(dv - ex, [5, 25, 50, 75, 95])],
             "same_qubits_as_exp38": {}}
        for job, q in exp38_qubits.items():
            if q["backend"] != rec["backend"]:
                continue
            L = [cg.phys.index(p) for p in q["physical_qubits"] if p in cg.phys]
            d["same_qubits_as_exp38"][job] = {"n_qubits_found": len(L), "exp39_retention": float(dv[L].mean() / ex[L].mean()),
                                              "exp38_retention": q["m_ret_k5"].get(f"{float(tk):.1f}")}
        sites[tk] = d
    # ---- the utility cell θ_h = 0.8, k = 20
    lab20 = next((lb for lb, r in pc.items() if abs(r["theta"] - 0.8) < 1e-9 and r["k"] == 20 and r["scale"] == 1), None)
    util = None
    if lab20:
        util = {}
        it20 = next(it for it in items if it["label"] == lab20)
        hl = ff["headline"].get("theta0.8_k20", {})
        for n in ("z_bulk", "m"):
            o = it20["exact"]["observables"][n]
            P = ph.get(tkey(0.8), {})
            util[n] = {"device_raw": pc[lab20]["per_obs"][n]["device"], "se_raw": pc[lab20]["per_obs"][n]["se"],
                       "ci95_raw": _ci(boot[lab20][n]), "device_zne": zne["0.8000_k20"][n]["zne"],
                       "se_zne": zne["0.8000_k20"][n]["se"], "ci95_zne": zne["0.8000_k20"][n]["ci95"],
                       "class": o["class"], "spd_record": o["spd"], "mps32_record": o["mps"],
                       "spd_posthoc": {d: r["values"][19] for d, r in (P.get("spd", {}).get(n) or {}).items()
                                       if r["steps_done"] >= 20},
                       "mps128_posthoc": ((P.get("mps", {}).get("128") or {}).get("per_step", {}).get("20") or {}).get(n),
                       "mps128_posthoc_fidelity": ((P.get("mps", {}).get("128") or {}).get("per_step", {}).get("20") or {}).get("fidelity_estimate"),
                       "model_live": pc[lab20]["per_obs"][n]["prediction"],
                       "fake_fez_graph": {k_: (hl.get(n) or {}).get(k_) for k_ in ("spd", "spd_delta", "spd_next", "mps", "mps_chi",
                                                                                   "mps_fidelity", "model")}}
    # ---- experiment 38 side by side (same θ_h, k, unfolded): ⟨Z_b⟩ error and M retention
    e38 = []
    for H in (base or {}).get("hardware", []):
        for r in H["rows"]:
            lab = next((lb for lb, w in pc.items() if abs(w["theta"] - r["theta"]) < 1e-9 and w["k"] == r["steps"]
                        and w["scale"] == r["scale"]), None)
            if lab is None:
                continue
            pm, pz = pc[lab]["per_obs"]["m"], pc[lab]["per_obs"]["z_bulk"]
            e38.append({"job": H["job_id"], "backend": H["backend"], "dd": H["dd"], "theta": r["theta"], "k": r["steps"],
                        "scale": r["scale"], "exp38_n_cz": r["n_2q"], "exp38_err_z_bulk": r["err_z_bulk"],
                        "exp38_m_retention": r["m_retention"], "exp39_n_cz": pc[lab]["n_2q"],
                        "exp39_class_m": pm["class"], "exp39_err_z_bulk": pz.get("abs_err"), "exp39_class_z_bulk": pz["class"],
                        "exp39_m_retention_vs_referee": pm["device"] / pm["referee"] if pm["referee"] else None})
    # ---- usage, calibration
    cal = cg.calib
    cz = np.asarray(list(cal["cz"].values()), dtype=float)
    usage = {"quantum_seconds": rec["quantum_seconds"], "estimated_qpu_s": rec["estimated_qpu_s"],
             "usage_consumed_s_at_submission": pend["usage_before"]["usage_consumed_seconds"],
             "usage_consumed_s_at_analysis": rec["usage_after"]["usage_consumed_seconds"],
             "usage_remaining_s_at_analysis": rec["usage_after"]["usage_remaining_seconds"],
             "usage_limit_s": rec["usage_after"]["usage_limit_seconds"],
             "submitted_utc": pend["timestamp"], "analysed_utc": rec["timestamp"]}
    calib = {"record_calibration": rec["calibration"], "pending_calibration_last_update": pend["calibration"]["last_update"],
             "kept_graph": {"n_qubits": cg.n, "n_couplers": len(cg.edges), "cz_error_median": float(np.median(cz)),
                            "cz_error_max": float(cz.max()), "readout_error_median": float(np.median(cal["readout"])),
                            "readout_error_max": float(np.max(cal["readout"])),
                            "t1_median_us": float(np.nanmedian(cal["t1"]) * 1e6), "t2_median_us": float(np.nanmedian(cal["t2"]) * 1e6)},
             "dropped": cg.dropped}
    return {"job_id": rec["job_id"], "backend": rec["backend"], "graph_signature": sig, "n_boot": n_boot, "seed": seed,
            "integrity": integrity, "usage": usage, "calibration": calib, "table": table, "clifford_checks": cliff,
            "uniform_control": uni, "zne": zne, "effective_noise_scale": lam_rows,
            "effective_noise_scale_median_record": M0["effective_noise_scale_median"], "per_site_k5": sites,
            "exp38_qubits": exp38_qubits, "utility_cell": util, "exp38_side_by_side": e38,
            "referee_class_counts": new["referee_class_counts"],
            "posthoc_available_thetas": sorted(ph)}


# ------------------------------------------------------------------------------------------------ figures
def figures(rec: dict, cg: ChipGraph, A: dict) -> list[str]:
    from kicked_ising_156 import plots
    bundle = json.loads((HW / f"referees_{cg.signature()}.json").read_text())
    ph = _posthoc_load(cg.signature())
    base = exp38_baseline(ROOT)
    hw38 = next((H["rows"] for H in (base or {}).get("hardware", []) if H["backend"] == rec["backend"] and not H.get("dd")), [])
    rbt = {}
    thetas = [tk for tk in sorted(bundle["referees"]["per_theta"]) if not bundle["referees"]["per_theta"][tk]["clifford"]]
    for tk in thetas:
        R = bundle["referees"]["per_theta"][tk]
        spd = {o: dict(v) for o, v in R["spd"].items()}
        mps = dict(bundle["mps"].get(tk, {}))
        P = ph.get(tk)
        if P:
            for o, v in P["spd"].items():
                spd.setdefault(o, {}).update(v)
            if "128" in P["mps"]:
                mps["128"] = P["mps"]["128"]
        dev = []
        for e in A["table"]:
            if tkey(e["theta"]) != tk:
                continue
            dev.append({"k": e["k"], "obs": e["observable"], "value": e["device"], "se": e["se"],
                        "kind": "raw" if e["scale"] == 1 else "folded"})
        for key, z in A["zne"].items():
            if key.startswith(tk):
                for o, v in z.items():
                    dev.append({"k": int(key.split("_k")[1]), "obs": o, "value": v["zne"], "se": v["se"], "kind": "zne"})
        tol = bundle["config"].get("lc_mps_tol", 0.01)
        rbt[tk] = {"K": 20, "spd": spd, "mps": mps, "lightcone": {k: v["values"] for k, v in R["lightcone"].items()},
                   "lightcone_mps": {k: {o: w["value"] for o, w in d.items() if w.get("status") == "ok" and w["error_bound"] <= tol}
                                     for k, d in (R.get("lightcone_mps") or {}).items()},
                   "model": bundle["predictions"].get(tk, {}).get("series", {}), "aer": {}, "hw_steps": [5, 10, 20],
                   "exp38_hw": [{"steps": r["steps"], "z_bulk": r["z_bulk"], "se_z_bulk": r["se_z_bulk"], "m": r["m"]}
                                for r in hw38 if abs(r["theta"] - float(tk)) < 1e-9 and r["scale"] == 1],
                   "device": dev}
    Mfig = {"graph_n": cg.n, "graph_label": f"{rec['backend']}, {cg.n} qubits (graph {cg.signature()}), job {rec['job_id']}",
            "referees_by_theta": rbt}
    out = []
    for o, fn in (("z_bulk", "ibm_fez_zbulk_vs_k.png"), ("m", "ibm_fez_magnetisation_vs_k.png")):
        plots.observable_grid(ROOT / "results" / fn, Mfig, thetas, o)
        out.append(fn)
    crow = []
    for c in A["clifford_checks"]:
        crow.append({"k": c["k"], "model": c["model_live"], "stim": None, "device": c["device_mean"], "device_se": c["se"],
                     "dimension": None, "prereg": c["fake_fez"]["model"]})
    pr = bundle["referees"]["per_theta"].get(tkey(math.pi / 2), {}).get("zstab", {})
    for k, z in pr.items():
        if z.get("dimension") == 0:
            crow.append({"k": int(k), "model": None, "stim": None, "dimension": 0})
    crow.sort(key=lambda r: r["k"])
    plots.clifford_checks(ROOT / "results" / "ibm_fez_clifford_checks.png", crow, cg.n,
                          title=f"Clifford checks on {rec['backend']} ({cg.n} qubits, job {rec['job_id']})",
                          model_label=f"calibration model, live calibration ({A['clifford_checks'][0]['n_checks']} checks)",
                          prereg_label=f"pre-registered on fake_fez ({A['clifford_checks'][0]['fake_fez']['n_checks']} checks, "
                                       "other graph)")
    out.append("ibm_fez_clifford_checks.png")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--backend", default="ibm_fez")
    ap.add_argument("--posthoc", type=float, default=None, help="compute the post-hoc referees for this θ_h and exit")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rec, pend, cg = _load(args.job, args.backend)
    if args.posthoc is not None:
        posthoc(cg, args.posthoc, HW / f"posthoc_referees_{cg.signature()}_th{args.posthoc:.3f}.json")
        return
    t0 = time.perf_counter()
    A = analyse(rec, pend, cg, args.bootstrap, args.seed)
    A["figures"] = figures(rec, cg, A)
    A["wall_s"] = time.perf_counter() - t0
    path = HW / f"analysis_{args.job}.json"
    path.write_text(json.dumps(A, indent=1, default=float))
    print(f"[{NAME}] integrity: {json.dumps(A['integrity'] | {'physical_qubits_used': len(A['integrity']['physical_qubits_used'])})}")
    print(f"[{NAME}] wrote {path.relative_to(ROOT)} and results/{', results/'.join(A['figures'])} ({A['wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
