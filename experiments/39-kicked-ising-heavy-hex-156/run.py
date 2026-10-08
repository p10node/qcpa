"""Experiment 39, laptop side: the full-chip kicked-Ising circuits of scripts/hardware_run_ibm.py on the fake_fez
device graph, every classical referee for them (Stim, light cone, sparse Pauli dynamics, MPS), the calibration-model
predictions, local noisy rehearsals (Stim at the Clifford points, Aer with the fake backend's noise on light cones),
experiment 38's 21-qubit baseline, results/results.json, the predictions table and the figures.

    uv run python run.py --quick        # < 2 min: θ_h ∈ {0.8, π/2}, k ∈ {5, 10}, cheap referee settings
    uv run python run.py                # full: every circuit of the --full hardware plan (README §4 for wall-clock)
The full run also writes results/referees_<graph signature>.json, which the hardware script's dry run on fake:fez
reads instead of recomputing the referees."""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from kicked_ising_156 import plots
from kicked_ising_156.baseline import exp38_baseline
from kicked_ising_156.circuits import is_clifford_angle
from kicked_ising_156.common import parse_args, write_results
from kicked_ising_156.device import chip_graph, subgraph, summary
from kicked_ising_156.noise import from_calibration, n_sx
from kicked_ising_156.observables import NAMES, zne_linear
from kicked_ising_156.plan import DEFAULT, FULL, build_bundle, label, plan_points, point_exact, save_bundle
from kicked_ising_156.referee import DEFAULTS, ladder_errors, tkey
from kicked_ising_156.rehearsal import aer_lightcone, aer_noise_ablation, stim_sampled

ROOT = Path(__file__).resolve().parent
HALF_PI = math.pi / 2
QUICK_CFG = {"spd_deltas_site": [1e-2, 3e-3], "spd_deltas_m": [1e-2], "spd_deltas_str": [1e-2], "mps_chis": [8],
             "ladder_k": 5, "lc_max_qubits": 16, "spd_time_limit": 30.0, "noisy_delta_site": 3e-3,
             "noisy_delta_m": 1e-2, "noisy_delta_str": 1e-2, "mps_time_limit": 60.0,
             "lc_mps_chi": 32, "lc_mps_max_qubits": 30}
FULL_CFG = {"lc_max_qubits": 22, "mps_time_limit": 2700.0, "mps_big_chi_thetas": [0.4, 0.8]}
REP_DELAY_S = 250e-6


def extra(p):
    p.add_argument("--fake", default="fake:fez", help="fake backend whose graph and calibration are used")
    p.add_argument("--sublattice", type=int, default=None, help="restrict to N qubits around the bulk (smoke tests)")
    p.add_argument("--shots", type=int, default=4000)
    p.add_argument("--no-mps", action="store_true")
    p.add_argument("--aer-shots", type=int, default=None)


def cost_factor(cg, theta, k, scale):
    cal = cg.calib
    dur = k * scale * (3 * (cal.get("cz_duration") or 84e-9) + n_sx(theta) * (cal.get("sx_duration") or 24e-9)) \
        + (cal.get("measure_duration") or 1.6e-6)
    return 1.0 + dur / REP_DELAY_S


def main():
    args = parse_args(__doc__.split("\n")[0], extra)
    t_start = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from qcore.hwjob import get_backend as hw_backend
    be = hw_backend(args.fake)
    cg = chip_graph(be)
    if args.sublattice:
        cg = subgraph(cg, args.sublattice)
    sig = cg.signature()
    gs = summary(cg)
    print(f"[run] {be.name}: graph {sig}, {cg.n} qubits, {len(cg.edges)} couplers, colour classes {gs['colour_sizes']}, "
          f"RCM bandwidth {cg.bandwidth}, bulk {cg.bulk} (physical {cg.phys[cg.bulk]})", flush=True)

    default_pts = plan_points(DEFAULT["thetas"], DEFAULT["steps"], DEFAULT["fold_thetas"], DEFAULT["fold_scale"])
    full_pts = plan_points(FULL["thetas"], FULL["steps"], FULL["fold_thetas"], FULL["fold_scale"], FULL["control_zero"])
    if args.quick:
        points = plan_points([0.8, HALF_PI], [5, 10], [0.8], 3)
        cfg = QUICK_CFG
    else:
        seen = set()
        points = []
        for p in full_pts + default_pts:
            key = (round(p["theta"], 6), p["k"], p["scale"])
            if key not in seen:
                seen.add(key)
                points.append(p)
        cfg = FULL_CFG
    cfg = {**DEFAULTS, **cfg}
    if args.no_mps:
        cfg["mps_chis"] = []
    print(f"[run] {len(points)} circuits ({'quick' if args.quick else 'full plan ∪ default plan'})", flush=True)

    # ---------------------------------------------------------------- referees + model predictions
    bundle = build_bundle(cg, points, cfg, with_mps=bool(cfg["mps_chis"]),
                          checkpoint=None if args.quick else out / f"checkpoint_{sig}.json")
    bpath = save_bundle(bundle, out / (f"referees_{sig}.json" if not args.quick else "referees_quick.json"))
    print(f"[run] referee bundle written to {bpath}", flush=True)
    noise = from_calibration(cg)
    ref = bundle["referees"]

    # ---------------------------------------------------------------- rehearsals
    t0 = time.perf_counter()
    stim_rows = {}
    for p in points:
        th = p["theta"]
        if not is_clifford_angle(th):
            continue
        zs = ref["per_theta"][tkey(th)]["zstab"][str(p["k"])]
        checks = zs["checks"] if len(zs["checks"]) <= 64 else None       # θ_h = 0: every single Z is a check
        r = stim_sampled(cg, noise, th, p["k"], p["scale"], args.shots, args.seed + p["k"], checks)
        stim_rows[label(sig, p)] = r
    t_stim = time.perf_counter() - t0
    aer_rows = {}
    t0 = time.perf_counter()
    aer_ks = [2] if args.quick else [2, 5]
    aer_shots = args.aer_shots or (500 if args.quick else 2000)
    cache_path = out / f"rehearsal_cache_{sig}.json"
    try:
        cache = json.loads(cache_path.read_text()) if not args.quick else {}
    except Exception:
        cache = {}
    for th in sorted({p["theta"] for p in points if not is_clifford_angle(p["theta"])}):
        if not args.quick and th not in (0.4, 0.8):
            continue
        aer_rows[tkey(th)] = {}
        for k in aer_ks:
            ckey = f"{tkey(th)}_{k}_{aer_shots}_{args.seed + k}"
            r = cache.get(ckey) or aer_lightcone(cg, be, th, k, aer_shots, args.seed + k)
            cache[ckey] = r
            if not args.quick:
                cache_path.write_text(json.dumps(cache))
            aer_rows[tkey(th)][str(k)] = r
            print(f"[run] Aer light-cone rehearsal θ={th:.2f} k={k}: ⟨Z_b⟩ = {r['z_bulk']:+.4f} ± {r['se_z_bulk']:.4f} "
                  f"({r['cone_qubits']} qubits, {r['method']}, {r['time_s']:.0f}s)", flush=True)
    t_aer = time.perf_counter() - t0
    ablation = []
    if not args.quick and not args.sublattice:
        ckey = f"ablation_{args.shots}_{args.seed}"
        ablation = cache.get(ckey) or aer_noise_ablation(subgraph(cg, 10), be, [0.4, 0.8], [5, 20], args.shots, args.seed)
        cache[ckey] = ablation
        cache_path.write_text(json.dumps(cache))
        for r in ablation:
            print(f"[run] noise ablation (10-qubit sub-graph) θ={r['theta']} k={r['k']}: M exact {r['m_exact']:.3f}, Pauli model "
                  f"{r['m_pauli_model']:.3f}, Aer+T1 {r['aer_with_T1']:.3f} (λ {r['aer_with_T1_lambda']}), Aer depolarising-only "
                  f"{r['aer_depolarising_only']:.3f} (λ {r['aer_depolarising_only_lambda']})", flush=True)

    # ---------------------------------------------------------------- predictions table
    dkeys = {(round(p["theta"], 6), p["k"], p["scale"]) for p in default_pts}
    table = {}
    for p in points:
        lab = label(sig, p)
        ex = point_exact(bundle, p)
        pred = ex.get("prediction_calibration_model") or {}
        row = {"theta": p["theta"], "k": p["k"], "scale": p["scale"], "n_rzz": p["k"] * p["scale"] * len(cg.edges),
               "in_default_job": (round(p["theta"], 6), p["k"], p["scale"]) in dkeys,
               "cost_factor": cost_factor(cg, p["theta"], p["k"], p["scale"]), "obs": {}}
        st = stim_rows.get(lab)
        for n in NAMES:
            r = ex["observables"][n]
            o = {"class": r["class"], "referee": r.get("value"), "uncertainty": r.get("uncertainty"), "source": r.get("source"),
                 "spd": (r.get("spd") or {}).get("value"), "spd_delta": (r.get("spd") or {}).get("delta"),
                 "spd_next": (r.get("spd") or {}).get("next_value"), "mps": (r.get("mps") or {}).get("value"),
                 "mps_chi": (r.get("mps") or {}).get("chi"), "mps_fidelity": (r.get("mps") or {}).get("fidelity_estimate"),
                 "model": pred.get(n), "model_unreliable": (pred.get("unreliable") or {}).get(n),
                 "model_raw": pred.get(f"{n}_raw")}
            if st is not None:
                o["fake_stim"], o["fake_stim_se"] = st[n], st[f"se_{n}"]
            a = aer_rows.get(tkey(p["theta"]), {}).get(str(p["k"])) if p["scale"] == 1 and n == "z_bulk" else None
            if a is not None:
                o["fake_aer"], o["fake_aer_se"] = a["z_bulk"], a["se_z_bulk"]
            row["obs"][n] = o
        if "zstab" in ex:
            zs = ex["zstab"]
            row["clifford"] = {"z_stabiliser_dimension": zs["dimension"], "n_checks": len(zs["checks"]),
                               "check_weights": sorted({len(c["support"]) for c in zs["checks"]}),
                               "model": pred.get("plaquette_mean"),
                               "fake_stim": st.get("plaquette_mean") if st else None,
                               "fake_stim_se": st.get("se_plaquette_mean") if st else None}
        table[lab] = row
    zne_model = {}
    for lab, row in table.items():
        if row["scale"] == 1:
            continue
        base = next(r for r in table.values() if r["theta"] == row["theta"] and r["k"] == row["k"] and r["scale"] == 1)
        e = {}
        for n in NAMES:
            v1, v3 = base["obs"][n]["model"], row["obs"][n]["model"]
            if v1 is not None and v3 is not None:
                se1 = math.sqrt(max(0.0, 1 - v1 ** 2) / args.shots) if n != "m" else 0.0
                se3 = math.sqrt(max(0.0, 1 - v3 ** 2) / args.shots) if n != "m" else 0.0
                z, s = zne_linear(v1, se1, v3, se3, 1, row["scale"])
                e[n] = {"raw": v1, "folded": v3, "zne": z, "zne_se_at_shots": s, "referee": base["obs"][n]["referee"],
                        "class": base["obs"][n]["class"]}
        zne_model[f"{row['theta']:.4f}_k{row['k']}"] = e

    # ---------------------------------------------------------------- ladder, baseline, headline
    lad = {tkey(th): ladder_errors(ref, bundle["mps"], th) for th in sorted({p["theta"] for p in points})
           if not is_clifford_angle(th)}
    base = exp38_baseline(ROOT)
    patch_vs_chip = {}
    if base:
        for tk, rec in base["laptop"].items():
            if tk in ref["per_theta"] and not ref["per_theta"][tk]["clifford"]:
                lc = ref["per_theta"][tk]["lightcone"]
                patch_vs_chip[tk] = {k: {"patch21_exact": rec["exact"][k], "chip_exact": {n: lc.get(k, {}).get("values", {}).get(n)
                                                                                       for n in ("z_bulk", "m")}}
                                     for k in rec["exact"] if k in lc}
    classes_default = {}
    classes_full = {}
    for lab, row in table.items():
        for n, o in row["obs"].items():
            if row["in_default_job"]:
                classes_default[o["class"]] = classes_default.get(o["class"], 0) + 1
            classes_full[o["class"]] = classes_full.get(o["class"], 0) + 1
    def qpu(pts):
        return 1.4 * sum(cost_factor(cg, p["theta"], p["k"], p["scale"]) for p in pts) * args.shots / 4000
    head = {"graph": {"n": cg.n, "couplers": len(cg.edges), "signature": sig, "dropped_couplers": gs["dropped_couplers"],
                      "dropped_qubits": gs["dropped_qubits"], "rcm_bandwidth": cg.bandwidth},
            "default_job": {"circuits": len(default_pts), "qpu_s_estimate": qpu(default_pts)},
            "full_job": {"circuits": len(full_pts), "qpu_s_estimate": qpu(full_pts)},
            "referee_classes_default_job": classes_default, "referee_classes_computed_points": classes_full}
    th8 = tkey(0.8)
    if th8 in ref["per_theta"]:
        L = lad.get(th8)
        if L and L["k"]:
            head["ladder_theta0.8"] = {"k": L["k"], "exact_z_bulk": L["exact"],
                                       "spd_max_err": {d: max(e for e in errs if e is not None) for d, errs in L["spd"].items()},
                                       "mps_err_at_kmax": {c: errs[-1] for c, errs in L["mps"].items()}}
        kmax = max(p["k"] for p in points)
        lab = label(sig, {"theta": 0.8, "k": kmax, "scale": 1})
        if lab in table:
            head[f"theta0.8_k{kmax}"] = {n: {kk: table[lab]["obs"][n][kk] for kk in ("class", "referee", "uncertainty", "spd",
                                                                                  "spd_delta", "spd_next", "mps", "mps_chi",
                                                                                  "mps_fidelity", "model")}
                                        for n in NAMES}
            if f"0.8000_k{kmax}" in zne_model:
                head[f"theta0.8_k{kmax}"]["zne_model"] = {n: v["zne"] for n, v in zne_model[f"0.8000_k{kmax}"].items()}
    head["clifford_checks"] = {lab: row["clifford"] for lab, row in table.items() if "clifford" in row}
    head["patch21_vs_chip_exact"] = patch_vs_chip

    # ---------------------------------------------------------------- figures + csv
    thetas_nc = [tkey(th) for th in sorted({p["theta"] for p in points}) if not is_clifford_angle(th)]
    hw = []
    if base:
        for H in base["hardware"]:
            if H["backend"] == "ibm_fez" and not H.get("dd"):
                hw = H["rows"]
                break
    rbt = {}
    for tk in thetas_nc:
        R = ref["per_theta"][tk]
        rbt[tk] = {"K": max(ref["steps"] + ref["ladder_steps"]),
                   "spd": R["spd"], "mps": bundle["mps"].get(tk, {}),
                   "lightcone": {k: v["values"] for k, v in R["lightcone"].items()},
                   "lightcone_mps": {k: {o: w["value"] for o, w in d.items() if w.get("status") == "ok"
                                         and w["error_bound"] <= cfg["lc_mps_tol"]}
                                     for k, d in (R.get("lightcone_mps") or {}).items()},
                   "model": bundle["predictions"].get(tk, {}).get("series", {}),
                   "aer": aer_rows.get(tk, {}), "hw_steps": sorted({p["k"] for p in points}),
                   "exp38_hw": [{"steps": r["steps"], "z_bulk": r["z_bulk"], "se_z_bulk": r["se_z_bulk"], "m": r["m"]}
                                for r in hw if abs(r["theta"] - float(tk)) < 1e-9 and r["scale"] == 1]}
    figs = {"graph_n": cg.n, "referees_by_theta": rbt}
    if thetas_nc:
        for o, fn in (("z_bulk", "zbulk_vs_k.png"), ("m", "magnetisation_vs_k.png"), ("z10", "z10_vs_k.png"),
                      ("z17", "z17_vs_k.png")):
            plots.observable_grid(out / fn, figs, thetas_nc, o)
        plots.ladder(out / "referee_ladder.png", {tk: lad[tk] for tk in thetas_nc if lad[tk]["k"]})
    crow = []
    tkc = tkey(HALF_PI)
    if tkc in ref["per_theta"]:
        for lab, row in table.items():
            if abs(row["theta"] - HALF_PI) < 1e-9 and "clifford" in row:
                c = row["clifford"]
                crow.append({"k": row["k"], "model": c["model"], "stim": c["fake_stim"], "stim_se": c["fake_stim_se"],
                             "dimension": c["z_stabiliser_dimension"]})
        crow.sort(key=lambda r: r["k"])
        plots.clifford_checks(out / "clifford_checks.png", crow, cg.n)
    plots.chip(out / "chip_graph.png", cg)
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "theta", "k", "scale", "in_default_job", "observable", "class", "referee", "uncertainty",
                    "spd", "spd_delta", "mps", "mps_chi", "mps_fidelity", "model", "model_unreliable_because", "fake_stim",
                    "fake_stim_se", "fake_aer", "fake_aer_se"])
        for lab, row in table.items():
            for n, o in row["obs"].items():
                w.writerow([lab, f"{row['theta']:.4f}", row["k"], row["scale"], row["in_default_job"], n, o["class"],
                            o["referee"], o["uncertainty"], o["spd"], o["spd_delta"], o["mps"], o["mps_chi"],
                            o["mps_fidelity"], o["model"], o.get("model_unreliable"), o.get("fake_stim"),
                            o.get("fake_stim_se"), o.get("fake_aer"), o.get("fake_aer_se")])

    ref_summary = {}
    for tk, R in ref["per_theta"].items():
        d = {"clifford": R["clifford"], "time_s": R.get("time_s")}
        if R["clifford"]:
            d["stim"] = R["stim"]
            d["z_stabilisers"] = {k: {"dimension": v["dimension"], "weights": v["weights"], "n_checks": len(v["checks"])}
                                  for k, v in R["zstab"].items()}
        else:
            d["lightcone"] = R["lightcone"]
            d["spd"] = {o: {dl: {kk: v[kk] for kk in ("status", "steps_done", "peak_terms", "collapsed_at_step", "total_time_s",
                                                      "dropped_l2_final")} | {"values_at_steps": {str(k): v["values"][k - 1]
                                                                                           for k in ref["steps"] + ref["ladder_steps"]
                                                                                           if k <= len(v["values"])}}
                            for dl, v in od.items()} for o, od in R["spd"].items()}
        ref_summary[tk] = d
    metrics = {"headline": head, "graph": cg.to_dict(), "graph_summary": gs, "cone_sizes": ref["cone_sizes"],
               "plan": {"default": [label(sig, p) for p in default_pts], "full": [label(sig, p) for p in full_pts],
                        "computed": [label(sig, p) for p in points]},
               "predictions": table, "zne_model": zne_model, "ladder": lad, "referees": ref_summary,
               "mps": bundle["mps"], "noise_model": bundle["noise_model"],
               "rehearsal": {"stim_sampled": stim_rows, "aer_lightcone": aer_rows, "shots": args.shots,
                             "noise_ablation_subgraph10": ablation},
               "exp38_baseline": base,
               "timing_s": {**bundle["timing_s"], "stim_rehearsal": t_stim, "aer_rehearsal": t_aer,
                            "this_run_total": time.perf_counter() - t_start,
                            "compute_including_checkpointed": {**bundle.get("compute_s_including_checkpointed", {}),
                                                               "aer_rehearsal": sum(r["time_s"] for d in aer_rows.values()
                                                                                    for r in d.values())}}}
    config = {"fake_backend": be.name, "quick": args.quick, "sublattice": args.sublattice, "shots": args.shots,
              "referee_config": cfg, "points": points, "aer_shots": aer_shots, "aer_steps": aer_ks}
    write_results(out, config, {"headline": head}, be.name, args.seed, t_start)
    payload = json.loads((out / "results.json").read_text())
    payload["metrics"] = metrics
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=float))
    print(f"[run] done in {time.perf_counter() - t_start:.0f} s; results in {out}/results.json", flush=True)


if __name__ == "__main__":
    main()
