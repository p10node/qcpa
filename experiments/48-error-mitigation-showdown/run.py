"""Experiment 48, laptop side (README §3–§5). Builds exactly the circuits scripts/hardware_run_ibm.py submits (same
lattices from the fake:fez coupling map and calibration, same observables) and computes:

  A lattices      21-qubit patch (experiment 38) + BFS balls of 50 / 100 qubits, outlier rule, Z-type stabilizers
  B referees      per (lattice, θ_h, k, observable): exact / Clifford (Stim) / light-cone / light-cone MPS / SPD+MPS,
                  each with its class; experiment 38's exact values cross-checked at 21 qubits
  C predictions   a Pauli noise model from the fake:fez calibration of the qubits used, propagated exactly through the
                  circuit by noisy sparse Pauli dynamics at every noise factor the arms need → per arm: value, bias,
                  SE at 4 000 shots, QPU seconds, QPU seconds to reach |bias| + 1.96 SE ≤ 0.02
  D table + verdict + QPU budget per arm (+ PEA learning caveat)
  E Sampler (fold) arm: circuits built and counted, not run
  F fake:fez rehearsal records (scripts/hardware_run_ibm.py --submit on fake:fez, 12-qubit hexagon) ingested and
    compared with the model; `--rehearse` runs them first
  G model δ-consistency at 21 qubits (full run)
  H figures, table.csv, results.json

    uv run python run.py --quick        # 21 qubits, k = 5, arms raw + zne, < 2 min
    uv run python run.py                # 21 / 50 / 100 qubits, k = 5, 10, all arms, MPS referees
    uv run python run.py --rehearse     # + the fake:fez rehearsals through the harness (≈ 10 min more)
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from mitigation_showdown import pipeline as PL
from mitigation_showdown import referees as RF
from mitigation_showdown.arms import ARMS, ESTIMATOR_ARMS, SECONDS_PER_4000_SHOT_CIRCUIT, pea_learning_estimate
from mitigation_showdown.circuits import device_circuit, observable_set, readout_cal_circuit
from mitigation_showdown.common import parse_args, write_results
from mitigation_showdown.lattices import Lattice, device_lattices
from mitigation_showdown.plots import cost_to_target, pareto, zne_curves
from mitigation_showdown.predict import EPS_TARGET, Z95

ROOT = Path(__file__).resolve().parent
EXP38 = ROOT.parent / "38-ising-dynamics-trotter-utility" / "results" / "results.json"
HW = ROOT / "results" / "hardware"
NAME = "exp48-mitigation"
MODEL_TOL = 0.01          # the noisy-SPD model counts as reliable where its noiseless value is within this of a certified referee


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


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
    if isinstance(o, np.integer):
        return int(o)
    return o


def extra(p):
    p.add_argument("--device", default="fake:fez", help="fake backend whose coupling map + calibration define the lattices")
    p.add_argument("--rehearse", action="store_true", help="run the fake:fez rehearsals (12-qubit hexagon) first")
    p.add_argument("--rehearsal-shots", type=int, default=2000)
    p.add_argument("--no-mps", action="store_true")
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")


# ============================================================================================ F rehearsal
def run_rehearsals(shots: int, seed: int, log) -> None:
    """Every arm through the harness on fake:fez at the 12-qubit hexagon (statevector Aer trajectories: ≈ 16 ms per
    shot at k = 5 on a loaded laptop; the 21-qubit patch costs ≈ 1.7 s per shot, i.e. hours per circuit)."""
    py = sys.executable
    script = str(ROOT / "scripts" / "hardware_run_ibm.py")
    plans = [("raw", ["--steps", "5", "10"], shots), ("trex", ["--steps", "5"], shots // 2),
             ("zne", ["--steps", "5"], shots // 2), ("pea", ["--steps", "5"], shots // 2),
             ("fold", ["--steps", "5", "10"], shots)]
    for arm, steps, sh in plans:
        cmd = [py, script, "--backend", "fake:fez", "--arm", arm, "--lattices", "12", *steps, "--submit",
               "--shots", str(sh), "--seed", str(seed)]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        log(f"  rehearsal {arm}: exit {r.returncode}, {time.perf_counter() - t0:.0f} s")
        if r.returncode:
            log(r.stderr[-1500:])


def ingest_rehearsals(lat_reports: dict, log) -> dict:
    out = {}
    for arm in ARMS:
        p = HW / arm / f"{NAME}_fake_fez_local.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        rows = (rec.get("metrics") or {}).get("rows", [])
        cmp = []
        for r in rows:
            L = lat_reports.get(r["lattice"])
            if L is None:
                continue
            byk = L["predictions"].get(tkey(r["theta"]), {})
            pred = (byk.get(r["k"]) or byk.get(str(r["k"])) or {}).get(r["obs"])
            if not pred:
                continue
            model_arm = "raw" if ARMS[arm].mode == "estimator" else arm     # local Estimator = raw (options ignored)
            pa = pred["arms"][model_arm]
            ref = r.get("referee")
            cmp.append({"lattice": r["lattice"], "theta": r["theta"], "k": r["k"], "obs": r["obs"], "arm": arm,
                        "rehearsal": r["value"], "rehearsal_se": r["se"], "referee": ref,
                        "model_arm": model_arm, "model_value": ref + pa["bias"] if ref is not None else pa["value"],
                        "z_rehearsal_vs_model": ((r["value"] - (ref + pa["bias"])) / r["se"]) if ref is not None and r["se"] else None,
                        "rehearsal_bias": None if ref is None else r["value"] - ref, "model_bias": pa["bias"]})
        out[arm] = {"record": str(p.relative_to(ROOT)), "shots": rec.get("shots"), "wall_s": rec.get("wall_s"),
                    "resilience": rec.get("resilience"), "zne_factors": rec.get("zne_factors"), "pea": rec.get("pea"),
                    "n_rows": len(rows), "comparison": cmp}
        if cmp:
            zs = [c["z_rehearsal_vs_model"] for c in cmp if c["z_rehearsal_vs_model"] is not None]
            log(f"  rehearsal {arm}: {len(cmp)} points vs model ({cmp[0]['model_arm']}): "
                f"median |z| = {np.median(np.abs(zs)) if zs else float('nan'):.2f}, max |z| = {np.max(np.abs(zs)) if zs else float('nan'):.2f}")
    return out


# ============================================================================================ B' exp38 hardware
EXP38_HW = ROOT.parent / "38-ising-dynamics-trotter-utility" / "results" / "hardware"


def exp38_hardware(reports: dict, steps, log) -> dict:
    """Experiment 38's real raw runs of the same 21-qubit circuits (ibm_fez, ibm_fez + XY4, ibm_marrakesh; read-only)
    re-analysed with this experiment's observables from their counts, against the raw-arm prediction of the Pauli
    model (fake:fez calibration of OUR embedding — different qubits and calibration date, so a sanity check of the
    model's scale, not a fit)."""
    from mitigation_showdown.analysis import mitigated_estimates
    L = reports.get("heavyhex21")
    if L is None or not EXP38_HW.exists():
        return {}
    lat = Lattice.from_dict(L["lattice"])
    out = {}
    for p in sorted(EXP38_HW.glob("ibm_ibm_*.json")):
        d = json.loads(p.read_text())
        tag = f"{d['backend']}{'+XY4' if d.get('dynamical_decoupling') else ''} ({d.get('job_id', p.stem)})"
        rows = []
        for r in d.get("rows", []):
            k = int(r["steps"])
            if r.get("scale") != 1 or k not in steps or abs(r["theta"] - 0.8) > 1e-9:
                continue
            obs = observable_set(lat, (L["stabilizers"].get(k) or L["stabilizers"].get(str(k)) or {}).get("string"))
            est = mitigated_estimates(r["counts"], obs["strings"], obs["names"], lat.n, lat.bulk, None)
            refk = L["referees"][tkey(0.8)][k]
            pk = L["predictions"][tkey(0.8)][k]
            for name, (v, se) in est.items():
                if name not in refk or name not in pk:
                    continue
                ref = refk[name]["value"]
                mb = pk[name]["arms"]["raw"]["bias"]
                rows.append({"k": k, "obs": name, "device": v, "se": se, "referee": ref, "device_bias": v - ref,
                             "model_raw_bias": mb, "z_device_vs_model": (v - ref - mb) / se if se else None,
                             "model_reliable": abs(pk[name]["E"]["ideal"] - ref) <= MODEL_TOL})
        out[tag] = {"record": str(p.relative_to(ROOT.parent)), "rows": rows}
        log(f"[B'] exp38 hardware {tag}: " + "; ".join(f"k={r['k']} {r['obs']} bias {r['device_bias']:+.3f}±{r['se']:.3f} "
                                                       f"(model {r['model_raw_bias']:+.3f})" for r in rows))
    return out


# ============================================================================================ H figures
EXAMPLES = [("heavyhex21", 0.8, 5, "zb"), ("heavyhex21", math.pi / 2, 5, "stab"), ("ball100", math.pi / 2, 10, "stab")]


def make_figures(rows: list[dict], reports: dict, out: Path) -> None:
    """Figures from the (JSON-normalised) table rows and lattice reports; `run.py --replot` redraws them from
    results/results.json without recomputing."""
    for r in rows:
        r["qpu_s_to_target"] = math.inf if r["qpu_s_to_target"] in ("inf", None) else r["qpu_s_to_target"]
        r["total_error_95"] = math.inf if r["total_error_95"] in ("inf", None) else r["total_error_95"]
    dev = HW / "analysis_ibm_fez.json"            # device points of the ibm_fez runs (scripts/analyse_hardware_offline.py)
    device = None
    if dev.exists():
        try:
            device = json.loads(dev.read_text()).get("pareto_points")
        except Exception:
            device = None
    pareto(rows, out / "pareto_bias_vs_cost.png", device=device)
    cost_to_target(rows, out / "cost_to_target.png")
    ex = []
    for lname, th, k, name in EXAMPLES:
        L = reports.get(lname)
        if not L:
            continue
        P = L["predictions"].get(tkey(th), {}).get(str(k), {}).get(name)
        ref = L["referees"].get(tkey(th), {}).get(str(k), {}).get(name)
        if P and ref:
            ex.append({"title": f"{lname} θ_h={th:.2f} k={k} {name} ({ref['class']})", "E": P["E"], "arms": P["arms"],
                       "referee": ref["value"]})
    if ex:
        zne_curves(ex, out / "zne_curves.png")


def replot(out: Path) -> None:
    d = json.loads((out / "results.json").read_text())["metrics"]
    make_figures(d["table"], d["lattices"], out)
    print(f"figures redrawn in {out}")


# ============================================================================================ main
def main():
    args = parse_args("Experiment 48: error-mitigation showdown, laptop side", extra)
    if args.replot:
        return replot(Path(args.out))
    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    warnings.simplefilter("ignore", DeprecationWarning)
    quick = args.quick
    sizes = args.sizes or ([21] if quick else [12, 21, 50, 100])
    steps = [5] if quick else [5, 10]
    thetas = [0.8, math.pi / 2]
    arms = ["raw", "zne"] if quick else list(ARMS)
    cfg = PL.Config(run_mps=not (quick or args.no_mps), lc_mps_chi=128 if quick else 256,
                    spd_max_terms=300_000 if quick else 2_000_000)
    log(f"[exp48] quick={quick} sizes={sizes} steps={steps} thetas={thetas} arms={arms} device={args.device}")

    from qcore.hwjob import get_backend as hw_backend
    be = hw_backend(args.device)
    lats, dev_info = device_lattices(be, sizes)
    log(f"[A] device {be.name}: kept {dev_info['n_kept']} of {dev_info['n_device_qubits']} qubits; dropped couplers "
        f"{[d['edge'] for d in dev_info['dropped']['couplers']]}, qubits {dev_info['dropped']['qubits']}, "
        f"outside component {dev_info['dropped']['outside_largest_component']}")
    if args.rehearse and not quick:
        log("[F] fake:fez rehearsals through the harness (12-qubit hexagon)")
        run_rehearsals(args.rehearsal_shots, args.seed, log)

    reports, rows = {}, []
    timing = {}
    for lat in lats:
        tl = time.perf_counter()
        obs_by_k = PL.observables_for(lat, steps)
        log(f"[A] {lat.name}: n={lat.n}, {len(lat.edges)} couplers, colours {[len(c) for c in lat.colours]}, bulk {lat.bulk} "
            f"(phys {lat.phys[lat.bulk]}), bandwidth {lat.bandwidth}, path10 {lat.path10}; stabilizers "
            + ", ".join(f"k={k}: " + (f"w{o['stab']['weight']} = {o['stab']['value']:+.0f}" if o["stab"] else "none")
                        for k, o in obs_by_k.items()))
        rep = {"signature": lat.signature(), "lattice": lat.to_dict(), "stabilizers": {str(k): o["stab"] for k, o in obs_by_k.items()},
               "referees": {}, "predictions": {}, "referee_runs": {}}
        for th in thetas:
            tr = time.perf_counter()
            ref = PL.referees_lattice(lat, th, steps, obs_by_k, cfg, log=log)
            rep["referee_runs"][tkey(th)] = ref.pop("_runs")
            rep["referees"][tkey(th)] = {k: v for k, v in ref.items()}
            log(f"[B] {lat.name} θ={th:.2f}: referees in {time.perf_counter() - tr:.1f} s: "
                + "; ".join(f"k={k}: " + ", ".join(f"{nm} {v['value']:+.4f} ({v['class']})" for nm, v in ref[k].items()
                                                    if not nm.startswith("_")) for k in steps))
            tp = time.perf_counter()
            pred = PL.predictions_lattice(lat, be, th, steps, obs_by_k, cfg, log=log)
            rep["noise"] = pred.pop("noise")
            pred.pop("time_s")
            rep.setdefault("spd_status", {})[tkey(th)] = pred.pop("spd_status")
            rep["predictions"][tkey(th)] = pred
            log(f"[C] {lat.name} θ={th:.2f}: model in {time.perf_counter() - tp:.1f} s (noise {rep['noise']})")
        timing[lat.name] = time.perf_counter() - tl
        reports[lat.name] = rep

        # ---------------- table rows (main lattices only)
        if lat.n == 12:
            continue
        for th in thetas:
            for k in steps:
                refk = rep["referees"][tkey(th)][k]
                pk = rep["predictions"][tkey(th)].get(k, {})
                for name in PL.OBS:
                    if name not in refk or name not in pk:
                        continue
                    rv, rc = refk[name]["value"], refk[name]["class"]
                    P = pk[name]
                    for a in arms:
                        pa = P["arms"][a]
                        row = {"lattice": lat.name, "n": lat.n, "theta": round(th, 4), "k": k, "obs": name, "arm": a,
                               "referee": rv, "referee_class": rc, "certified": rc in RF.CERTIFYING,
                               "informative": abs(rv) >= 0.05,
                               "model_reliable": (abs(P["E"]["ideal"] - rv) <= MODEL_TOL) if rc in RF.CERTIFYING else None,
                               "model_ideal": P["E"]["ideal"],
                               "model_ideal_minus_referee": P["E"]["ideal"] - rv, "model_delta": P["delta"],
                               "spd_collapsed": P["collapsed"], "raw_measured_mean": P["arms"]["raw"]["value"],
                               "bias": pa["bias"], "predicted_device_value": rv + pa["bias"], "se_4000": pa["se"],
                               "total_error_95": abs(pa["bias"]) + Z95 * pa["se"], "qpu_s_point": pa["qpu_s"],
                               "qpu_s_to_target": pa["qpu_s_to_target"], "extrapolator": pa["extrapolator"],
                               "readout_factor": P["R"]}
                        rows.append(row)

    # ============================================================== D verdict, budget
    verdict = {}
    for n in sorted({r["n"] for r in rows}):
        for k in steps:
            sel = [r for r in rows if r["n"] == n and r["k"] == k and r["certified"] and r["informative"]
                   and r["model_reliable"]]
            pts = sorted({(r["theta"], r["obs"]) for r in sel})
            winners = {}
            none_reach = []
            for pt in pts:
                cand = [(r["qpu_s_to_target"], r["arm"]) for r in sel if (r["theta"], r["obs"]) == pt]
                fin = [c for c in cand if math.isfinite(c[0])]
                if fin:
                    w = min(fin)[1]
                    winners[w] = winners.get(w, 0) + 1
                else:
                    none_reach.append(f"θ={pt[0]:.2f} {pt[1]}")
            per_arm = {}
            for a in arms:
                s = [r for r in sel if r["arm"] == a]
                if s:
                    per_arm[a] = {"median_abs_bias": float(np.median([abs(r["bias"]) for r in s])),
                                  "max_abs_bias": float(np.max([abs(r["bias"]) for r in s])),
                                  "frac_reaching_target": float(np.mean([math.isfinite(r["qpu_s_to_target"]) for r in s])),
                                  "median_qpu_s_to_target": float(np.median([r["qpu_s_to_target"] for r in s]))}
            uncert = sorted({f"θ={r['theta']:.2f} {r['obs']} ({r['referee_class']})" for r in rows
                             if r["n"] == n and r["k"] == k and not r["certified"]})
            unrel = sorted({f"θ={r['theta']:.2f} {r['obs']} (model {r['model_ideal']:+.3f} vs referee {r['referee']:+.3f})"
                            for r in rows if r["n"] == n and r["k"] == k and r["model_reliable"] is False})
            verdict[f"n{n}_k{k}"] = {"points": [f"θ={p[0]:.2f} {p[1]}" for p in pts], "wins": winners,
                                     "none_reaches_target": none_reach, "per_arm": per_arm,
                                     "uncertified_points": uncert, "model_unreliable_points": unrel}
            log(f"[D] n={n} k={k}: wins {winners}; none reaches 0.02 at {none_reach}; uncertified {uncert}; "
                f"model unreliable {unrel}")
    budget = {}
    for label, nlat, nk in (("default (21/50/100, k 5/10)", 3, 2), ("--small (21/50)", 2, 2), ("--full (k 5/10/20)", 3, 3)):
        nc = nlat * 2 * nk
        budget[label] = {a: ARMS[a].qpu_seconds(nc) if ARMS[a].mode == "estimator" else
                         SECONDS_PER_4000_SHOT_CIRCUIT * (nc * len(ARMS[a].factors) + 2 * nlat) for a in ARMS}
        budget[label]["four_estimator_jobs_without_pea"] = sum(budget[label][a] for a in ("raw", "trex", "zne"))
    budget["pea_learning"] = pea_learning_estimate(3 * 3)
    budget["pea_learning_small"] = pea_learning_estimate(3 * 2)
    log(f"[D] QPU budget: {json.dumps(budget['default (21/50/100, k 5/10)'])}; PEA learning (9 layers) ≈ "
        f"{budget['pea_learning']['total_shots']:,} shots ≈ {budget['pea_learning']['qpu_s_rule_of_thumb']:.0f} s by the rule (unvalidated)")

    # ============================================================== E Sampler arm (built, not run)
    fold_info = {}
    for lat in lats:
        if lat.n == 12:
            continue
        c3 = device_circuit(lat, 0.8, max(steps), be.num_qubits, fold=3, measure=True)
        n2 = sum(1 for inst in c3.data if inst.operation.num_qubits == 2 and inst.operation.name != "barrier")
        fold_info[lat.name] = {"circuits": 2 * len(thetas) * len(steps) + 2, "rzz_scale3_kmax": n2,
                               "qpu_s": SECONDS_PER_4000_SHOT_CIRCUIT * (2 * len(thetas) * len(steps) + 2)}
        _ = readout_cal_circuit(lat, be.num_qubits, 1)
    log(f"[E] fold arm (Sampler, not run): {fold_info}")

    # ============================================================== F rehearsal ingest
    rehearsal = ingest_rehearsals(reports, log) if not quick else {}

    # ============================================================== G δ-consistency (21 q)
    consistency = {}
    if not quick and 21 in sizes:
        # how much does the model's bias depend on the SPD truncation? coarse model (δ = 1e-3, Σ Z at 1e-2) vs the
        # main one (δ = 1e-4 where it fits the term budget) on the 21-qubit patch, where the referee is exact
        lat21 = next(L for L in lats if L.n == 21)
        obs21 = PL.observables_for(lat21, steps)
        c2 = PL.Config(model_delta_fine=1e-3, model_delta=1e-2, model_delta_sum=1e-2)
        p2 = PL.predictions_lattice(lat21, be, 0.8, steps, obs21, c2)
        for k in steps:
            for name in ("zb", "m", "stab"):
                main = reports[lat21.name]["predictions"][tkey(0.8)].get(k, {}).get(name)
                if name in p2.get(k, {}) and main:
                    b1 = {a: main["arms"][a]["bias"] for a in arms}
                    b2 = {a: p2[k][name]["arms"][a]["bias"] for a in arms}
                    consistency[f"k{k}_{name}"] = {"delta_main": main["delta"], "delta_coarse": p2[k][name]["delta"],
                                                   "bias_main": b1, "bias_coarse": b2,
                                                   "max_abs_diff": max(abs(b1[a] - b2[a]) for a in arms)}
        log("[G] model bias vs SPD truncation at 21 q (main vs coarse δ): "
            + ", ".join(f"{k} (δ {v['delta_main']:g} vs {v['delta_coarse']:g}): {v['max_abs_diff']:.4f}"
                        for k, v in consistency.items()))

    # ============================================================== exp38 cross-check
    x38 = {}
    if EXP38.exists() and 21 in sizes:
        e38 = json.loads(EXP38.read_text())["metrics"]["kicked_ising"]["per_theta"]
        for th in thetas:
            if tkey(th) in e38:
                for k in steps:
                    r = reports["heavyhex21"]["referees"][tkey(th)][k]
                    x38[f"{tkey(th)}_k{k}"] = {"zb_38": e38[tkey(th)]["exact"]["z_bulk"][k - 1], "zb_48": r["zb"]["value"],
                                               "m_38": e38[tkey(th)]["exact"]["m"][k - 1], "m_48": r["m"]["value"]}
        mx = max((max(abs(v["zb_38"] - v["zb_48"]), abs(v["m_38"] - v["m_48"])) for v in x38.values()), default=None)
        x38["max_abs_diff"] = mx
        log(f"[B] experiment 38 cross-check (21 q exact ⟨Z_b⟩, M): max |Δ| = {mx}")

    x38hw = exp38_hardware(reports, steps, log) if 21 in sizes else {}

    # ============================================================== H outputs
    if rows:
        with open(out / "table.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()})
        make_figures(jsonable(rows), jsonable(reports), out)
    wall = time.perf_counter() - t0
    timing["total_s"] = wall
    config = {"quick": quick, "sizes": sizes, "steps": steps, "thetas": thetas, "arms": arms, "device": args.device,
              "shots": cfg.shots, "eps_target": EPS_TARGET, "z95": Z95, "pipeline": cfg.__dict__,
              "observables": "every single Z (⟨Z_b⟩, M), weight-10 path string, Z-type Clifford stabilizer (if any)"}
    metrics = {"device": {"name": be.name, "rule": dev_info["rule"], "dropped": dev_info["dropped"],
                          "n_kept": dev_info["n_kept"]},
               "lattices": reports, "table": rows, "verdict": verdict, "budget": budget, "fold_arm": fold_info,
               "rehearsal": rehearsal, "model_delta_consistency": consistency, "exp38_crosscheck": x38,
               "exp38_hardware_raw": x38hw,
               "timing_s": timing}
    write_results(out, jsonable(config), jsonable(metrics), backend=f"{args.device} (calibration) + qcore aer/stim/quimb",
                  seed=args.seed, t0=t0)
    log(f"[H] done in {wall:.0f} s; {len(rows)} table rows")


if __name__ == "__main__":
    main()
