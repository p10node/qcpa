"""Noisy warm-start QAOA: how much of the noiseless P(optimal) / P(feasible) survives depolarising + readout noise,
and how much ZNE (global unitary folding) and readout-error inversion recover. See README."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np

from qcore import get_backend
from noisy_wsqaoa.common import parse_args, write_results
from noisy_wsqaoa.problems import maxcut_problems, assignment_problems, stable_hash
from noisy_wsqaoa.qaoa import qaoa_circuit, product_state_circuit, optimize, optimize_fn, transfer_init
from noisy_wsqaoa.classical import uniform_sampling_baseline
from noisy_wsqaoa.noise_eval import evaluate_circuit, observables, noise_model, gate_probabilities
from noisy_wsqaoa.density_fast import make_density_backend
from noisy_wsqaoa.mitigation import fold_global
from noisy_wsqaoa.analysis import crossing, half_excess_crossing, ci

ARM_ID = {"standard": 1, "warm": 2, "product": 3}
AGG_KEYS = ["ratio_raw", "ratio_zne_lin_raw", "ratio_zne_rich_raw", "ratio_zne_lin_ri", "ratio_zne_rich_ri",
            "ratio_zne_rich_se", "ratio_shots_raw", "ratio_shots_ri",
            "p_opt_raw", "p_opt_shots_raw", "p_opt_shots_ri", "p_opt_zne_lin_ri", "p_opt_zne_rich_ri", "p_opt_zne_rich_se",
            "p_feas_raw", "p_feas_shots_raw", "p_feas_shots_ri", "p_feas_zne_lin_ri", "p_feas_zne_rich_ri",
            "purity", "p_opt_over_product", "p_opt_over_uniform", "p_opt_mit", "p_feas_mit"]


def iso_classes(problems):
    """Label MaxCut instances by isomorphism class within their group (n = 6 has only two cubic graphs, so seeded
    samples repeat; identical classes give identical QAOA numbers and shrink the effective sample size)."""
    import networkx as nx
    for grp in sorted({pb.group for pb in problems if pb.kind == "maxcut"}):
        reps = []
        for pb in [q for q in problems if q.group == grp]:
            g = nx.Graph(pb.info["edge_list"])
            k = next((i for i, r in enumerate(reps) if nx.is_isomorphic(g, r)), None)
            if k is None:
                reps.append(g); k = len(reps) - 1
            pb.info["iso_class"] = k


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True); self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def main():
    args = parse_args("Noisy warm-start QAOA", lambda p: (
        p.add_argument("--shots", type=int, default=2000),
        p.add_argument("--maxiter", type=int, default=100, help="COBYLA function-evaluation budget"),
        p.add_argument("--density-impl", default="fast", choices=["fast", "qcore"],
                       help="'fast' = exact subclass of qcore's density backend (see density_fast.py); 'qcore' = stock"),
        p.add_argument("--replot", action="store_true", help="only redraw the figures from an existing <out>/results.json")))
    t0 = time.perf_counter()
    out = Path(args.out)
    if args.replot:
        import json
        d = json.loads((out / "results.json").read_text()); agg = d["metrics"]["groups"]
        make_figures(out, agg, d["config"]["p1_list"], d["config"]["ps"], list(agg))
        print(f"figures redrawn from {out / 'results.json'}")
        return
    log = Log(out / "run.log")
    be = get_backend(args.backend, seed=args.seed)          # noiseless angle optimisation (statevector)
    scales = [1, 3, 5]; readouts = [0.0, 0.02]; p2_factor = 10.0
    if args.quick:
        n_values, per_n, n_assign, ps = [6, 8], 1, 1, [1]
        p1_list = [0.0, 1e-3, 1e-2, 1e-1]; maxiter = min(args.maxiter, 40)
        reopt = {"group": "maxcut_n6", "p": 1, "p1": 1e-2, "maxiter": 30}
    else:
        n_values, per_n, n_assign, ps = [6, 8, 10], 3, 3, [1, 2]
        p1_list = [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]; maxiter = args.maxiter
        reopt = {"group": "maxcut_n8", "p": 1, "p1": 1e-2, "maxiter": 100}
    config = {"n_values": n_values, "per_n": per_n, "n_assignment": n_assign, "ps": ps, "p1_list": p1_list,
              "p2_rule": "p2 = 10 * p1 (capped at 1)", "readouts": readouts, "zne_scales": scales,
              "zne_folding": "global C (C^dag C)^k", "shots": args.shots, "maxiter": maxiter,
              "optimiser": "COBYLA rhobeg 0.3 from linear-ramp init, noiseless", "noise_backend": "density",
              "density_impl": args.density_impl, "warm_eps": 0.1, "reopt": reopt, "bootstrap": "qcore.stats.bootstrap_ci, 2000 resamples"}
    log(f"backend (noiseless optimisation) = {be.name}; density impl = {args.density_impl}")

    problems = maxcut_problems(n_values, per_n, args.seed) + assignment_problems(n_assign, args.seed)
    iso_classes(problems)
    log(f"built {len(problems)} instances in {time.perf_counter() - t0:.1f}s")

    records, instances, circuits = [], [], {}
    for pb in problems:
        ti = time.perf_counter(); h = stable_hash(pb.name)
        uni = uniform_sampling_baseline(pb.energies, args.shots, pb.feas_mask)
        urng = np.random.default_rng([args.seed, h, 7])                   # equal-shot uniform control, seeded per instance
        draws = urng.integers(0, 2 ** pb.n, size=args.shots)
        uni["p_opt_shots"] = float(pb.opt_mask[draws].mean())
        if pb.feas_mask is not None:
            uni["p_feas_shots"] = float(pb.feas_mask[draws].mean())
        inst = {"name": pb.name, "group": pb.group, "kind": pb.kind, "n": pb.n, "emin": pb.emin, "emax": pb.emax,
                "info": pb.info, "warm": pb.warm.tolist(), "uniform": uni, "angles": {}}

        def rng_for(arm, p):
            return lambda i1, ir: np.random.default_rng([args.seed, h, ARM_ID[arm], p, i1, ir])

        runs = [("product", 0, None)]
        for arm in ("standard", "warm"):
            for p in ps:
                wv = pb.warm if arm == "warm" else None
                x, E, nfev, _ = optimize(be, pb.H, p, transfer_init(p), warm=wv, maxiter=maxiter, H_circ=pb.H_circ)
                inst["angles"][f"{arm}_p{p}"] = {"x": [float(v) for v in x], "energy": E, "nfev": nfev,
                                                 "ratio_noiseless": (pb.emax - E) / (pb.emax - pb.emin)}
                runs.append((arm, p, x))
        for arm, p, x in runs:
            circ = product_state_circuit(pb.warm) if arm == "product" else \
                qaoa_circuit(pb.H_circ, x[:p], x[p:], pb.warm if arm == "warm" else None)
            circuits[(pb.name, arm, p)] = circ
            recs = evaluate_circuit(circ, pb, p1_list, readouts, scales, args.shots, rng_for(arm, p), args.density_impl, p2_factor)
            for r in recs:
                r.update({"instance": pb.name, "group": pb.group, "arm": arm, "p": p,
                          "n_gates": len(circ.gates), "n_2q": circ.n_two_qubit_gates})
            records.extend(recs)
            if arm != "product":
                r0 = next(r for r in recs if r["p1"] == 0 and r["readout"] == 0)
                assert abs(r0["ratio_raw"] - inst["angles"][f"{arm}_p{p}"]["ratio_noiseless"]) < 1e-6, "density vs statevector mismatch"
        instances.append(inst)
        s = " ".join(f"{k}={v['ratio_noiseless']:.3f}" for k, v in inst["angles"].items())
        log(f"{pb.name}: noiseless ratios {s}  ({time.perf_counter() - ti:.1f}s, total {time.perf_counter() - t0:.0f}s)")

    # ------------------------------------------------ derived per-record quantities (relative to product state / uniform)
    by = {(r["instance"], r["arm"], r["p"], r["p1"], r["readout"]): r for r in records}
    uni_of = {i["name"]: i["uniform"] for i in instances}
    for r in records:
        prod = by[(r["instance"], "product", 0, r["p1"], r["readout"])]
        r["p_opt_over_product"] = r["p_opt_raw"] / prod["p_opt_raw"] if prod["p_opt_raw"] > 0 else None
        r["p_opt_over_uniform"] = r["p_opt_raw"] / uni_of[r["instance"]]["p_optimal"]
        r["p_opt_mit"] = clip01(r["p_opt_zne_rich_ri"])                       # readout inversion + Richardson ZNE, clipped
        if "p_feas_raw" in r:
            r["p_feas_mit"] = clip01(r["p_feas_zne_rich_ri"])

    # ------------------------------------------------ crossings per instance
    cross = []
    for inst in instances:
        name = inst["name"]; U = inst["uniform"]
        metrics = [("p_opt", "p_optimal")] + ([("p_feas", "p_feasible")] if inst["kind"] == "assignment" else [])
        for arm in ("standard", "warm"):
            for p in ps:
                for ro in readouts:
                    for m, ukey in metrics:
                        for kind in ("raw", "mit"):
                            key = f"{m}_{kind}"
                            a = [by[(name, arm, p, p1, ro)][key] for p1 in p1_list]
                            prod = [by[(name, "product", 0, p1, ro)][key] for p1 in p1_list]
                            cross.append({"instance": name, "group": inst["group"], "arm": arm, "p": p, "readout": ro,
                                          "metric": key, "vs": "product", **crossing(p1_list, a, prod)})
                            cross.append({"instance": name, "group": inst["group"], "arm": arm, "p": p, "readout": ro,
                                          "metric": key, "vs": "uniform", **crossing(p1_list, a, [U[ukey]] * len(p1_list))})
                            cross.append({"instance": name, "group": inst["group"], "arm": arm, "p": p, "readout": ro,
                                          "metric": key, "vs": "uniform_half_excess", **half_excess_crossing(p1_list, a, U[ukey])})
        for ro in readouts:
            for m, ukey in metrics:
                a = [by[(name, "product", 0, p1, ro)][f"{m}_raw"] for p1 in p1_list]
                cross.append({"instance": name, "group": inst["group"], "arm": "product", "p": 0, "readout": ro,
                              "metric": f"{m}_raw", "vs": "uniform", **crossing(p1_list, a, [U[ukey]] * len(p1_list))})
                cross.append({"instance": name, "group": inst["group"], "arm": "product", "p": 0, "readout": ro,
                              "metric": f"{m}_raw", "vs": "uniform_half_excess", **half_excess_crossing(p1_list, a, U[ukey])})

    # expected number of depolarising events at the crossing, sum_gates p_gate = p1 (N_1q + 10 N_2q): if the crossing is set by
    # the circuit's total error budget, this number is roughly constant across sizes and depths
    for c in cross:
        r0 = by[(c["instance"], c["arm"], c["p"], p1_list[0], readouts[0])]
        c["n_1q"], c["n_2q"] = r0["n_gates"] - r0["n_2q"], r0["n_2q"]
        c["error_budget_at_crossing"] = (c["p1_est"] * (c["n_1q"] + p2_factor * c["n_2q"])
                                         if c["p1_est"] is not None and c["p1_est"] > 0 else None)

    # ------------------------------------------------ aggregation per group (bootstrap CIs over instances)
    groups = sorted({i["group"] for i in instances}, key=lambda g: (g.startswith("assign"), len(g), g))
    agg = {}
    for gname in groups:
        names = [i["name"] for i in instances if i["group"] == gname]
        gi = [i for i in instances if i["group"] == gname]
        G = {"instances": names, "n_qubits": gi[0]["n"],
             "uniform": {k: ci([i["uniform"][k] for i in gi]) for k in gi[0]["uniform"]},
             "noiseless_ratio": {k: ci([i["angles"][k]["ratio_noiseless"] for i in gi]) for k in gi[0]["angles"]},
             "curves": {}, "crossings": {}}
        if gi[0]["kind"] == "maxcut":
            G["n_isomorphism_classes"] = len({i["info"]["iso_class"] for i in gi})
            G["classical"] = {"gw_ratio": ci([i["info"]["gw_ratio"] for i in gi]), "greedy_ratio": ci([i["info"]["greedy_ratio"] for i in gi]),
                              "gw_optimal_count": sum(i["info"]["gw_optimal"] for i in gi)}
        else:
            G["classical"] = {"greedy_cost_ratio": ci([i["info"]["greedy_cost_ratio"] for i in gi]),
                              "greedy_optimal_count": sum(i["info"]["greedy_optimal"] for i in gi),
                              "audit_argmin_optimal_count": sum(i["info"]["audit"]["argmin_cost_optimal"] for i in gi)}
        for arm, p in [("product", 0)] + [(a, p) for a in ("standard", "warm") for p in ps]:
            C = {}
            for ro in readouts:
                C[f"ro{ro}"] = {}
                for key in AGG_KEYS:
                    series = []
                    for p1 in p1_list:
                        vals = [by[(nm, arm, p, p1, ro)].get(key) for nm in names]
                        if all(v is None for v in vals):
                            series = None; break
                        series.append(ci(vals, seed=args.seed))
                    if series is not None:
                        C[f"ro{ro}"][key] = series
            G["curves"][f"{arm}_p{p}"] = C
        for c in cross:
            if c["group"] != gname:
                continue
            k = f"{c['arm']}_p{c['p']}|ro{c['readout']}|{c['metric']}|vs_{c['vs']}"
            e = G["crossings"].setdefault(k, {"p1_est": [], "status": [], "error_budget": []})
            e["p1_est"].append(c["p1_est"]); e["status"].append(c["status"]); e["error_budget"].append(c["error_budget_at_crossing"])
        for k, e in G["crossings"].items():
            v = [x for x in e["p1_est"] if x is not None]
            e["median_p1_est"] = float(np.median(v)) if v else None
            b = [x for x in e["error_budget"] if x is not None]
            e["median_error_budget"] = float(np.median(b)) if b else None
        agg[gname] = G

    # ------------------------------------------------ noise-aware re-optimisation check
    t_re = time.perf_counter(); reopt_rows = []
    nb = make_density_backend(args.density_impl, noise_model(reopt["p1"], p2_factor))
    for pb in [q for q in problems if q.group == reopt["group"]]:
        inst = next(i for i in instances if i["name"] == pb.name)
        for arm in ("standard", "warm"):
            p = reopt["p"]; wv = pb.warm if arm == "warm" else None
            x_fix = np.array(inst["angles"][f"{arm}_p{p}"]["x"])

            def f_noisy(x, pb=pb, wv=wv, p=p):
                return nb.expval(qaoa_circuit(pb.H_circ, x[:p], x[p:], wv), pb.H)

            def summary(x, pb=pb, wv=wv, p=p):
                c = qaoa_circuit(pb.H_circ, x[:p], x[p:], wv)
                noisy = observables(np.clip(np.real(np.diag(nb.density_matrix(c))), 0, None), pb)
                ideal = observables(np.abs(be.statevector(c)) ** 2, pb)
                return {"x": [float(v) for v in x], "noisy_ratio": noisy["ratio"], "noisy_p_opt": noisy["p_opt"],
                        "noiseless_ratio": ideal["ratio"], "noiseless_p_opt": ideal["p_opt"]}
            row = {"instance": pb.name, "arm": arm, "p": p, "p1": reopt["p1"], "fixed": summary(x_fix)}
            for init_name, x0 in (("from_noiseless_opt", x_fix), ("from_linear_ramp", transfer_init(p))):
                xr, _, nfev, _ = optimize_fn(f_noisy, x0, reopt["maxiter"])
                row[f"reopt_{init_name}"] = {**summary(xr), "nfev": nfev, "angle_shift": float(np.linalg.norm(xr - x_fix))}
            reopt_rows.append(row)
            log(f"reopt {pb.name} {arm}: fixed noisy ratio {row['fixed']['noisy_ratio']:.4f} P(opt) {row['fixed']['noisy_p_opt']:.4f} | "
                f"re-opt {row['reopt_from_noiseless_opt']['noisy_ratio']:.4f} / {row['reopt_from_noiseless_opt']['noisy_p_opt']:.4f} | "
                f"from ramp {row['reopt_from_linear_ramp']['noisy_ratio']:.4f} / {row['reopt_from_linear_ramp']['noisy_p_opt']:.4f}")
    reopt_summary = {}
    for arm in ("standard", "warm"):
        rows = [r for r in reopt_rows if r["arm"] == arm]
        reopt_summary[arm] = {k: ci(v, seed=args.seed) for k, v in {
            "fixed_noisy_ratio": [r["fixed"]["noisy_ratio"] for r in rows],
            "reopt_noisy_ratio": [r["reopt_from_noiseless_opt"]["noisy_ratio"] for r in rows],
            "reopt_ramp_noisy_ratio": [r["reopt_from_linear_ramp"]["noisy_ratio"] for r in rows],
            "fixed_noisy_p_opt": [r["fixed"]["noisy_p_opt"] for r in rows],
            "reopt_noisy_p_opt": [r["reopt_from_noiseless_opt"]["noisy_p_opt"] for r in rows],
            "reopt_ramp_noisy_p_opt": [r["reopt_from_linear_ramp"]["noisy_p_opt"] for r in rows],
            "delta_ratio": [r["reopt_from_noiseless_opt"]["noisy_ratio"] - r["fixed"]["noisy_ratio"] for r in rows],
            "delta_p_opt": [r["reopt_from_noiseless_opt"]["noisy_p_opt"] - r["fixed"]["noisy_p_opt"] for r in rows],
            "angle_shift": [r["reopt_from_noiseless_opt"]["angle_shift"] for r in rows]}.items()}
    log(f"re-optimisation check {time.perf_counter() - t_re:.1f}s")

    # ------------------------------------------------ runtime cross-check: fast subclass vs stock qcore density backend
    pb0 = problems[0]; key0 = (pb0.name, "warm", ps[0]); c0 = fold_global(circuits[key0], 3)
    nm = noise_model(1e-2, p2_factor)
    ta = time.perf_counter(); r_fast = make_density_backend("fast", nm).density_matrix(c0); ta = time.perf_counter() - ta
    tb = time.perf_counter(); r_ref = make_density_backend("qcore", nm).density_matrix(c0); tb = time.perf_counter() - tb
    xcheck = {"instance": pb0.name, "circuit": f"warm p={ps[0]} folded x3", "n_gates": len(c0.gates), "p1": 1e-2,
              "max_abs_diff": float(np.abs(r_fast - r_ref).max()), "t_fast_s": ta, "t_qcore_s": tb}
    log(f"fast-vs-qcore density check: max|diff| = {xcheck['max_abs_diff']:.2e}, {tb / ta:.1f}x faster")

    # ------------------------------------------------ figures
    make_figures(out, agg, p1_list, ps, groups)

    headline = headline_numbers(agg, p1_list, ps, groups)
    for k, v in headline.items():
        log(f"headline {k}: {v}")
    metrics = {"groups": agg, "reopt": {"rows": reopt_rows, "summary": reopt_summary}, "density_crosscheck": xcheck,
               "headline": headline}
    write_results(out, config, metrics, be.name, args.seed, t0, extra={"instances": instances, "records": records, "crossings": cross})
    log(f"wall-clock {time.perf_counter() - t0:.1f}s")


def headline_numbers(agg, p1_list, ps, groups):
    """A compact table of the numbers quoted in the README abstract (means over instances, readout 0 unless stated)."""
    H = {}
    for g in groups:
        G = agg[g]; cur = G["curves"]
        row = {"uniform_p_opt": G["uniform"]["p_optimal"]["mean"]}
        for arm in ["product_p0"] + [f"{a}_p{p}" for a in ("standard", "warm") for p in ps]:
            row[arm] = {"p_opt_raw": [c["mean"] for c in cur[arm]["ro0.0"]["p_opt_raw"]],
                        "ratio_raw": [c["mean"] for c in cur[arm]["ro0.0"]["ratio_raw"]],
                        "ratio_zne_rich": [c["mean"] for c in cur[arm]["ro0.0"]["ratio_zne_rich_ri"]],
                        "purity": [c["mean"] for c in cur[arm]["ro0.0"]["purity"]]}
            if "p_feas_raw" in cur[arm]["ro0.0"]:
                row[arm]["p_feas_raw"] = [c["mean"] for c in cur[arm]["ro0.0"]["p_feas_raw"]]
        row["crossing_median_p1"] = {k: v["median_p1_est"] for k, v in G["crossings"].items() if "|ro0.0|" in k and "_raw|" in k}
        H[g] = row
    H["p1_list"] = p1_list
    return H


def make_figures(out, agg, p1_list, ps, groups):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ARM_COL = {"standard": "#2a78d6", "warm": "#eb6834"}
    LS = {1: "-", 2: "--"}; MK = {1: "o", 2: "s"}
    x0 = p1_list[1] / 3 if len(p1_list) > 1 else 1e-4
    X = [x0 if v == 0 else v for v in p1_list]

    def xaxis(ax):
        ax.set_xscale("log"); ax.set_xticks(X); ax.set_xticklabels(["0"] + [f"{v:g}" for v in p1_list[1:]], fontsize=7)
        ax.minorticks_off(); ax.set_xlabel("1-qubit depolarising p1  (p2 = 10·p1)", fontsize=8); ax.grid(alpha=.25)

    def mean(series):
        return np.array([c["mean"] for c in series]), np.array([c["lo"] for c in series]), np.array([c["hi"] for c in series])

    title = {g: (f"MaxCut 3-regular, n = {g.split('_n')[1]}" if g.startswith("maxcut") else "Assignment 3×3 (9 qubits)") for g in groups}

    # Figure 1: P(opt) (and P(feas)) vs p1, readout 0
    panels = [(g, "p_opt") for g in groups] + [(g, "p_feas") for g in groups if g.startswith("assign")]
    nc = 3; nr = int(np.ceil(len(panels) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.4 * nr), squeeze=False)
    for ax, (g, m) in zip(axs.flat, panels):
        cur = agg[g]["curves"]
        for arm in ("standard", "warm"):
            for p in ps:
                y, lo, hi = mean(cur[f"{arm}_p{p}"]["ro0.0"][f"{m}_raw"])
                ax.plot(X, y, LS[p], marker=MK[p], ms=4, lw=1.6, color=ARM_COL[arm], label=f"{'WS-QAOA' if arm == 'warm' else 'QAOA |+⟩'} p={p}")
                ax.fill_between(X, lo, hi, color=ARM_COL[arm], alpha=.10, lw=0)
        y, lo, hi = mean(cur["product_p0"]["ro0.0"][f"{m}_raw"])
        ax.plot(X, y, "-.", color="#0b0b0b", lw=1.4, label="warm-start product state (no QAOA layer)")
        u = agg[g]["uniform"]["p_optimal" if m == "p_opt" else "p_feasible"]["mean"]
        ax.axhline(u, color="#8a8984", ls=":", lw=1.4, label="uniform sampling (exact)")
        ax.set_yscale("log"); ax.set_title(f"{title[g]} — {'P(optimal)' if m == 'p_opt' else 'P(feasible)'}", fontsize=9)
        xaxis(ax)
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", fontsize=8, frameon=False, bbox_to_anchor=(0.98, 0.04))
    fig.suptitle("Noiseless-optimised circuits evaluated under depolarising noise (readout 0); bands = bootstrap 95 % CI over instances", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out / "p_opt_vs_noise.png", dpi=150); plt.close(fig)

    # Figure 2: expectation ratio raw vs ZNE (rows p, columns groups)
    fig, axs = plt.subplots(len(ps), len(groups), figsize=(3.6 * len(groups), 3.2 * len(ps)), squeeze=False)
    for i, p in enumerate(ps):
        for j, g in enumerate(groups):
            ax = axs[i, j]; cur = agg[g]["curves"]
            for arm in ("standard", "warm"):
                c = cur[f"{arm}_p{p}"]["ro0.0"]
                ax.plot(X, mean(c["ratio_raw"])[0], "-", marker="o", ms=3.5, color=ARM_COL[arm], lw=1.6, label=f"{'WS-QAOA' if arm == 'warm' else 'QAOA |+⟩'} raw")
                ax.plot(X, mean(c["ratio_zne_rich_ri"])[0], "--", color=ARM_COL[arm], lw=1.4, label="  + ZNE Richardson (1,3,5)")
                ax.plot(X, mean(c["ratio_zne_lin_ri"])[0], ":", color=ARM_COL[arm], lw=1.4, label="  + ZNE linear")
            ax.plot(X, mean(cur["product_p0"]["ro0.0"]["ratio_raw"])[0], "-.", color="#0b0b0b", lw=1.3, label="warm-start product state")
            ax.axhline(agg[g]["uniform"]["mean_ratio"]["mean"], color="#8a8984", ls=":", lw=1.3, label="uniform sampling")
            ax.set_title(f"{title[g]}, p = {p}", fontsize=8.5); ax.set_ylabel("expectation ratio", fontsize=8); xaxis(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(out / "ratio_zne_vs_noise.png", dpi=150); plt.close(fig)

    # Figure 3: purity vs p1
    fig, axs = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.2), squeeze=False)
    for j, g in enumerate(groups):
        ax = axs[0, j]; cur = agg[g]["curves"]
        for arm in ("standard", "warm"):
            for p in ps:
                ax.plot(X, mean(cur[f"{arm}_p{p}"]["ro0.0"]["purity"])[0], LS[p], marker=MK[p], ms=3.5, color=ARM_COL[arm], lw=1.6,
                        label=f"{'WS-QAOA' if arm == 'warm' else 'QAOA |+⟩'} p={p}")
        ax.plot(X, mean(cur["product_p0"]["ro0.0"]["purity"])[0], "-.", color="#0b0b0b", lw=1.3, label="warm-start product state")
        ax.axhline(1 / 2 ** agg[g]["n_qubits"], color="#8a8984", ls=":", lw=1, label="maximally mixed 1/2^n")
        ax.set_yscale("log"); ax.set_title(title[g], fontsize=8.5); ax.set_ylabel("purity Tr ρ²", fontsize=8); xaxis(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(out / "purity_vs_noise.png", dpi=150); plt.close(fig)

    # Figure 4: mitigation at readout 0.02 (WS-QAOA p=1 and product state): P(opt) for MaxCut, P(feas) for the assignment
    # QUBO (its warm arms sit below uniform P(opt), and the product state's P(opt) ~ 6e-5 is below the 1/2000 shot resolution)
    fig, axs = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.2), squeeze=False)
    for j, g in enumerate(groups):
        ax = axs[0, j]; cur = agg[g]["curves"]; m = "p_feas" if g.startswith("assign") else "p_opt"
        for arm, col, lab in (("warm_p1", ARM_COL["warm"], "WS-QAOA p=1"), ("product_p0", "#0b0b0b", "product state")):
            c = cur[arm]["ro0.02"]
            ax.plot(X, mean(c[f"{m}_raw"])[0], "-", marker="o", ms=3.5, color=col, lw=1.6, label=f"{lab}: raw (readout 0.02)")
            ax.plot(X, mean(c[f"{m}_shots_ri"])[0], "--", color=col, lw=1.4, label=f"{lab}: readout-inverted, 2000 shots")
            ax.plot(X, mean(c[f"{m}_mit"])[0], ":", color=col, lw=1.6, label=f"{lab}: inverted + ZNE Richardson")
        u = agg[g]["uniform"]["p_feasible" if m == "p_feas" else "p_optimal"]["mean"]
        ax.axhline(u, color="#8a8984", ls=":", lw=1.2, label="uniform sampling")
        ax.set_yscale("log"); ax.set_title(f"{title[g]} — {'P(feasible)' if m == 'p_feas' else 'P(optimal)'}", fontsize=8.5)
        ax.set_ylabel("estimate", fontsize=8); xaxis(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82)); fig.savefig(out / "p_opt_mitigation.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
