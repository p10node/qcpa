"""Simulated quantum annealing (path-integral Monte Carlo) vs SA, dSB, local search on the real objective and exact
solvers on one-hot / slack-penalty QUBOs and a penalty-free MaxCut control. See README."""
from __future__ import annotations
import time, zlib
import numpy as np

from qcore import get_backend
from qcore.stats import bootstrap_ci
from sqa_qubo.common import parse_args, write_results
from sqa_qubo import data, baselines, metrics, sqa, solvers

PENALTY = ["assignment", "setcover", "ordering"]
FAMILIES = PENALTY + ["maxcut"]


def h32(*key) -> int:
    return zlib.crc32(repr(key).encode()) & 0x7FFFFFFF


def ci(x):
    x = [v for v in x if v is not None]
    if not x:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m, lo, hi = bootstrap_ci(np.asarray(x, float))
    return {"mean": m, "lo": lo, "hi": hi, "n": len(x)}


def run_samplers(inst, cfg, sseed):
    """Every sampler gets the same number of single-variable Metropolis proposals / local-field evaluations per
    returned sample: B sweep-equivalents x N variables (SQA with P slices: B/P Monte Carlo steps)."""
    B, R = cfg["budget_sweeps"], cfg["reads"]
    out = {}
    for P in cfg["P"]:
        for T in cfg["T"]:
            out[f"SQA P={P} T={T}"] = sqa.sqa_sample(inst.qubo, R=R, P=P, T=T, steps=max(1, B // P), seed=sseed)
    Pg, Tg = cfg["global_cfg"]
    out[f"SQA P={Pg} T={Tg} +global"] = sqa.sqa_sample(inst.qubo, R=R, P=Pg, T=Tg, steps=max(1, B // (2 * Pg)),
                                                        seed=sseed, global_moves=True)
    out["SA-neal"] = solvers.sa_neal_sample(inst.qubo, R=R, sweeps=B, seed=sseed)
    out["SA-numpy"] = sqa.sa_numpy_sample(inst.qubo, R=R, chains=1, sweeps=B, seed=sseed)
    for P in cfg["P"]:
        out[f"SA-numpy x{P}"] = sqa.sa_numpy_sample(inst.qubo, R=R, chains=P, sweeps=max(1, B // P), seed=sseed)
    Rs = cfg["dsb_trajectories"]
    out["dSB"] = solvers.dsb_sample(inst.qubo, R=Rs, n_steps=max(1, B * R // Rs), seed=sseed)
    out["uniform"] = solvers.uniform_sample(inst.qubo, R, np.random.default_rng(h32("uniform", inst.name, sseed)))
    return out


def run_instance(inst, cfg, seed):
    t_inst = time.perf_counter()
    ex = baselines.exact(inst, cfg["milp_time_limit"])
    opt = ex["opt"]; e_opt = opt if inst.sense == "min" else -opt
    sseed = h32("solver", inst.name, seed)
    g, tg = baselines.greedy(inst)
    ls, tls = baselines.local_search(inst, g)
    row = {"name": inst.name, "family": inst.family, "size": inst.size, "n_qubits": inst.n_qubits, "lam": inst.lam,
           "qubo_scale": sqa.qubo_scale(inst.qubo.Q), "opt": opt, "exact": ex,
           "baselines": {"greedy": {"ratio": inst.ratio(inst.objective(g), opt), "time_s": tg},
                         "LS": {"ratio": inst.ratio(inst.objective(ls), opt), "time_s": tg + tls}},
           "samplers": {}}
    outs = run_samplers(inst, cfg, sseed)
    for name, o in outs.items():
        sc = metrics.score_samples(inst, o["samples"], o["energies"], opt, e_opt, np.random.default_rng(h32("repair", inst.name, name)))
        sc.update({"time_s": o["time_s"], "n_proposals": int(o["n_proposals"]), "n_samples": int(len(o["samples"]))})
        for k in ("acceptance", "slice_agreement"):
            if k in o:
                sc[k] = o[k]
        row["samplers"][name] = sc
    sqa_times = [row["samplers"][k]["time_s"] for k in row["samplers"] if k.startswith("SQA") and "global" not in k]
    t_budget = float(np.median(sqa_times))
    rr, info = baselines.random_restart_ls(inst, t_budget, np.random.default_rng(h32("rrls", inst.name, seed)))
    row["baselines"]["RR-LS"] = {"ratio": inst.ratio(inst.objective(rr), opt), "time_s": info["time_s"],
                                 "restarts": info["restarts"], "budget_s": t_budget}
    row["time_s"] = time.perf_counter() - t_inst
    best = max(row["samplers"], key=lambda k: row["samplers"][k]["ratio_repaired"])
    print(f"{inst.name:18s} q={inst.n_qubits:3d} opt={opt:g} ({ex['method']}, {ex['time_s']:.2f}s, optimal={ex['optimal']}) "
          f"greedy={row['baselines']['greedy']['ratio']:.3f} LS={row['baselines']['LS']['ratio']:.3f} "
          f"RR-LS={row['baselines']['RR-LS']['ratio']:.3f} SA-neal={row['samplers']['SA-neal']['ratio_repaired']:.3f} "
          f"best sampler {best}={row['samplers'][best]['ratio_repaired']:.3f} [{row['time_s']:.1f}s]", flush=True)
    return row


def budget_sweep(insts, cfg, seed, sqa_cfg):
    """SQA (headline config), SA-neal and SA-numpy at B/4, B, 4B sweep-equivalents on the given instances."""
    P, T = sqa_cfg
    res = []
    for inst in insts:
        ex = baselines.exact(inst, cfg["milp_time_limit"]); opt = ex["opt"]; e_opt = opt if inst.sense == "min" else -opt
        sseed = h32("budget", inst.name, seed)
        for mult in cfg["budget_mults"]:
            B = max(P, int(cfg["budget_sweeps"] * mult))
            runs = {"SQA": sqa.sqa_sample(inst.qubo, R=cfg["reads"], P=P, T=T, steps=B // P, seed=sseed),
                    "SA-neal": solvers.sa_neal_sample(inst.qubo, R=cfg["reads"], sweeps=B, seed=sseed),
                    f"SA-numpy x{P}": sqa.sa_numpy_sample(inst.qubo, R=cfg["reads"], chains=P, sweeps=B // P, seed=sseed)}
            for name, o in runs.items():
                sc = metrics.score_samples(inst, o["samples"], o["energies"], opt, e_opt, np.random.default_rng(h32("repair", inst.name, name, mult)))
                res.append({"name": inst.name, "family": inst.family, "mult": mult, "budget_sweeps": B, "solver": name,
                            "ratio_repaired": sc["ratio_repaired"], "ratio_raw": sc["ratio_raw"], "energy_ratio": sc["energy_ratio"],
                            "p_feasible_raw": sc["p_feasible_raw"], "time_s": o["time_s"]})
        print(f"budget sweep {inst.name}: " + " ".join(f"{r['solver']}@{r['mult']}={r['ratio_repaired']:.3f}" for r in res if r["name"] == inst.name), flush=True)
    return res


def aggregate(rows, cfg):
    sampler_names = list(rows[0]["samplers"])
    base_names = list(rows[0]["baselines"])
    agg = {}
    for fam in FAMILIES:
        rs = [r for r in rows if r["family"] == fam]
        if not rs:
            continue
        a = {"n_instances": len(rs), "sizes": sorted({r["size"] for r in rs}, key=lambda s: [r["n_qubits"] for r in rs if r["size"] == s][0]),
             "qubits": {s: float(np.mean([r["n_qubits"] for r in rs if r["size"] == s])) for s in {r["size"] for r in rs}},
             "exact": {"all_optimal": bool(all(r["exact"]["optimal"] for r in rs)), "max_time_s": max(r["exact"]["time_s"] for r in rs),
                       "mean_time_s": float(np.mean([r["exact"]["time_s"] for r in rs])), "method": sorted({r["exact"]["method"] for r in rs})},
             "samplers": {}, "baselines": {}, "by_size": {}}
        for sn in sampler_names:
            vals = [r["samplers"][sn] for r in rs]
            a["samplers"][sn] = {
                "ratio_repaired": ci([v["ratio_repaired"] for v in vals]),
                "ratio_raw": ci([v["ratio_raw"] for v in vals]),
                "n_with_feasible_raw": int(sum(v["ratio_raw"] is not None for v in vals)),
                "p_feasible_raw": ci([v["p_feasible_raw"] for v in vals]),
                "energy_ratio": ci([v["energy_ratio"] for v in vals]),
                "mean_ratio_repaired": ci([v["mean_ratio_repaired"] for v in vals]),
                "p_opt_repaired": float(np.mean([v["p_opt_repaired"] for v in vals])),
                "frac_instances_opt": float(np.mean([np.isclose(v["ratio_repaired"], 1.0) for v in vals])),
                "time_s": float(np.mean([v["time_s"] for v in vals])),
                "energy_below_opt_any": bool(any(v["energy_below_opt"] for v in vals)),
            }
            if "slice_agreement" in vals[0]:
                a["samplers"][sn]["slice_agreement"] = float(np.mean([v["slice_agreement"] for v in vals]))
        for bn in base_names:
            vals = [r["baselines"][bn] for r in rs]
            a["baselines"][bn] = {"ratio": ci([v["ratio"] for v in vals]), "time_s": float(np.mean([v["time_s"] for v in vals])),
                                  "frac_instances_opt": float(np.mean([np.isclose(v["ratio"], 1.0) for v in vals]))}
            if bn == "RR-LS":
                a["baselines"][bn]["restarts"] = float(np.mean([v["restarts"] for v in vals]))
        for s in a["sizes"]:
            rss = [r for r in rs if r["size"] == s]
            a["by_size"][s] = {"n_qubits": float(np.mean([r["n_qubits"] for r in rss])),
                               "exact_time_s": float(np.mean([r["exact"]["time_s"] for r in rss])),
                               "samplers": {sn: {"ratio_repaired": float(np.mean([r["samplers"][sn]["ratio_repaired"] for r in rss])),
                                                 "p_feasible_raw": float(np.mean([r["samplers"][sn]["p_feasible_raw"] for r in rss])),
                                                 "energy_ratio": float(np.mean([r["samplers"][sn]["energy_ratio"] for r in rss])),
                                                 "time_s": float(np.mean([r["samplers"][sn]["time_s"] for r in rss]))} for sn in sampler_names},
                               "baselines": {bn: {"ratio": float(np.mean([r["baselines"][bn]["ratio"] for r in rss])),
                                                  "time_s": float(np.mean([r["baselines"][bn]["time_s"] for r in rss]))} for bn in base_names}}
        agg[fam] = a
    return agg


def comparisons(rows, sqa_names, headline):
    """Paired (per-instance) differences with bootstrap CIs: SQA config minus comparator, on the repaired ratio,
    the raw-energy ratio and P(feasible raw); pooled over the penalty families and per family."""
    out = {}
    groups = {"penalty": [r for r in rows if r["family"] in PENALTY], **{f: [r for r in rows if r["family"] == f] for f in FAMILIES}}
    def get(r, name, metric):
        if name in r["samplers"]:
            return r["samplers"][name][metric]
        return r["baselines"][name]["ratio"]
    pairs = [(headline, c) for c in ["SA-neal", "SA-numpy", f"SA-numpy x{headline.split('P=')[1].split()[0]}", "dSB", "uniform", "LS", "RR-LS"]]
    pairs += [(s, "SA-neal") for s in sqa_names if s != headline]
    pairs += [(s, f"SA-numpy x{s.split('P=')[1].split()[0]}") for s in sqa_names if s != headline and "global" not in s]
    for a, b in pairs:
        key = f"{a} vs {b}"
        out[key] = {}
        for g, rs in groups.items():
            if not rs:
                continue
            d = {"ratio_repaired": metrics.paired_diff([get(r, a, "ratio_repaired") for r in rs], [get(r, b, "ratio_repaired") for r in rs])}
            if b in rs[0]["samplers"]:
                d["energy_ratio"] = metrics.paired_diff([get(r, a, "energy_ratio") for r in rs], [get(r, b, "energy_ratio") for r in rs])
                d["p_feasible_raw"] = metrics.paired_diff([get(r, a, "p_feasible_raw") for r in rs], [get(r, b, "p_feasible_raw") for r in rs])
            out[key][g] = d
    return out


def plots(agg, sens, headline, out_dir, budget=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(out_dir)
    # categorical slots (fixed order): SQA, QUBO samplers, real-objective baselines, null
    COL = {"sqa": "#2a78d6", "qubo": "#eb6834", "real": "#1baf7a", "null": "#8a8985"}
    INK, GRID = "#0b0b0b", "#e4e3df"
    Ph = headline.split("P=")[1].split()[0]
    rows = [(headline, "sqa", f"SQA ({headline[4:]})"), (f"SA-numpy x{Ph}", "qubo", f"SA, {Ph} decoupled chains"),
            ("SA-neal", "qubo", "SA (neal)"), ("SA-numpy", "qubo", "SA (numpy)"),
            ("dSB", "qubo", "dSB"), ("uniform", "null", "uniform + repair"), ("greedy", "real", "greedy"),
            ("LS", "real", "LS (from greedy)"), ("RR-LS", "real", "RR-LS (= SQA wall-clock)")]
    fams = [f for f in FAMILIES if f in agg]

    def style(ax):
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8)

    def legend(fig):
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=COL["sqa"], label="SQA (path-integral MC)"), Patch(color=COL["qubo"], label="classical QUBO samplers"),
                            Patch(color=COL["real"], label="real-objective baselines"), Patch(color=COL["null"], label="uniform null")],
                   loc="lower center", ncol=4, frameon=False, fontsize=8)

    for metric, fname, xlabel in [("ratio_repaired", "ratio_after_repair.png", "OPT / objective after repair (best of samples; 1 = optimal)"),
                                  ("p_feasible_raw", "p_feasible_raw.png", "P(raw sample feasible)"),
                                  ("energy_ratio", "energy_ratio.png", "QUBO ground energy / lowest sampled energy (penalty-landscape view)")]:
        fig, axes = plt.subplots(1, len(fams), figsize=(3.3 * len(fams), 3.6), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, fam in zip(axes, fams):
            ys = np.arange(len(rows))[::-1]
            for y, (key, grp, label) in zip(ys, rows):
                if key in agg[fam]["samplers"]:
                    c = agg[fam]["samplers"][key][metric]
                elif metric in ("ratio_repaired", "energy_ratio"):
                    c = agg[fam]["baselines"][key]["ratio"]              # feasible solutions: energy = objective
                else:
                    c = {"mean": 1.0, "lo": 1.0, "hi": 1.0}            # real-objective baselines are feasible by construction
                ax.barh(y, c["mean"], height=0.6, color=COL[grp])
                ax.errorbar(c["mean"], y, xerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], fmt="none", ecolor=INK, lw=1, capsize=2)
            ax.set_yticks(np.arange(len(rows))[::-1]); ax.set_yticklabels([r[2] for r in rows])
            ax.set_xlim(0, 1.05); ax.set_title(fam, fontsize=10, color=INK); style(ax); ax.minorticks_off()
        fig.supxlabel(xlabel, fontsize=9, color=INK, y=0.1)
        legend(fig)
        fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out / fname, dpi=130); plt.close(fig)

    # SQA sensitivity: ratio (after repair, best of samples) and raw QUBO-energy ratio vs T for each P
    fig, axes = plt.subplots(2, len(fams), figsize=(3.3 * len(fams), 5.6), sharey="row", squeeze=False)
    for row_i, (metric, ylab) in enumerate([("ratio_repaired", "OPT / objective after repair"), ("energy_ratio", "QUBO energy ratio (raw)")]):
        for ax, fam in zip(axes[row_i], fams):
            for P, col in zip(sorted(sens["P"]), [COL["sqa"], "#4a3aa7"]):
                cs = [agg[fam]["samplers"][f"SQA P={P} T={T}"][metric] for T in sens["T"]]
                ax.plot(sens["T"], [c["mean"] for c in cs], "-o", color=col, lw=2, ms=6, label=f"SQA P = {P}")
                ax.fill_between(sens["T"], [c["lo"] for c in cs], [c["hi"] for c in cs], color=col, alpha=0.12, lw=0)
            ax.axhline(agg[fam]["samplers"]["SA-neal"][metric]["mean"], color=COL["qubo"], ls="--", lw=1.5, label="SA (neal), same budget")
            if metric == "ratio_repaired":
                ax.axhline(agg[fam]["baselines"]["RR-LS"]["ratio"]["mean"], color=COL["real"], ls=":", lw=1.5, label="RR-LS, same wall-clock")
            ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(sens["T"]); ax.set_xticklabels([str(t) for t in sens["T"]])
            if row_i == 0:
                ax.set_title(fam, fontsize=10, color=INK)
            else:
                ax.set_xlabel("T (units of max |QUBO coefficient|)", fontsize=8)
            style(ax); ax.grid(axis="y", color=GRID, lw=0.8)
        axes[row_i][0].set_ylabel(ylab, fontsize=9)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out / "sqa_sensitivity.png", dpi=130); plt.close(fig)

    if budget:
        solv = sorted({b["solver"] for b in budget}, key=lambda s: (not s.startswith("SQA"), s))
        cols = {s: c for s, c in zip(solv, [COL["sqa"], COL["qubo"], "#4a3aa7"])}
        mults = sorted({b["mult"] for b in budget})
        fig, axes = plt.subplots(2, len(fams), figsize=(3.3 * len(fams), 5.2), sharey="row", squeeze=False)
        for row_i, (metric, ylab) in enumerate([("ratio_repaired", "OPT / objective after repair"), ("energy_ratio", "QUBO energy ratio (raw)")]):
            for ax, fam in zip(axes[row_i], fams):
                for s in solv:
                    m = [np.mean([b[metric] for b in budget if b["family"] == fam and b["solver"] == s and b["mult"] == k]) for k in mults]
                    ax.plot(mults, m, "-o", color=cols[s], lw=2, ms=6, label=f"SQA ({headline[4:]})" if s == "SQA" else s)
                ax.set_xscale("log", base=2); ax.minorticks_off(); ax.set_xticks(mults); ax.set_xticklabels([f"x{k:g}" for k in mults])
                style(ax); ax.grid(axis="y", color=GRID, lw=0.8)
                if row_i == 0:
                    ax.set_title(fam, fontsize=10, color=INK)
                else:
                    ax.set_xlabel("budget (x 4096 sweep-equivalents per sample)", fontsize=8)
            axes[row_i][0].set_ylabel(ylab, fontsize=9)
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out / "budget_sweep.png", dpi=130); plt.close(fig)


def main():
    def extra(p):
        p.add_argument("--budget", type=int, default=None, help="sweep-equivalents per sample (default 4096; quick 256)")
        p.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
    args = parse_args("SQA on penalty-QUBO landscapes", extra)
    from pathlib import Path as _Path
    _Path(args.out).mkdir(parents=True, exist_ok=True)   # figures are written before write_results creates the folder
    if args.replot:
        import json
        from pathlib import Path
        res = json.loads((Path(args.out) / "results.json").read_text())
        m = res["metrics"]
        plots(m["families"], {"P": res["config"]["P"], "T": res["config"]["T"]}, m["headline_sqa"], args.out, budget=res.get("budget_rows"))
        return
    t0 = time.perf_counter()
    be = get_backend(args.backend or "numpy", seed=args.seed)          # contract; no circuits are simulated here
    quick = args.quick
    cfg = {
        "sizes": data.QUICK_SIZES if quick else data.FULL_SIZES,
        "instance_seeds": [args.seed + k for k in range(2 if quick else 3)],
        "budget_sweeps": args.budget or (256 if quick else 4096),
        "reads": 32, "dsb_trajectories": 64,
        "P": [8, 32], "T": [0.01, 0.05, 0.2], "global_cfg": (32, 0.05),
        "gamma0": 3.0, "gamma1": 1e-3, "milp_time_limit": 10.0 if quick else 30.0,
        "budget_mults": [0.25, 1.0, 4.0],
        "equal_budget": "every QUBO sampler gets budget_sweeps x N single-variable proposals (Metropolis) or local-field "
                        "evaluations (dSB) per returned sample, reads samples each (dSB: 64 trajectories with n_steps scaled so "
                        "the total matches); SQA with P slices runs budget_sweeps/P Monte Carlo steps (with global moves: /2P); "
                        "uniform draws the same number of samples (reads) through the same repair; RR-LS gets the median SQA "
                        "wall-clock of the instance",
    }
    rows = []
    for fam in FAMILIES:
        for size in cfg["sizes"][fam]:
            for s in cfg["instance_seeds"]:
                rows.append(run_instance(data.make(fam, size, s), cfg, args.seed))
    agg = aggregate(rows, cfg)
    sqa_names = [k for k in rows[0]["samplers"] if k.startswith("SQA")]
    pen = [r for r in rows if r["family"] in PENALTY]
    sqa_means = {k: float(np.mean([r["samplers"][k]["ratio_repaired"] for r in pen])) for k in sqa_names}
    headline = max((k for k in sqa_names if "global" not in k), key=lambda k: sqa_means[k])
    comp = comparisons(rows, sqa_names, headline)

    # audit (<= 20 qubits)
    audit = []
    for inst in data.audit_instances(cfg["instance_seeds"]):
        ex = baselines.exact(inst, cfg["milp_time_limit"])
        a = metrics.audit(inst, ex["opt"], max_qubits=20)
        if a:
            audit.append(a)
    audit_summary = {f: {"n": sum(a["family"] == f for a in audit),
                         "minimiser_feasible_and_optimal": sum(a["all_minimisers_feasible"] and a["all_minimisers_optimal"] for a in audit if a["family"] == f),
                         "zero_penalty_implies_feasible": sum(a["zero_penalty_implies_feasible"] for a in audit if a["family"] == f),
                         "ground_energy_equals_opt": sum(a["ground_energy_equals_opt"] for a in audit if a["family"] == f),
                         "qubits": sorted({a["n_qubits"] for a in audit if a["family"] == f}),
                         "fraction_states_feasible": float(np.mean([a["fraction_states_feasible"] for a in audit if a["family"] == f]))}
                     for f in FAMILIES}
    print("audit:", audit_summary, flush=True)

    # budget sweep on the middle size of every family (smallest in quick mode)
    Ph = int(headline.split("P=")[1].split()[0]); Th = float(headline.split("T=")[1].split()[0])
    mid = [data.make(f, cfg["sizes"][f][len(cfg["sizes"][f]) // 2], s) for f in FAMILIES for s in cfg["instance_seeds"]] if not quick else \
          [data.make(f, cfg["sizes"][f][0], cfg["instance_seeds"][0]) for f in FAMILIES]
    bud = budget_sweep(mid, {**cfg, "budget_mults": cfg["budget_mults"] if not quick else [0.25, 1.0]}, args.seed, (Ph, Th))
    bud_agg = {}
    for fam in FAMILIES:
        for s in sorted({b["solver"] for b in bud}):
            for m in sorted({b["mult"] for b in bud}):
                v = [b["ratio_repaired"] for b in bud if b["family"] == fam and b["solver"] == s and b["mult"] == m]
                if v:
                    bud_agg.setdefault(fam, {}).setdefault(s, {})[str(m)] = {
                        "ratio_repaired": float(np.mean(v)),
                        "energy_ratio": float(np.mean([b["energy_ratio"] for b in bud if b["family"] == fam and b["solver"] == s and b["mult"] == m])),
                        "time_s": float(np.mean([b["time_s"] for b in bud if b["family"] == fam and b["solver"] == s and b["mult"] == m]))}

    sens = {"P": cfg["P"], "T": cfg["T"]}
    metrics_out = {"headline_sqa": headline, "sqa_mean_ratio_repaired_penalty": sqa_means, "families": agg,
                   "comparisons": comp, "audit": audit, "audit_summary": audit_summary,
                   "budget_sweep": {"instances": sorted({b["name"] for b in bud}), "sqa_config": [Ph, Th], "by_family": bud_agg}}
    plots(agg, sens, headline, args.out, budget=bud)
    cfg_out = {**cfg, "global_cfg": list(cfg["global_cfg"]), "sizes": {k: [list(v) if isinstance(v, tuple) else v for v in vs] for k, vs in cfg["sizes"].items()}}
    write_results(args.out, cfg_out, metrics_out, backend=be.name if hasattr(be, "name") else str(args.backend or "numpy"),
                  seed=args.seed, t0=t0, extra={"instances": rows, "budget_rows": bud})
    print(f"headline SQA config: {headline}; wall-clock {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
