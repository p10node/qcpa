"""Gaussian boson sampling for densest-k-subgraph at n <= 16. See README §7.

uv run python run.py [--quick] [--seed N] [--out results] [--reps R]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore.stats import bootstrap_ci

from gbs_subgraph.analysis import analyse
from gbs_subgraph.common import parse_args, write_results
from gbs_subgraph.graphs import FAMILIES, make_instances
from gbs_subgraph.timing import exact_solver_scan, hafnian_scan

EXACT_ARMS = ["uniform", "degree", "photon-mean", "gbs-marginal", "maxent-marginal", "gbs-pnr", "gbs-threshold"]
LS_ARMS = ["uniform-start", "gbs-start", "greedy-start"]
CONTROLS = ["maxent-marginal", "gbs-marginal", "photon-mean", "degree"]


class Log:
    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.f = open(out / "run.log", "w")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


N_BOOT = 2000


def ci(xs, seed):
    """Mean and 95 % bootstrap CI over instances (qcore.stats.bootstrap_ci)."""
    x = np.array([v for v in xs if v is not None and np.isfinite(v)], float)
    if x.size == 0:
        return None
    if x.size == 1 or np.ptp(x) == 0:
        return {"mean": float(x.mean()), "lo": float(x.min()), "hi": float(x.max()), "n": int(x.size)}
    m, lo, hi = bootstrap_ci(x, n_boot=N_BOOT, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": int(x.size)}


def ratio_ci(num, den, seed):
    """Ratio of sums sum(num)/sum(den) over instances with a bootstrap over instances."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    if num.size == 0 or abs(den.sum()) < 1e-12:
        return None

    def stat(ii):
        ii = ii.astype(int)
        d = den[ii].sum()
        return num[ii].sum() / d if abs(d) > 1e-12 else np.nan

    if num.size == 1:
        v = float(num.sum() / den.sum())
        return {"mean": v, "lo": v, "hi": v, "n": 1}
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(np.arange(num.size), size=num.size)) for _ in range(N_BOOT)], float)
    return {"mean": float(num.sum() / den.sum()), "lo": float(np.nanquantile(boots, 0.025)),
            "hi": float(np.nanquantile(boots, 0.975)), "n": int(num.size)}


def summarise(rows, S_grid, seed, sweep_factors):
    s = {"n_instances": len(rows), "n": sorted({r["n"] for r in rows}), "k": sorted({r["k"] for r in rows})}
    s["opt_edges"] = ci([r["opt_edges"] for r in rows], seed)
    s["n_optimal_sets"] = ci([r["n_optimal_sets"] for r in rows], seed)
    s["n_subsets"] = sorted({r["n_subsets"] for r in rows})
    s["greedy_ratio"] = ci([r["greedy_ratio"] for r in rows], seed)
    s["greedy_frac_optimal"] = float(np.mean([r["greedy_ratio"] >= 1 - 1e-12 for r in rows]))
    s["ilp_agrees_all"] = all(r["ilp_agrees"] for r in rows)
    s["ilp_time_s_max"] = float(max(r["ilp_time_s"] for r in rows))
    s["brute_time_s_max"] = float(max(r["brute_time_s"] for r in rows))
    s["arms"] = {}
    iS10 = S_grid.index(10) if 10 in S_grid else 1
    for a in EXACT_ARMS:
        rr = [r["arms"][a] for r in rows if a in r["arms"]]
        if not rr:
            continue
        s["arms"][a] = {
            "mean_ratio": ci([x["mean_ratio"] for x in rr], seed),
            "p_opt": ci([x["p_opt"] for x in rr], seed),
            "p_opt_over_uniform": ci([x["p_opt"] / r["arms"]["uniform"]["p_opt"] for x, r in zip(rr, rows)], seed),
            "best_ratio": [ci([x["best_ratio"][j] for x in rr], seed) for j in range(len(S_grid))],
            "p_best_opt": [ci([x["p_best_opt"][j] for x in rr], seed) for j in range(len(S_grid))],
            "beta": ci([x["beta"]["beta"] for x in rr], seed),
            "tv_vs_gbs": ci([r["tv_vs_gbs"][a] for r in rows], seed),
            "marginal_l1_vs_gbs": ci([r["arms_marginal_l1_vs_gbs"][a] for r in rows], seed),
        }
    s["local_search"] = {a: {"best_ratio": [ci([r["local_search"][a]["mean"][j] for r in rows], seed)
                                            for j in range(len(S_grid))],
                             "p_found_opt": [ci([r["local_search"][a]["p_found_opt"][j] for r in rows], seed)
                                             for j in range(len(S_grid))]} for a in LS_ARMS}
    s["per_shot"] = {a: [ci([r["per_shot"][a][j] for r in rows if a in r["per_shot"]], seed)
                         for j in range(len(S_grid))] for a in rows[0]["per_shot"]}
    # emulated device (Monte Carlo draws from the exact laws) vs the closed-form best-of-S: z-scores
    zs = []
    for r in rows:
        for a in r["mc_device"]:
            reps = r["mc_reps"]
            m = np.array(r["mc_device"][a]["mean"])
            sd = np.array(r["mc_device"][a]["sd"]) * np.sqrt(reps / max(reps - 1, 1))
            ex = np.array(r["arms"][a]["best_ratio"])
            ok = sd > 1e-9
            zs += list((m[ok] - ex[ok]) / (sd[ok] / np.sqrt(reps)))
    zs = np.array(zs)
    s["mc_check"] = {"cells": int(zs.size), "z_mean": float(zs.mean()) if zs.size else None,
                     "z_sd": float(zs.std()) if zs.size else None,
                     "frac_within_3se": float(np.mean(np.abs(zs) < 3)) if zs.size else None}
    # fraction of GBS's gain over uniform that each control reproduces (ratio of family sums, bootstrap over instances)
    s["explained"] = {}
    for c in CONTROLS:
        d = {}
        u = np.array([r["arms"]["uniform"]["mean_ratio"] for r in rows])
        g = np.array([r["arms"]["gbs-pnr"]["mean_ratio"] for r in rows])
        x = np.array([r["arms"][c]["mean_ratio"] for r in rows])
        d["mean_ratio"] = ratio_ci(x - u, g - u, seed)
        u10 = np.array([r["arms"]["uniform"]["best_ratio"][iS10] for r in rows])
        g10 = np.array([r["arms"]["gbs-pnr"]["best_ratio"][iS10] for r in rows])
        x10 = np.array([r["arms"][c]["best_ratio"][iS10] for r in rows])
        d["best_of_10"] = ratio_ci(x10 - u10, g10 - u10, seed)
        keep = [r for r in rows if r["arms"]["gbs-pnr"]["p_opt"] > 0 and r["arms"][c]["p_opt"] > 0]
        if keep:
            lu = np.log10([r["arms"]["uniform"]["p_opt"] for r in keep])
            lg = np.log10([r["arms"]["gbs-pnr"]["p_opt"] for r in keep])
            lx = np.log10([r["arms"][c]["p_opt"] for r in keep])
            d["log10_p_opt"] = ratio_ci(lx - lu, lg - lu, seed)
        s["explained"][c] = d
    # paired differences
    s["paired"] = {
        "gbs_minus_maxent_mean_ratio": ci([r["arms"]["gbs-pnr"]["mean_ratio"] - r["arms"]["maxent-marginal"]["mean_ratio"]
                                           for r in rows], seed),
        "gbs_minus_photon_mean_mean_ratio": ci([r["arms"]["gbs-pnr"]["mean_ratio"] - r["arms"]["photon-mean"]["mean_ratio"]
                                                for r in rows], seed),
        "gbs_minus_uniform_mean_ratio": ci([r["arms"]["gbs-pnr"]["mean_ratio"] - r["arms"]["uniform"]["mean_ratio"]
                                            for r in rows], seed),
        "threshold_minus_pnr_mean_ratio": ci([r["arms"]["gbs-threshold"]["mean_ratio"] - r["arms"]["gbs-pnr"]["mean_ratio"]
                                              for r in rows if "gbs-threshold" in r["arms"]], seed),
        "gbs_minus_ls_greedy_best": [ci([r["arms"]["gbs-pnr"]["best_ratio"][j] - r["local_search"]["greedy-start"]["mean"][j]
                                         for r in rows], seed) for j in range(len(S_grid))],
        "gbs_minus_ls_uniform_best": [ci([r["arms"]["gbs-pnr"]["best_ratio"][j] - r["local_search"]["uniform-start"]["mean"][j]
                                          for r in rows], seed) for j in range(len(S_grid))],
        "gbs_minus_photon_mean_best": [ci([r["arms"]["gbs-pnr"]["best_ratio"][j] - r["arms"]["photon-mean"]["best_ratio"][j]
                                           for r in rows], seed) for j in range(len(S_grid))],
    }
    sec = [r["sector"] for r in rows]
    s["sector"] = {kk: ci([x[kk] for x in sec], seed) for kk in
                   ("mean_photons", "c_times_smax", "P_N_eq_k", "P_cf_k", "collision_share_in_N_eq_k",
                    "P_outside_cf_k_sector", "shots_per_usable_sample", "P_collision_free_any_N")}
    s["proxy"] = {kk: ci([r[kk] for r in rows], seed) for kk in
                  ("spearman_haf2_edges_all", "spearman_haf2_edges_near_opt", "argmax_haf_ratio",
                   "frac_k_subsets_no_perfect_matching", "frac_optimal_sets_no_perfect_matching")}
    if "threshold" in rows[0]:
        th = [r["threshold"] for r in rows]
        s["threshold"] = {kk: ci([x[kk] for x in th], seed) for kk in
                          ("P_exactly_k_clicks", "P_at_least_k_clicks", "exact_k_mean_ratio", "exact_k_p_opt",
                           "mean_clicks_given_ge_k", "frac_ge_k_needing_shrink", "shrunk_mean_ratio", "shrunk_p_opt",
                           "uniform_shrunk_mean_ratio", "uniform_shrunk_p_opt")}
        s["threshold"]["shrunk_best_ratio"] = [ci([x["shrunk_best_ratio"][j] for x in th], seed) for j in range(len(S_grid))]
        s["threshold"]["uniform_shrunk_best_ratio"] = [ci([x["uniform_shrunk_best_ratio"][j] for x in th], seed)
                                                       for j in range(len(S_grid))]
        s["threshold"]["shrunk_minus_uniform_shrunk_mean_ratio"] = ci(
            [x["shrunk_mean_ratio"] - x["uniform_shrunk_mean_ratio"] for x in th], seed)
    if sweep_factors and "sweep" in rows[0]:
        sw = []
        for j, f in enumerate(sweep_factors):
            rr = [r["sweep"][j] for r in rows]
            row = {"factor": f}
            for kk in ("c_times_smax", "mean_photons", "P_N_eq_k", "P_cf_k", "collision_share_in_N_eq_k",
                       "P_outside_cf_k_sector", "shots_per_usable_sample", "pnr_tv_vs_default"):
                row[kk] = ci([x[kk] for x in rr], seed)
            if "threshold" in rr[0]:
                for kk in rr[0]["threshold"]:
                    row["thr_" + kk] = ci([x["threshold"][kk] for x in rr], seed)
            sw.append(row)
        s["sweep"] = sw
    tim = [r["timings"] for r in rows]
    s["timings"] = {kk: ci([t[kk] for t in tim if kk in t], seed) for kk in tim[0]}
    return s


# --------------------------------------------------------------------------- figures
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def figures(out: Path, fams: dict, per: list, S_grid, timing, ilp_rows, sweep_factors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [f for f in fams if f != "all"]
    # 1. best-of-S curves
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.6 * nrow), squeeze=False)
    series = [("uniform", "uniform", "arm"), ("degree", "degree-proportional", "arm"),
              ("photon-mean", "device <n_i>-proportional", "arm"), ("maxent-marginal", "max-ent, GBS marginals", "arm"),
              ("gbs-pnr", "GBS PNR (k photons)", "arm"), ("gbs-threshold", "GBS threshold (k clicks)", "arm"),
              ("uniform-start", "local search (random starts)", "ls"), ("greedy-start", "local search (greedy start)", "ls")]
    for ax, fam in zip(axes.ravel(), names):
        F = fams[fam]
        for i, (key, lab, kind) in enumerate(series):
            src = F["arms"].get(key, {}).get("best_ratio") if kind == "arm" else F["local_search"][key]["best_ratio"]
            if not src:
                continue
            m = [x["mean"] for x in src]
            ax.plot(S_grid, m, color=PAL[i], lw=2 if key == "gbs-pnr" else 1.5,
                    ls="-" if kind == "arm" else "--", label=lab, marker="o", ms=3)
        ps = F["per_shot"]["gbs-pnr"]
        ax.plot(S_grid, [x["mean"] for x in ps], color=PAL[4], lw=1.2, ls=":", label="GBS PNR per device shot")
        ax.set_xscale("log")
        ax.set_title(f"{fam} (n={','.join(map(str, F['n']))}, k={','.join(map(str, F['k']))}, "
                     f"{F['n_instances']} inst.)", fontsize=9, color=INK)
        ax.set_xlabel("samples / density evaluations S", fontsize=8, color=INK2)
        ax.set_ylabel("E[best density] / optimum", fontsize=8, color=INK2)
        ax.set_ylim(0.3, 1.02)
        _style(ax)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "best_of_S.png", dpi=110)
    plt.close(fig)

    # 2. mean density of one sample per family and arm
    fig, ax = plt.subplots(figsize=(11, 3.8))
    arms = ["uniform", "degree", "photon-mean", "gbs-marginal", "maxent-marginal", "gbs-pnr", "gbs-threshold"]
    labels = ["uniform", "degree", "device <n_i>", "succ. GBS marg.", "max-ent GBS marg.", "GBS PNR", "GBS threshold"]
    x = np.arange(len(names))
    wdt = 0.8 / len(arms)
    for i, a in enumerate(arms):
        vals = [fams[f]["arms"][a]["mean_ratio"] for f in names]
        m = np.array([v["mean"] for v in vals])
        err = np.array([[v["mean"] - v["lo"], v["hi"] - v["mean"]] for v in vals]).T
        ax.bar(x + (i - len(arms) / 2 + 0.5) * wdt, m, wdt * 0.9, color=PAL[i], label=labels[i],
               yerr=err, error_kw=dict(lw=0.8, ecolor=INK2))
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylabel("E[density of one sample] / optimum", fontsize=8, color=INK2)
    ax.set_ylim(0, 1)
    _style(ax)
    ax.legend(ncol=7, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "gain_decomposition.png", dpi=110)
    plt.close(fig)

    # 3. sensitivity to the squeezing scale
    if sweep_factors and "sweep" in fams["all"]:
        sw = fams["all"]["sweep"]
        fs = [r["factor"] for r in sw]
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for i, (kk, lab) in enumerate([("P_cf_k", "P(collision-free, N = k)"), ("P_N_eq_k", "P(N = k), any collisions"),
                                       ("collision_share_in_N_eq_k", "collision share of N = k"),
                                       ("thr_P_exactly_k_clicks", "P(exactly k clicks)"),
                                       ("thr_P_at_least_k_clicks", "P(>= k clicks)")]):
            if kk in sw[0]:
                axs[0].plot(fs, [r[kk]["mean"] for r in sw], color=PAL[i], marker="o", ms=4, lw=1.5, label=lab)
        axs[0].set_xscale("log", base=2)
        axs[0].set_xlabel("<N> / k", fontsize=8, color=INK2)
        axs[0].set_ylabel("probability (mean over all instances)", fontsize=8, color=INK2)
        axs[0].legend(fontsize=7, frameon=False)
        _style(axs[0])
        pnr = fams["all"]["arms"]["gbs-pnr"]["mean_ratio"]["mean"]
        axs[1].axhline(pnr, color=PAL[4], lw=1.5, label="GBS PNR, k photons (c-independent)")
        for i, (kk, lab) in enumerate([("thr_exact_k_mean_ratio", "GBS threshold, exactly k clicks"),
                                       ("thr_shrunk_mean_ratio", ">= k clicks + greedy shrink"),
                                       ("thr_uniform_shrunk_mean_ratio", "uniform, same size + same shrink")]):
            if kk in sw[0]:
                axs[1].plot(fs, [r[kk]["mean"] for r in sw], color=PAL[[5, 6, 0][i]], marker="o", ms=4, lw=1.5, label=lab)
        axs[1].axhline(fams["all"]["arms"]["uniform"]["mean_ratio"]["mean"], color=PAL[0], lw=1, ls=":",
                       label="uniform k-subset")
        axs[1].set_xscale("log", base=2)
        axs[1].set_xlabel("<N> / k", fontsize=8, color=INK2)
        axs[1].set_ylabel("E[density of one sample] / optimum", fontsize=8, color=INK2)
        axs[1].legend(fontsize=7, frameon=False)
        _style(axs[1])
        fig.tight_layout()
        fig.savefig(out / "sensitivity.png", dpi=110)
        plt.close(fig)

    # 4. wall-clock
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tser = [("power_trace", "one hafnian, power-trace (BGQ 2019)"), ("subset_dp_all", "all 2^n principal hafnians (subset DP)"),
            ("bruteforce", "one hafnian, matching enumeration"), ("threshold_all", "all 2^n click probabilities"),
            ("pnr_all", "all 2^n PNR collision-free probabilities")]
    for i, (kk, lab) in enumerate(tser):
        if timing.get(kk):
            ax.plot([r["n"] for r in timing[kk]], [r["s"] for r in timing[kk]], color=PAL[i], marker="o", ms=4, lw=1.5, label=lab)
    if ilp_rows:
        ax.plot([r["n"] for r in ilp_rows], [r["ilp_s"] for r in ilp_rows], color=PAL[5], marker="s", ms=5, lw=1.5,
                label="HiGHS ILP, densest 8-subgraph of G(n, 0.3) (hollow: 60 s limit, not proven)")
        lim = [r for r in ilp_rows if not r["ilp_optimal"]]
        ax.plot([r["n"] for r in lim], [r["ilp_s"] for r in lim], ls="none", marker="s", ms=7, mfc="white",
                mec=PAL[5], mew=1.5)
        en = [r for r in ilp_rows if "enum_s" in r]
        ax.plot([r["n"] for r in en], [r["enum_s"] for r in en], color=PAL[6], marker="^", ms=5, lw=1.5,
                label="enumerate all 8-subsets")
        ax.plot([r["n"] for r in ilp_rows], [r["greedy_s"] for r in ilp_rows], color=PAL[7], marker="v", ms=5, lw=1.5,
                label="greedy peeling")
    ax.set_yscale("log")
    ax.set_xlabel("n (modes / vertices)", fontsize=8, color=INK2)
    ax.set_ylabel("wall-clock [s] (laptop, under load)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "timing.png", dpi=110)
    plt.close(fig)


def main():
    def extra(p):
        p.add_argument("--reps", type=int, default=None, help="Monte-Carlo / local-search repetitions per instance")

    global N_BOOT
    args = parse_args("GBS for densest-k-subgraph vs classical samplers", extra)
    t0 = time.perf_counter()
    out = Path(args.out)
    log = Log(out)
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        cfg = dict(n_per_family=2, n_named=3, S_grid=[1, 10, 100, 1000], reps=args.reps or 4,
                   sweep_factors=[0.5, 1.0, 2.0], n_power=[4, 8, 12, 16], n_dp=[8, 12, 16], n_brute=[4, 6, 8, 10],
                   n_thr=[8, 12], ilp_n=[16, 24], ilp_limit=20.0, n_enum_max=20, n_boot=200)
    else:
        cfg = dict(n_per_family=8, n_named=None, S_grid=[1, 3, 10, 30, 100, 300, 1000, 3000, 10000],
                   reps=args.reps or 30, sweep_factors=[0.25, 0.5, 1.0, 2.0, 4.0],
                   n_power=list(range(4, 29, 2)), n_dp=list(range(8, 23, 2)), n_brute=[4, 6, 8, 10, 12, 14],
                   n_thr=[8, 10, 12, 14, 16, 18], ilp_n=[16, 20, 24, 28, 32, 40, 48, 64, 80, 96], ilp_limit=60.0, n_enum_max=28,
                   n_boot=2000)
    N_BOOT = cfg["n_boot"]
    cfg.update(quick=args.quick, mean_photon_factor=1.0, families={k: v["desc"] for k, v in FAMILIES.items()},
               photon_model="pure state, no loss, B = c*Adj, <N> = k; PNR collision-free k-photon sector and "
                            "threshold exactly-k clicks; LS = first-improvement vertex swaps, random restarts",
               compute="NumPy (own hafnian; qcore has no continuous-variable backend); backend recorded only")
    log(f"[exp55] backend={be.name} seed={args.seed} quick={args.quick} cfg={ {k: v for k, v in cfg.items() if k != 'families'} }")
    S_grid = cfg["S_grid"]

    insts = make_instances(args.seed, cfg["n_per_family"], n_named=cfg["n_named"])
    per = []
    for inst in insts:
        t1 = time.perf_counter()
        r = analyse(inst, args.seed, S_grid, cfg["reps"], mean_photon_factor=cfg["mean_photon_factor"],
                    sweep_factors=cfg["sweep_factors"], ilp_limit=cfg["ilp_limit"])
        r["wall_s"] = time.perf_counter() - t1
        r["mc_reps"] = cfg["reps"]
        per.append(r)
        a = r["arms"]
        log(f"{r['name']:20s} n={r['n']:2d} k={r['k']} m={r['m_edges']:3d} opt={r['opt_edges']:3d} "
            f"(#opt {r['n_optimal_sets']:3d}) ILP={'ok' if r['ilp_agrees'] else 'MISMATCH'} {r['ilp_time_s']:.2f}s "
            f"greedy={r['greedy_ratio']:.3f} | mean ratio unif {a['uniform']['mean_ratio']:.3f} "
            f"deg {a['degree']['mean_ratio']:.3f} nbar {a['photon-mean']['mean_ratio']:.3f} "
            f"maxent {a['maxent-marginal']['mean_ratio']:.3f} GBS {a['gbs-pnr']['mean_ratio']:.3f} "
            f"thr {a['gbs-threshold']['mean_ratio']:.3f} | P(opt) unif {a['uniform']['p_opt']:.2e} "
            f"GBS {a['gbs-pnr']['p_opt']:.2e} | P_cf_k {r['sector']['P_cf_k']:.4f} | {r['wall_s']:.1f}s")
        if not r["ilp_agrees"]:
            log(f"  !! ILP {r['ilp_edges']} vs enumeration {r['opt_edges']}")

    fams = {}
    for fam in dict.fromkeys(r["family"] for r in per):
        fams[fam] = summarise([r for r in per if r["family"] == fam], S_grid, args.seed, cfg["sweep_factors"])
    fams["all"] = summarise(per, S_grid, args.seed, cfg["sweep_factors"])
    for fam, F in fams.items():
        ex = F["explained"]["maxent-marginal"]["mean_ratio"]
        log(f"[{fam}] GBS mean ratio {F['arms']['gbs-pnr']['mean_ratio']['mean']:.3f} vs unif "
            f"{F['arms']['uniform']['mean_ratio']['mean']:.3f}; max-ent first-moment control explains "
            f"{ex['mean']:.2f} [{ex['lo']:.2f}, {ex['hi']:.2f}] of the gain" if ex else f"[{fam}] no gain")

    log("[timing] hafnian / GBS-distribution cost vs n ...")
    trng = np.random.default_rng([args.seed, 55])
    timing = hafnian_scan(trng, cfg["n_power"], cfg["n_dp"], cfg["n_brute"], cfg["n_thr"])
    for kk, rows in timing.items():
        log(f"  {kk}: " + ", ".join(f"n={r['n']}: {r['s']:.4f}s" for r in rows))
    log("[timing] exact solvers vs n (G(n, 0.3), k = 8) ...")
    ilp_rows = exact_solver_scan(np.random.default_rng([args.seed, 56]), cfg["ilp_n"], 8, 0.3, cfg["ilp_limit"],
                                 cfg["n_enum_max"])
    for r in ilp_rows:
        log(f"  n={r['n']}: ILP {r['ilp_edges']} ({'optimal' if r['ilp_optimal'] else 'time limit'}, bound "
            f"{r['ilp_dual_bound']}) {r['ilp_s']:.2f}s | greedy {r['greedy_edges']} {r['greedy_s'] * 1e3:.2f} ms | "
            f"LS 10k evals {r['ls_greedy_start_10k_edges']} {r['ls_greedy_start_10k_s']:.2f}s"
            + (f" | enum {r['enum_edges']} {r['enum_s']:.2f}s" if "enum_s" in r else ""))

    figures(out, fams, per, S_grid, timing, ilp_rows, cfg["sweep_factors"])
    metrics = {"families": fams, "per_instance": per, "timing": timing, "exact_solver_scan": ilp_rows}
    write_results(out, cfg, metrics, be.name, args.seed, t0)
    log(f"[exp55] done in {time.perf_counter() - t0:.1f}s -> {out}/results.json")


if __name__ == "__main__":
    sys.exit(main())
