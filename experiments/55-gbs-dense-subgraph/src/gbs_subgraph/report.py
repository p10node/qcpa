"""Render the README §5 tables from results/results.json (so every number in the README comes from the JSON).

uv run python -m gbs_subgraph.report results/results.json > /tmp/tables.md
"""
from __future__ import annotations

import json
import sys
from math import comb

FAM_ORDER = ["planted-block", "planted-clique", "er16", "er12", "named", "matchless", "all"]
ARMS = [("uniform", "uniform"), ("degree", "degree"), ("photon-mean", "device ⟨n_i⟩"),
        ("gbs-marginal", "succ. GBS marg."), ("maxent-marginal", "max-ent GBS marg."), ("gbs-pnr", "GBS PNR"),
        ("gbs-threshold", "GBS threshold")]


def table(header, rows):
    cols = list(zip(*([header] + rows)))
    w = [max(len(str(c)) for c in col) for col in cols]
    line = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"
    sep = "|" + "|".join("-" * (x + 2) for x in w) + "|"
    return "\n".join([line(header), sep] + [line(r) for r in rows])


def f(c, d=3, ci=True):
    if c is None:
        return "—"
    if not ci or (abs(c["hi"] - c["lo"]) < 10 ** (-d) / 2):
        return f"{c['mean']:.{d}f}"
    return f"{c['mean']:.{d}f} [{c['lo']:.{d}f}, {c['hi']:.{d}f}]"


def e(c):
    if c is None:
        return "—"
    return f"{c['mean']:.1e}"


def main(path):
    R = json.load(open(path))
    M = R["metrics"]
    F = M["families"]
    fams = [x for x in FAM_ORDER if x in F]
    S = R["config"]["S_grid"]
    out = []

    # 1. instances, exact optimum, greedy, ILP
    rows = []
    for fam in fams:
        x = F[fam]
        rows.append([fam, ",".join(map(str, x["n"])), ",".join(map(str, x["k"])), x["n_instances"],
                     ",".join(f"{v:,}".replace(",", " ") for v in x["n_subsets"]) if len(x["n_subsets"]) <= 2 else
                     f"{min(x['n_subsets']):,}–{max(x['n_subsets']):,}".replace(",", " "),
                     f(x["opt_edges"], 1, ci=False), f(x["n_optimal_sets"], 1, ci=False),
                     f(x["greedy_ratio"]), f"{x['greedy_frac_optimal']:.2f}",
                     "yes" if x["ilp_agrees_all"] else "NO", f"{x['ilp_time_s_max']:.2f}", f"{x['brute_time_s_max'] * 1e3:.1f}"])
    out.append("T1\n" + table(["family", "n", "k", "inst.", "k-subsets", "OPT edges", "# optimal sets", "greedy / OPT",
                                "greedy optimal", "ILP = enum.", "ILP max s", "enum. max ms"], rows))

    # 2. one-sample mean density ratio
    rows = [[fam] + [f(F[fam]["arms"][a]["mean_ratio"]) for a, _ in ARMS] for fam in fams]
    out.append("T2\n" + table(["family"] + [l for _, l in ARMS], rows))

    # 3. P(single sample optimal)
    rows = [[fam] + [e(F[fam]["arms"][a]["p_opt"]) for a, _ in ARMS] for fam in fams]
    out.append("T3\n" + table(["family"] + [l for _, l in ARMS], rows))
    rows = [[fam] + [f(F[fam]["arms"][a]["p_opt_over_uniform"], 1, ci=False) for a, _ in ARMS[1:]] for fam in fams]
    out.append("T3b P(opt)/P_uniform(opt)\n" + table(["family"] + [l for _, l in ARMS[1:]], rows))

    # 4. fraction explained
    rows = []
    for fam in fams:
        ex = F[fam]["explained"]
        rows.append([fam, f(ex["maxent-marginal"]["mean_ratio"], 2), f(ex["maxent-marginal"]["best_of_10"], 2),
                     f(ex["maxent-marginal"].get("log10_p_opt"), 2), f(ex["gbs-marginal"]["mean_ratio"], 2),
                     f(ex["photon-mean"]["mean_ratio"], 2), f(ex["degree"]["mean_ratio"], 2),
                     f(F[fam]["paired"]["gbs_minus_maxent_mean_ratio"]),
                     f(F[fam]["paired"]["gbs_minus_photon_mean_mean_ratio"])])
    out.append("T4\n" + table(["family", "max-ent: mean", "max-ent: best-of-10", "max-ent: log P(opt)",
                                "succ. GBS marg.: mean", "device ⟨n_i⟩: mean", "degree: mean",
                                "GBS − max-ent (mean ratio)", "GBS − ⟨n_i⟩ (mean ratio)"], rows))

    # 5. beta
    rows = [[fam] + [f(F[fam]["arms"][a]["beta"], 2) for a, _ in ARMS[1:]] for fam in fams]
    out.append("T5 beta\n" + table(["family"] + [l for _, l in ARMS[1:]], rows))

    # 6. equal budget, pooled and per family
    for fam in fams:
        x = F[fam]
        rows = []
        for j, s_ in enumerate(S):
            rows.append([s_, f(x["arms"]["uniform"]["best_ratio"][j]), f(x["arms"]["maxent-marginal"]["best_ratio"][j]),
                         f(x["arms"]["photon-mean"]["best_ratio"][j]), f(x["arms"]["gbs-pnr"]["best_ratio"][j]),
                         f(x["per_shot"]["gbs-pnr"][j]), f(x["arms"]["gbs-threshold"]["best_ratio"][j]),
                         f(x["local_search"]["uniform-start"]["best_ratio"][j]),
                         f(x["local_search"]["gbs-start"]["best_ratio"][j]),
                         f(x["local_search"]["greedy-start"]["best_ratio"][j])])
        out.append(f"T6 {fam}\n" + table(["S", "uniform", "max-ent", "device ⟨n_i⟩", "GBS PNR", "GBS PNR per shot",
                                          "GBS threshold", "LS random start", "LS GBS start", "LS greedy start"], rows))
    rows = []
    for j, s_ in enumerate(S):
        P = F["all"]["paired"]
        rows.append([s_, f(P["gbs_minus_ls_uniform_best"][j]), f(P["gbs_minus_ls_greedy_best"][j]),
                     f(P["gbs_minus_photon_mean_best"][j])])
    out.append("T6b paired (all)\n" + table(["S", "GBS − LS random start", "GBS − LS greedy start", "GBS − device ⟨n_i⟩"], rows))
    rows = []
    for fam in fams:
        P = F[fam]["paired"]
        j10, j100 = S.index(10), S.index(100)
        rows.append([fam, f(P["gbs_minus_ls_uniform_best"][j10]), f(P["gbs_minus_ls_uniform_best"][j100]),
                     f(P["gbs_minus_ls_greedy_best"][0]), f(P["gbs_minus_ls_greedy_best"][j10]),
                     f(P["gbs_minus_ls_greedy_best"][j100])])
    out.append("T6c paired per family\n" + table(["family", "GBS − LS random, S=10", "GBS − LS random, S=100",
                                                  "GBS − LS greedy, S=1", "GBS − LS greedy, S=10",
                                                  "GBS − LS greedy, S=100"], rows))

    # 7. proxy audit
    rows = []
    for fam in fams:
        p = F[fam]["proxy"]
        rows.append([fam, f(p["spearman_haf2_edges_all"], 2), f(p["spearman_haf2_edges_near_opt"], 2),
                     f(p["argmax_haf_ratio"]), f(p["frac_k_subsets_no_perfect_matching"], 2),
                     f(p["frac_optimal_sets_no_perfect_matching"], 2)])
    out.append("T7\n" + table(["family", "Spearman(Haf², edges), all k-sets", "same, ≤ 1 swap from an optimum",
                                "argmax Haf² / OPT", "k-sets with no perfect matching", "optimal sets with none"], rows))

    # 8. device budget at <N> = k
    rows = []
    for fam in fams:
        s_ = F[fam]["sector"]
        rows.append([fam, f(s_["c_times_smax"], 2, ci=False), f(s_["P_N_eq_k"], 3), f(s_["P_cf_k"], 4),
                     f(s_["collision_share_in_N_eq_k"], 2), f(s_["P_outside_cf_k_sector"], 3),
                     f(s_["shots_per_usable_sample"], 0)])
    out.append("T8\n" + table(["family", "c·s_max", "P(N = k)", "P(collision-free, N = k)", "collision share of N = k",
                                "mass outside the usable sector", "shots per usable sample"], rows))
    if "sweep" in F["all"]:
        rows = []
        for r in F["all"]["sweep"]:
            rows.append([r["factor"], f(r["c_times_smax"], 2, ci=False), f(r["P_N_eq_k"], 3), f(r["P_cf_k"], 4),
                         f(r["collision_share_in_N_eq_k"], 3, ci=False), f(r["shots_per_usable_sample"], 0, ci=False),
                         f(r["pnr_tv_vs_default"], 3, ci=False), f(r.get("thr_P_exactly_k_clicks"), 3),
                         f(r.get("thr_P_at_least_k_clicks"), 3), f(r.get("thr_exact_k_mean_ratio"), 3),
                         f(r.get("thr_shrunk_mean_ratio"), 3), f(r.get("thr_uniform_shrunk_mean_ratio"), 3)])
        out.append("T9 sweep (all)\n" + table(["⟨N⟩ / k", "c·s_max", "P(N = k)", "P(cf, N = k)", "collision share",
                                                "shots / usable", "PNR k-law TV vs ⟨N⟩ = k", "P(k clicks)",
                                                "P(≥ k clicks)", "k clicks: mean ratio", "≥ k + shrink",
                                                "uniform + shrink"], rows))
    # 9. threshold + shrink
    rows = []
    for fam in fams:
        t = F[fam].get("threshold")
        if not t:
            continue
        rows.append([fam, f(t["P_exactly_k_clicks"], 3), f(t["exact_k_mean_ratio"]), f(F[fam]["paired"]["threshold_minus_pnr_mean_ratio"]),
                     f(t["frac_ge_k_needing_shrink"], 2), f(t["mean_clicks_given_ge_k"], 1, ci=False),
                     f(t["shrunk_mean_ratio"]), f(t["uniform_shrunk_mean_ratio"]),
                     f(t["shrunk_minus_uniform_shrunk_mean_ratio"]), e(t["shrunk_p_opt"]), e(t["uniform_shrunk_p_opt"])])
    out.append("T10 threshold\n" + table(["family", "P(k clicks)", "k clicks: mean ratio", "threshold − PNR",
                                           "≥ k clicks needing shrink", "mean clicks given ≥ k", "≥ k + shrink",
                                           "uniform same size + shrink", "difference", "P(opt) shrunk",
                                           "P(opt) uniform + shrink"], rows))

    # 10. wall-clock
    T = M["timing"]
    ns = sorted({r["n"] for v in T.values() for r in v})
    get = lambda kk, n: next((f"{r['s']:.4f}" if r["s"] < 1 else f"{r['s']:.2f}" for r in T[kk] if r["n"] == n), "—")
    rows = [[n, get("bruteforce", n), get("power_trace", n), get("subset_dp_all", n), get("pnr_all", n),
             get("threshold_all", n)] for n in ns]
    out.append("T11 timing\n" + table(["n", "one Haf, matching enumeration", "one Haf, power-trace",
                                        "all 2^n principal Haf (subset DP)", "all PNR collision-free P(S)",
                                        "all 2^n click P(S)"], rows))
    rows = []
    for r in M["exact_solver_scan"]:
        rows.append([r["n"], f"{comb(r['n'], 8):,}".replace(",", " "), r["ilp_edges"],
                     "optimal" if r["ilp_optimal"] else f"time limit, bound {r['ilp_dual_bound']:.0f}",
                     f"{r['ilp_s']:.2f}", f"{r['enum_s']:.2f}" if "enum_s" in r else "—", r["greedy_edges"],
                     f"{r['greedy_s'] * 1e3:.2f}", r["ls_greedy_start_10k_edges"], f"{r['ls_greedy_start_10k_s']:.2f}"])
    out.append("T12 exact solver scan\n" + table(["n", "C(n, 8)", "ILP edges", "ILP status", "ILP s", "enum. s",
                                                  "greedy edges", "greedy ms", "LS 10k edges", "LS 10k s"], rows))
    tim = F["all"]["timings"]
    out.append("T13 per-instance timings, mean over all instances: " +
               ", ".join(f"{k}={v['mean']:.2e}" for k, v in tim.items() if v))
    rows = []
    for r in M["per_instance"]:
        if r["family"] != "named":
            continue
        a = r["arms"]
        rows.append([r["name"], r["n"], r["k"], r["m_edges"], r["opt_edges"], r["n_optimal_sets"],
                     f"{a['uniform']['mean_ratio']:.3f}", f"{a['degree']['mean_ratio']:.3f}",
                     f"{a['maxent-marginal']['mean_ratio']:.3f}", f"{a['gbs-pnr']['mean_ratio']:.3f}",
                     f"{a['gbs-threshold']['mean_ratio']:.3f}", f"{a['gbs-pnr']['p_opt'] / a['uniform']['p_opt']:.1f}",
                     f"{r['greedy_ratio']:.3f}"])
    out.append("T14 named\n" + table(["graph", "n", "k", "edges", "OPT", "# opt", "uniform", "degree", "max-ent",
                                       "GBS PNR", "GBS thr.", "P_GBS(opt)/P_unif", "greedy"], rows))
    keys = [("uniform", "arm"), ("maxent-marginal", "arm"), ("photon-mean", "arm"), ("gbs-pnr", "arm"),
            ("gbs-threshold", "arm"), ("uniform-start", "ls"), ("gbs-start", "ls"), ("greedy-start", "ls")]
    rows = []
    for j, s_ in enumerate(S):
        row = [s_]
        for kk, kind in keys:
            src = F["all"]["arms"][kk]["p_best_opt"] if kind == "arm" else F["all"]["local_search"][kk]["p_found_opt"]
            row.append(f(src[j], 2))
        rows.append(row)
    out.append("T15 P(optimum found within S), all\n" + table(["S", "uniform", "max-ent", "device ⟨n_i⟩", "GBS PNR",
                                                               "GBS threshold", "LS random", "LS GBS start",
                                                               "LS greedy start"], rows))
    mc = F["all"]["mc_check"]
    out.append(f"wall_clock_s={R['wall_clock_s']} mc_check cells={mc['cells']} z_mean={mc['z_mean']:.3f} "
               f"z_sd={mc['z_sd']:.3f} within3se={mc['frac_within_3se']:.3f}")
    print("\n\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/results.json")
