"""Print the README §5 tables (padded markdown) from results/results.json, so every number there is generated.
Usage: uv run python scripts/readme_tables.py [results/results.json]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LABEL = {
    "sabre": "SABRE k = 20 (native layout + routing)", "sabre_k1": "SABRE k = 1", "sabre_layout+router": "SABRE layout + common router",
    "qubo_sa_best": "QUBO-SA, best of R reads", "qubo_sa_argmin": "QUBO-SA, lowest-energy read",
    "qubo_sa_time_best": "QUBO-SA time-weighted, best of R", "qubo_sa_time_argmin": "QUBO-SA time-weighted, lowest energy",
    "qubo_sa_safe_best": "QUBO-SA safe λ, best of R", "perm_sa_argmin": "perm-SA on layout cost, best cost",
    "perm_sa_best": "perm-SA, best of 8 restarts routed", "exact_proxy": "exact layout-cost optimum (MILP, n = 8 + chains)",
    "greedy": "greedy layout", "random_best": "random layouts, best of R", "hc_real": "hill climb on routed SWAPs (R evals)",
}


def table(header, rows):
    cells = [header] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    out = [line(cells[0]), "|" + "|".join("-" * (x + 2) for x in w) + "|"]
    out += [line(r) for r in cells[1:]]
    return "\n".join(out)


def f_ci(c, fmt="{:+.2f}"):
    if c is None:
        return "–"
    return f"{fmt.format(c[0])} [{fmt.format(c[1])}, {fmt.format(c[2])}]"


def ms(t):
    return f"{t * 1e3:.0f} ms" if t < 10 else f"{t:.0f} s"


def main():
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "results/results.json")
    R = json.loads(p.read_text())
    m = R["metrics"]
    print(f"wall_clock_s = {R['wall_clock_s']}, timing = {m['timing']}\n")

    print("### calibration\n")
    rows = []
    for f, s in sorted(m["lambda_calibration"]["summary"].items(), key=lambda kv: float(kv[0])):
        rows.append([f, f"{s['raw_feasible_mean']:.2f}", f"{s['argmin_feasible_frac']:.2f}", f"{s['ratio_best_mean']:.3f}",
                     f"{s['ratio_mean_mean']:.3f}", f"{s['infeasible_below_best_layout_frac']:.2f}",
                     f"{s['qubo_optimum_infeasible_certified_frac']:.2f}"])
    print(table(["λ / safe bound", "raw reads feasible", "lowest-energy read feasible", "best repaired (ratio)",
                 "mean repaired (ratio)", "infeasible read below best layout", "infeasible optimum certified"], rows))

    print("\n### overall arms\n")
    ov = m["summary"]["overall"]
    rows = []
    for arm, s in ov.items():
        lr = s.get("delta_vs_sabre_layout_common_router")
        rows.append([LABEL[arm], s["instances"], f"{s['mean_swaps']:.1f}", f_ci(s["delta_vs_sabre"]),
                     f"{s['wins']}/{s['ties']}/{s['losses']}", f_ci(lr, "{:+.1f}") if lr else "–",
                     f_ci(s.get("proxy_over_best_found"), "{:.2f}"),
                     f"{s['mean_n2q']:.0f}", f"{s['mean_depth2q']:.0f}", ms(s["median_time_s"])])
    print(table(["arm", "inst.", "mean SWAPs", "Δ SWAPs vs SABRE k = 20 [95 % CI]", "W/T/L vs SABRE",
                 "Δ vs SABRE layout + common router", "layout cost / best found", "2q gates", "2q depth", "median time"], rows))
    if "milp_summary" in m:
        print(f"\nmilp_summary: {m['milp_summary']}")

    for key in ("by_device", "by_family"):
        print(f"\n### {key}: mean SWAPs (Δ vs SABRE)\n")
        groups = m["summary"][key]
        arms = ["sabre", "sabre_k1", "qubo_sa_best", "qubo_sa_argmin", "qubo_sa_time_best", "perm_sa_argmin",
                "exact_proxy", "greedy", "random_best", "hc_real"]
        rows = []
        for arm in arms:
            r = [LABEL[arm]]
            for g, s in groups.items():
                if arm in s:
                    d = s[arm]["delta_vs_sabre"]
                    r.append(f"{s[arm]['mean_swaps']:.1f} ({d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}])")
                else:
                    r.append("–")
            rows.append(r)
        print(table(["arm"] + list(groups), rows))

    print("\n### by n: mean SWAPs\n")
    arms = ["sabre", "qubo_sa_best", "qubo_sa_argmin", "qubo_sa_time_best", "perm_sa_argmin", "random_best", "hc_real"]
    rows = []
    for n, s in m["summary"]["by_n"].items():
        rows.append([n] + [f"{s[a]['mean_swaps']:.1f}" if a in s else "–" for a in arms] +
                     [ms(s["sabre"]["median_time_s"]), ms(s["qubo_sa_best"]["median_time_s"])])
    print(table(["n"] + [LABEL[a] for a in arms] + ["SABRE time", "QUBO-SA time"], rows))

    print("\n### feasibility by n\n")
    rows = []
    for n, d in m["feasibility"].items():
        for w in ("count", "time", "safe"):
            x = d[w]
            rows.append([n, w, f"{x['qubits_mean']:.0f}", f_ci(x["raw_feasible"], "{:.2f}"), f"{x['lowest_energy_read_feasible_frac']:.2f}",
                         f"{x['instances_with_raw_feasible']}", f_ci(x["raw_only_minus_repaired_swaps"], "{:+.1f}"),
                         f"{x['best_proxy_repaired']:.1f}", f"{x['infeasible_read_below_best_layout_frac']:.2f}",
                         f"{x['qubo_optimum_infeasible_certified_frac']:.2f}", ms(x["sa_time_s"])])
    print(table(["n", "QUBO", "qubits", "raw reads feasible", "lowest-E read feasible", "inst. with a feasible read",
                 "best raw-feasible − best repaired SWAPs", "best repaired layout cost", "infeasible read < best layout",
                 "infeasible optimum certified", "SA time"], rows))

    print("\n### audit\n")
    rows = []
    for g, a in [("overall", m["audit"]["overall"])] + list(m["audit"]["by_device"].items()) + list(m["audit"]["by_family"].items()):
        rows.append([g, f_ci(a["rho_count_random"], "{:.2f}"), f_ci(a["rho_count_all"], "{:.2f}"), f_ci(a["rho_count_sa_reads"], "{:.2f}"),
                     f_ci(a["rho_count_lowest_quartile"], "{:.2f}"), f_ci(a["rho_time_lowest_quartile"], "{:.2f}"),
                     f_ci(a["proxy_best_minus_sabre"], "{:+.1f}"), f"{a['proxy_best_le_sabre_frac']:.2f}"])
    print(table(["group", "ρ random layouts", "ρ all layouts", "ρ SA reads", "ρ lowest-cost quartile", "ρ quartile (time-weighted)",
                 "best-cost layout − SABRE SWAPs", "best-cost layout ≤ SABRE"], rows))

    print("\n### MILP\n")
    rows = []
    for r in m["milp"]:
        if r["family"] == "kicked_ising":
            continue
        rows.append([r["device"], r["name"], f"{r['n_vars']}", "yes" if r["optimal"] else "no", f"{r.get('cost', float('nan')):.0f}",
                     f"{r.get('dual_bound', float('nan')):.1f}", f"{r['proxy_lower_bound']:.0f}", f"{r['nodes']}", f"{r['perm_sa_proxy']:.0f}",
                     f"{r['qubo_sa_best_proxy']:.0f}", f"{r['time_s']:.1f} s", r["routed_swaps"] if r["routed_swaps"] is not None else "–", r["sabre_swaps"]])
    print(table(["device", "circuit", "MILP vars", "certified", "MILP cost", "dual bound", "Σw", "nodes", "perm-SA cost", "QUBO-SA cost",
                 "time", "routed SWAPs", "SABRE SWAPs"], rows))

    print(f"\nrouter noise sd (8 router seeds, same layout): {m['router_noise_sd_mean']}")

    print("\n### tiny exact\n")
    t = m["tiny_exact"]
    rows = []
    for r in t["rows"]:
        rows.append([r["device"], r["name"], r["n_2q"], r["exact_joint"]["swaps"], r["sabre"]["swaps"],
                     f"{r['proxy_optimal']['count']}", f"{r['proxy_optimal']['router_swaps_min']}–{r['proxy_optimal']['router_swaps_max']}",
                     r["exact_per_layout"]["proxy_optimal_exact_min"], r["all_layouts"]["router_min_swaps"], r["qubo_sa"]["best_swaps"],
                     r["random_best_swaps"], r["hc_real_swaps"], f"{r['exact_per_layout']['rho_proxy_exact']:.2f}",
                     "yes" if r["qubo_exact_min"]["tuned"]["feasible"] else "no"])
    print(table(["device", "circuit", "2q", "exact", "SABRE", "cost-optimal layouts", "+ SabreSwap", "+ exact routing (best)",
                 "best layout + SabreSwap", "QUBO-SA", "random", "HC", "ρ(cost, exact)", "QUBO min feasible (tuned λ)"], rows))
    print()
    for k, v in t["summary"].items():
        print(f"  {k}: {v}")

    print("\n### QAOA\n")
    rows = []
    for r in m["qaoa"]:
        for run in ("p1_uniform", "p2_uniform", "p1_warm", "p2_warm", "p0_warm_product", "uniform_bits"):
            a, b = r["runs"][f"safe/{run}"], r["runs"].get(f"tuned/{run}")
            rows.append([f"{r['name']} / {r['device']} ({r['qubits']} q)", run, f"{a['p_feasible']:.3f}",
                         f"{b['p_feasible']:.3f}" if b else "–", f"{a['p_proxy_optimal']:.3f}",
                         f"{a['lowest_energy_swaps']} / {b['lowest_energy_swaps'] if b else '–'}", a["best_of_shots_swaps"],
                         r["router_opt_swaps"]])
    print(table(["instance", "run", "P(feasible), safe λ", "P(feasible), tuned λ", "P(cost-optimal), safe λ",
                 "lowest-energy sample SWAPs (safe / tuned)", "best of shots SWAPs", "best layout SWAPs"], rows))
    for r in m["qaoa"]:
        print(r["name"], r["device"], r["lams"], r["greedy"], "analytic uniform P(feas)", r["p_feasible_uniform_analytic"],
              "proxy-optimal layouts route to", r["router_swaps_of_proxy_optimal"], "n proxy-optimal",
              r.get("n_proxy_optimal_layouts"), "of", r["n_feasible_bitstrings"], "all-layout SWAPs", r.get("router_swaps_all_layouts_min_max"),
              "distinct costs", r.get("n_distinct_layout_costs"))
    print("\nQUBO-SA route_time_total (median, count QUBO):",
          float(np.median([r["qubo_sa"]["count"]["route_time_total_s"] for r in m["instances"]])))
    wins = [(r["device"], r["name"], r["arms"]["qubo_sa_time_best"]["swaps"], r["arms"]["sabre"]["swaps"])
            for r in m["instances"] if r["arms"]["qubo_sa_time_best"]["swaps"] < r["arms"]["sabre"]["swaps"]]
    print("time-weighted QUBO-SA wins vs SABRE:", wins)
    wins = [(r["device"], r["name"], r["arms"]["qubo_sa_best"]["swaps"], r["arms"]["sabre"]["swaps"])
            for r in m["instances"] if r["arms"]["qubo_sa_best"]["swaps"] < r["arms"]["sabre"]["swaps"]]
    print("count QUBO-SA wins vs SABRE:", wins)


if __name__ == "__main__":
    main()
