"""Qubit mapping and routing as a QUBO: one-hot quadratic-assignment layouts (SA, tiny QAOA) vs SABRE vs exact
(HiGHS MILP on the layout cost, BFS SWAP-optimal routing), every layout routed by the same SabreSwap pass, with a
proxy-vs-real audit. See README."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore.stats import bootstrap_ci

from qubit_routing.circuits import instance_seed, kicked_ising_chain, qaoa_maxcut, random_layered
from qubit_routing.common import parse_args, write_results
from qubit_routing.couplings import by_name
from qubit_routing.harness import calibrate_lambda, run_instance, run_qaoa_instance, run_tiny_exact
from qubit_routing import plots

ARMS = ["sabre", "sabre_k1", "sabre_layout+router", "qubo_sa_best", "qubo_sa_argmin", "qubo_sa_time_best",
        "qubo_sa_time_argmin", "qubo_sa_safe_best", "perm_sa_argmin", "perm_sa_best", "exact_proxy", "greedy",
        "random_best", "hc_real"]


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s)

    def flush(self):
        self.o.flush(); self.f.flush()


def circuits_for(n: int, cfg: dict, seed: int):
    out = []
    for k in range(cfg["qaoa_per_n"]):
        out.append(qaoa_maxcut(n, instance_seed(seed, "qaoa", n, k) % 10_000))
    out.append(kicked_ising_chain(n, cfg["kicked_steps"]))
    for k in range(cfg["random_per_n"]):
        s = instance_seed(seed, "random", n, k) % 10_000
        depth = int(np.random.default_rng(s).integers(cfg["random_depth"][0], cfg["random_depth"][1] + 1))
        out.append(random_layered(n, depth, s))
    return out


def ci(x, seed=0):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return None
    if len(x) == 1:
        return [float(x[0]), float(x[0]), float(x[0])]
    m, lo, hi = bootstrap_ci(np.asarray(x, float), seed=seed)
    return [m, lo, hi]


def summarise(rows, ref="sabre"):
    out = {}
    for arm in ARMS:
        sub = [r for r in rows if arm in r["arms"]]
        if not sub:
            continue
        sw = [r["arms"][arm]["swaps"] for r in sub]
        d = [r["arms"][arm]["swaps"] - r["arms"][ref]["swaps"] for r in sub]
        best = [r["arms"][arm]["swaps"] - r["audit"]["best_swaps_found"] for r in sub]
        t = [r["arms"][arm]["time_layout_s"] + r["arms"][arm]["time_route_s"] for r in sub]
        rel = [r["arms"][arm]["swaps"] / r["arms"][ref]["swaps"] for r in sub if r["arms"][ref]["swaps"] > 0]
        d_lr = [r["arms"][arm]["swaps"] - r["arms"]["sabre_layout+router"]["swaps"] for r in sub]
        pr = [r["arms"][arm]["proxy"] / r["audit"]["best_proxy_found"] for r in sub if r["audit"]["best_proxy_found"] > 0]
        out[arm] = {"instances": len(sub), "mean_swaps": float(np.mean(sw)), "delta_vs_sabre": ci(d),
                    "delta_vs_sabre_layout_common_router": ci(d_lr),
                    "wins_vs_sabre_layout_common_router": int(sum(v < 0 for v in d_lr)),
                    "losses_vs_sabre_layout_common_router": int(sum(v > 0 for v in d_lr)),
                    "proxy_over_best_found": ci(pr),
                    "ratio_vs_sabre": ci(rel), "excess_over_best_found": ci(best),
                    "wins": int(sum(v < 0 for v in d)), "ties": int(sum(v == 0 for v in d)), "losses": int(sum(v > 0 for v in d)),
                    "mean_n2q": float(np.mean([r["arms"][arm]["n2q"] for r in sub])),
                    "mean_depth2q": float(np.mean([r["arms"][arm]["depth2q"] for r in sub])),
                    "median_time_s": float(np.median(t)), "max_time_s": float(np.max(t))}
    return out


def audit_summary(rows):
    keys = ["rho_count_all", "rho_time_all", "rho_count_random", "rho_time_random", "rho_count_sa_reads",
            "rho_time_sa_reads", "rho_count_lowest_quartile", "rho_time_lowest_quartile"]
    out = {k: ci([r["audit"][k] for r in rows]) for k in keys}
    d = [r["audit"]["proxy_best_swaps_mean"] - r["arms"]["sabre"]["swaps"] for r in rows]
    out["proxy_best_minus_sabre"] = ci(d)
    out["proxy_best_le_sabre_frac"] = float(np.mean([v <= 0 for v in d]))
    out["proxy_best_minus_best_found"] = ci([r["audit"]["proxy_best_swaps_mean"] - r["audit"]["best_swaps_found"] for r in rows])
    return out


def main():
    args = parse_args("Qubit mapping/routing QUBO vs SABRE vs exact")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "run.log")
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        cfg = {"devices": ["heavyhex21", "grid5x5", "line21"], "sizes": [8], "qaoa_per_n": 1, "random_per_n": 1,
               "kicked_steps": 4, "random_depth": [5, 10], "reads": 20, "sa_sweeps": 500, "sabre_trials": 8,
               "sabre_iterations": 4, "router_seed": 11, "router_trials": 4, "perm_restarts": 4, "perm_steps_per_P": 300,
               "milp_max_n": 0, "milp_kicked_all": True, "milp_time_limit": 10.0, "milp_node_limit": 3000, "noise_seeds": 4, "tau_frac": 0.5,
               "calib_factors": [0.1, 0.3, 1.0], "calib_sizes": [8], "calib_devices": ["grid5x5"], "calib_reads": 20,
               "tiny_devices": ["line5"], "tiny_n": 4, "tiny_reads": 20, "tiny_exact_sample": 12,
               "bfs_max_states": 1_000_000, "bfs_time_limit": 20.0,
               "qaoa_instances": [("random", 3, "line4", 6)], "qaoa_p": [1], "qaoa_maxiter": 20, "qaoa_shots": 1000, "warm_eps": 0.1, "qaoa_lams": ["safe"]}
    else:
        cfg = {"devices": ["heavyhex21", "grid5x5", "line21"], "sizes": [8, 12, 16, 20], "qaoa_per_n": 2, "random_per_n": 2,
               "kicked_steps": 4, "random_depth": [5, 10], "reads": 100, "sa_sweeps": 1000, "sabre_trials": 20,
               "sabre_iterations": 4, "router_seed": 11, "router_trials": 4, "perm_restarts": 8, "perm_steps_per_P": 1000,
               "milp_max_n": 8, "milp_kicked_all": True, "milp_time_limit": 40.0, "milp_node_limit": 3000, "noise_seeds": 8, "tau_frac": 0.5,
               "calib_factors": [0.05, 0.1, 0.2, 0.3, 0.5, 1.0], "calib_sizes": [12], "calib_devices": ["heavyhex21", "grid5x5", "line21"],
               "calib_reads": 100,
               "tiny_devices": ["line6", "grid2x3", "falcon7"], "tiny_n": 6, "tiny_reads": 100, "tiny_exact_sample": 60,
               "bfs_max_states": 3_000_000, "bfs_time_limit": 60.0,
               "qaoa_instances": [("kicked", 4, "line4", 3), ("random", 4, "grid2x2", 5), ("random", 3, "line5", 6),
                                  ("random", 4, "line4", 6)],
               "qaoa_p": [1, 2], "qaoa_maxiter": 80, "qaoa_shots": 2000, "warm_eps": 0.1, "qaoa_lams": ["safe", "tuned"]}
    print(f"config: {cfg}", flush=True)
    timing = {}

    # ---- penalty calibration on separate instances (seed offset 1000)
    t1 = time.perf_counter()
    calib_inst = [(lc, by_name(d)) for d in cfg["calib_devices"] for n in cfg["calib_sizes"]
                  for lc in circuits_for(n, {**cfg, "qaoa_per_n": 1, "random_per_n": 1}, args.seed + 1000)]
    calib = calibrate_lambda(calib_inst, cfg["calib_factors"], cfg["calib_reads"], args.seed, cfg["sa_sweeps"])
    cfg["lam_factor"] = float(calib["chosen"])
    timing["calibration_s"] = time.perf_counter() - t1
    for f, s in calib["summary"].items():
        print(f"calib lam={f:>5s}: best-repaired ratio {s['ratio_best_mean']:.3f}, mean-repaired {s['ratio_mean_mean']:.3f}, "
              f"raw feasible {s['raw_feasible_mean']:.2f}, argmin feasible {s['argmin_feasible_frac']:.2f}", flush=True)
    print(f"chosen lambda factor {cfg['lam_factor']} ({timing['calibration_s']:.1f} s)", flush=True)

    # ---- main comparison
    t1 = time.perf_counter()
    rows = []
    scatter_pick = {}
    for dname in cfg["devices"]:
        dev = by_name(dname)
        for n in cfg["sizes"]:
            for lc in circuits_for(n, cfg, args.seed):
                keep = (lc.family == "random" and n == (12 if 12 in cfg["sizes"] else cfg["sizes"][0]) and dname not in scatter_pick)
                r = run_instance(lc, dev, cfg, args.seed, keep_pool=keep)
                if keep:
                    scatter_pick[dname] = r
                rows.append(r)
                a = r["arms"]
                ex = f" exact={a['exact_proxy']['swaps']}({'opt' if a['exact_proxy']['certified'] else 'inc'})" if "exact_proxy" in a else ""
                print(f"{dname:10s} {lc.name:24s} P={dev.n} 2q={r['n_2q']:3d} SABRE={a['sabre']['swaps']:3d} k1={a['sabre_k1']['swaps']:3d} "
                      f"QUBO-SA best={a['qubo_sa_best']['swaps']:3d} argmin={a['qubo_sa_argmin']['swaps']:3d} (raw feas "
                      f"{r['qubo_sa']['count']['raw_feasible_frac']:.2f}) permSA={a['perm_sa_argmin']['swaps']:3d}{ex} "
                      f"rand best={a['random_best']['swaps']:3d} mean={r['random_mean_swaps']:.1f} HC={a['hc_real']['swaps']:3d} "
                      f"rho={r['audit']['rho_count_all']:.2f}/{r['audit']['rho_count_lowest_quartile']:.2f} "
                      f"proxy*={r['audit']['best_proxy_found']:.0f}->{r['audit']['proxy_best_swaps_mean']:.1f}", flush=True)
    timing["main_s"] = time.perf_counter() - t1

    # ---- tiny exact suite
    t1 = time.perf_counter()
    tiny = []
    for dname in cfg["tiny_devices"]:
        dev = by_name(dname)
        n = min(cfg["tiny_n"], dev.n)
        lcs = [qaoa_maxcut(n, instance_seed(args.seed, "tq", k) % 10_000) for k in range(2 if not args.quick else 1)]
        lcs.append(kicked_ising_chain(n, 3))
        for k in range(3 if not args.quick else 1):
            s = instance_seed(args.seed, "tr", k) % 10_000
            lcs.append(random_layered(n, int(np.random.default_rng(s).integers(5, 9)), s))
        for lc in lcs:
            r = run_tiny_exact(lc, dev, cfg, args.seed)
            tiny.append(r)
            print(f"tiny {dname:8s} {lc.name:22s} exact={r['exact_joint']['swaps']} ({r['exact_joint']['states']} states, "
                  f"{r['exact_joint']['time_s']:.1f} s) SABRE={r['sabre']['swaps']} (layout exact {r['sabre']['layout_exact_swaps']}) "
                  f"proxy-opt: {r['proxy_optimal']['count']} layouts, router {r['proxy_optimal']['router_swaps_min']}-"
                  f"{r['proxy_optimal']['router_swaps_max']}, exact {r['exact_per_layout']['proxy_optimal_exact_min']} "
                  f"| rho(proxy, exact) {r['exact_per_layout']['rho_proxy_exact']:.2f} rho(router, exact) {r['exact_per_layout']['rho_router_exact']:.2f} "
                  f"QUBO-SA {r['qubo_sa']['best_swaps']} rand {r['random_best_swaps']} HC {r['hc_real_swaps']}", flush=True)
    timing["tiny_s"] = time.perf_counter() - t1

    # ---- QAOA on the tiniest layout QUBOs
    t1 = time.perf_counter()
    qaoa_rows = []
    for fam, n, dname, depth in cfg["qaoa_instances"]:
        dev = by_name(dname)
        if fam == "kicked":
            lc = kicked_ising_chain(n, depth)
        else:
            lc = random_layered(n, depth, instance_seed(args.seed, "qaoa_rand", n) % 10_000)
        r = run_qaoa_instance(lc, dev, be, cfg, args.seed)
        qaoa_rows.append(r)
        print(f"qaoa {lc.name} on {dname}: {r['qubits']} qubits, ground state feasible "
              f"{ {k: v['ground_state_feasible'] for k, v in r['lams'].items()} }, greedy warm start {r['greedy']}", flush=True)
        for k, v in r["runs"].items():
            print(f"qaoa {lc.name:22s} {dname:7s} {k:24s} P(feas)={v['p_feasible']:.3f} P(opt)={v['p_proxy_optimal']:.3f} "
                  f"lowest-E swaps={v['lowest_energy_swaps']} best-of-shots={v['best_of_shots_swaps']} (router opt {r['router_opt_swaps']})", flush=True)
    timing["qaoa_s"] = time.perf_counter() - t1

    # ---- aggregation
    devices = cfg["devices"]
    fams = sorted({r["family"] for r in rows})
    summary = {"overall": summarise(rows), "by_device": {d: summarise([r for r in rows if r["device"] == d]) for d in devices},
               "by_family": {f: summarise([r for r in rows if r["family"] == f]) for f in fams},
               "by_device_family": {f"{d}/{f}": summarise([r for r in rows if r["device"] == d and r["family"] == f]) for d in devices for f in fams},
               "by_n": {str(n): summarise([r for r in rows if r["n"] == n]) for n in cfg["sizes"]}}
    audit = {"overall": audit_summary(rows), "by_device": {d: audit_summary([r for r in rows if r["device"] == d]) for d in devices},
             "by_family": {f: audit_summary([r for r in rows if r["family"] == f]) for f in fams}}
    feas = {}
    for n in cfg["sizes"]:
        sub = [r for r in rows if r["n"] == n]
        feas[str(n)] = {w: {"raw_feasible": ci([r["qubo_sa"][w]["raw_feasible_frac"] for r in sub]),
                            "qubits_mean": float(np.mean([r["qubo_sa"][w]["qubits"] for r in sub])),
                            "best_proxy_repaired": float(np.mean([r["qubo_sa"][w]["best_proxy_repaired"] for r in sub])),
                            "instances_with_raw_feasible": int(sum(r["qubo_sa"][w]["best_swaps_raw_feasible_only"] is not None for r in sub)),
                            "raw_only_minus_repaired_swaps": ci([r["qubo_sa"][w]["best_swaps_raw_feasible_only"] - r["arms"]["qubo_sa_best" if w == "count" else ("qubo_sa_time_best" if w == "time" else "qubo_sa_safe_best")]["swaps"]
                                                                 for r in sub if r["qubo_sa"][w]["best_swaps_raw_feasible_only"] is not None]),
                            "sa_time_s": float(np.median([r["qubo_sa"][w]["sa_time_s"] for r in sub])),
                            "lowest_energy_read_feasible_frac": float(np.mean([r["qubo_sa"][w]["lowest_energy_read_feasible"] for r in sub])),
                            "infeasible_read_below_best_layout_frac": float(np.mean([r["qubo_sa"][w]["infeasible_read_below_best_layout"] for r in sub])),
                            "qubo_optimum_infeasible_certified_frac": float(np.mean([r["qubo_sa"][w]["qubo_optimum_infeasible_certified"] for r in sub]))}
                        for w in ("count", "time", "safe")}
    milp = [{"name": r["name"], "device": r["device"], "n": r["n"], "family": r["family"], **r["milp"],
             "proxy_lower_bound": r["proxy_lower_bound"],
             "routed_swaps": r["arms"].get("exact_proxy", {}).get("swaps"), "sabre_swaps": r["arms"]["sabre"]["swaps"],
             "perm_sa_proxy": r["arms"]["perm_sa_argmin"]["proxy"], "qubo_sa_best_proxy": r["qubo_sa"]["count"]["best_proxy_repaired"]}
            for r in rows if "milp" in r]
    cert = [r for r in rows if r["arms"].get("exact_proxy", {}).get("certified") and r["family"] != "kicked_ising"]
    milp_summary = {"certified_nontrivial": len(cert),
                    "certified_routed_minus_sabre": ci([r["arms"]["exact_proxy"]["swaps"] - r["arms"]["sabre"]["swaps"] for r in cert]),
                    "certified_routed_minus_sabre_layout_common_router": ci([r["arms"]["exact_proxy"]["swaps"] - r["arms"]["sabre_layout+router"]["swaps"] for r in cert]),
                    "certified_worse_than_sabre": int(sum(r["arms"]["exact_proxy"]["swaps"] > r["arms"]["sabre"]["swaps"] for r in cert)),
                    "sabre_layout_cost_over_certified_optimum": ci([r["arms"]["sabre"]["proxy"] / r["arms"]["exact_proxy"]["proxy"] for r in cert]),
                    "kicked_chains_certified": int(sum(1 for r in rows if r["family"] == "kicked_ising" and r["arms"].get("exact_proxy", {}).get("certified"))),
                    "kicked_chains": int(sum(1 for r in rows if r["family"] == "kicked_ising")),
                    "uncertified": int(sum(1 for r in rows if "milp" in r and not r["milp"]["optimal"])),
                    "uncertified_incumbent_equals_perm_sa": int(sum(1 for r in rows if "milp" in r and not r["milp"]["optimal"]
                                                                    and abs(r["milp"].get("cost", -1) - r["arms"]["perm_sa_argmin"]["proxy"]) < 1e-9)),
                    "node_limit": cfg.get("milp_node_limit"),
                    "time_s_certified_max": float(max([r["milp"]["time_s"] for r in rows if "milp" in r and r["milp"]["optimal"]] or [0.0])),
                    "time_limit_s": cfg["milp_time_limit"]}
    noise = {lab: float(np.mean([r["router_noise"][lab]["sd"] for r in rows])) for lab in ("sabre", "qubo_sa_best", "random_best")}
    tiny_sum = {
        "instances": len(tiny),
        "exact_complete": int(sum(r["exact_joint"]["complete"] for r in tiny)),
        "sabre_minus_exact": ci([r["sabre"]["swaps"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "sabre_optimal_frac": float(np.mean([r["sabre"]["swaps"] == r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]])),
        "proxyopt_router_mean_minus_exact": ci([r["proxy_optimal"]["router_swaps_mean"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "proxyopt_exact_min_minus_exact": ci([r["exact_per_layout"]["proxy_optimal_exact_min"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "proxyopt_exact_min_equals_exact_frac": float(np.mean([r["exact_per_layout"]["proxy_optimal_exact_min"] == r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]])),
        "best_router_layout_minus_exact": ci([r["all_layouts"]["router_min_swaps"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "qubo_sa_minus_exact": ci([r["qubo_sa"]["best_swaps"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "random_minus_exact": ci([r["random_best_swaps"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "hc_minus_exact": ci([r["hc_real_swaps"] - r["exact_joint"]["swaps"] for r in tiny if r["exact_joint"]["complete"]]),
        "rho_proxy_router_all_layouts": ci([r["all_layouts"]["rho_proxy_router"] for r in tiny]),
        "rho_proxy_exact_sampled": ci([r["exact_per_layout"]["rho_proxy_exact"] for r in tiny]),
        "rho_router_exact_sampled": ci([r["exact_per_layout"]["rho_router_exact"] for r in tiny]),
        "router_minus_exact_per_layout": ci([r["exact_per_layout"]["router_minus_exact_mean"] for r in tiny]),
        "sabre_layout_cost_optimal_frac": float(np.mean([abs(r["sabre"]["proxy"] - r["all_layouts"]["proxy_min"]) < 1e-9 for r in tiny])),
        "sabre_layout_cost_over_optimum": ci([r["sabre"]["proxy"] / r["all_layouts"]["proxy_min"] for r in tiny if r["all_layouts"]["proxy_min"] > 0]),
        "qubo_exact_min_feasible_tuned_frac": float(np.mean([bool(r["qubo_exact_min"]["tuned"]["feasible"]) for r in tiny])),
        "qubo_exact_min_feasible_safe_frac": float(np.mean([bool(r["qubo_exact_min"]["safe"]["feasible"]) for r in tiny])),
        "qubo_exact_min_optimal_frac": float(np.mean([r["qubo_exact_min"]["tuned"]["optimal"] and r["qubo_exact_min"]["safe"]["optimal"] for r in tiny])),
        "qubo_exact_min_time_s_max": float(max(max(r["qubo_exact_min"]["tuned"]["time_s"], r["qubo_exact_min"]["safe"]["time_s"]) for r in tiny)),
        "bfs_time_s_max": float(max(r["exact_joint"]["time_s"] for r in tiny)),
        "bfs_states_max": int(max(r["exact_joint"]["states"] for r in tiny)),
    }
    timing["total_s"] = time.perf_counter() - t0
    metrics = {"lambda_calibration": calib, "summary": summary, "audit": audit, "feasibility": feas, "milp": milp,
               "milp_summary": milp_summary,
               "router_noise_sd_mean": noise, "tiny_exact": {"summary": tiny_sum, "rows": tiny}, "qaoa": qaoa_rows,
               "timing": timing, "instances": [{k: v for k, v in r.items() if k != "pool"} for r in rows]}

    plots.swaps_vs_n(rows, devices, out / "swaps_vs_n.png")
    if scatter_pick:
        plots.proxy_scatter([scatter_pick[d] for d in devices if d in scatter_pick], out / "proxy_vs_swaps.png")
    plots.lambda_sweep(calib, out / "lambda_sweep.png")
    plots.tiny_exact(tiny, out / "tiny_exact.png")
    plots.time_vs_n(rows, out / "time_vs_n.png")

    ov = summary["overall"]
    print("\n== overall (Δ SWAPs vs SABRE k=20: mean [95% CI]; W/T/L) ==")
    for arm, s in ov.items():
        d = s["delta_vs_sabre"]
        print(f"{arm:22s} mean swaps {s['mean_swaps']:7.2f}  Δ {d[0]:+7.2f} [{d[1]:+.2f}, {d[2]:+.2f}]  {s['wins']}/{s['ties']}/{s['losses']}  "
              f"median time {s['median_time_s'] * 1e3:9.1f} ms")
    print(f"audit overall: {audit['overall']}")
    print(f"tiny exact: {tiny_sum}")
    print(f"timing: {timing}")
    write_results(out, cfg, metrics, be.name, args.seed, t0)


if __name__ == "__main__":
    main()
