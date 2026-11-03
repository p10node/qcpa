"""Per-instance pipelines: the main comparison (`run_instance`), the tiny exact suite (`run_tiny_exact`), the QUBO
penalty calibration (`calibrate_lambda`) and the QAOA suite (`run_qaoa_instance`)."""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import spearmanr

from .circuits import LogicalCircuit, interaction_matrix, instance_seed
from .couplings import Device
from .exact import exact_routing_bfs, qap_bruteforce, qap_milp, qubo_min_milp
from .layouts import greedy_layout, hill_climb_real, qap_anneal, random_layout
from .qubo_layout import (build_layout_qubo, decode_feasible, is_feasible, layout_cost, layout_to_x, repair,
                          safe_penalty, sa_reads)
from .routing import Router, sabre_full


def rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _arm(layout, routed, W, Wt, D, t_layout, evals, **extra) -> dict:
    return {"layout": [int(v) for v in layout], "proxy": layout_cost(layout, W, D), "proxy_time": layout_cost(layout, Wt, D),
            "swaps": routed.swaps, "n2q": routed.n2q, "depth2q": routed.depth2q,
            "time_layout_s": t_layout, "time_route_s": routed.time_s, "router_evals": evals, **extra}


def sa_arm(lc, dev, W, Wt, D, router, lam_factor, reads, seed, weight="count", sweeps=1000) -> tuple[dict, list]:
    """QUBO + SA: every read decoded (raw feasibility), repaired (max-overlap Hungarian), routed by the common router."""
    n, P = lc.n, dev.n
    Wq = W if weight == "count" else Wt
    lam = lam_factor * safe_penalty(Wq, D)
    t0 = time.perf_counter()
    qubo = build_layout_qubo(Wq, D, lam=lam)
    t_build = time.perf_counter() - t0
    X, E, t_sa = sa_reads(qubo, reads, seed, num_sweeps=sweeps)
    raw = [decode_feasible(x, n, P) for x in X]
    reps = [repair(x, n, P) for x in X]
    routed = [router.route(lc, lay) for lay in reps]
    sw = np.array([r.swaps for r in routed])
    prox = np.array([layout_cost(l, W, D) for l in reps])
    # 'argmin' = lowest QUBO energy among the reads (what a sampler returns), repaired, routed once
    k_e = int(np.argmin(E))
    k_best = int(np.argmin(sw))
    raw_feas = [i for i, r in enumerate(raw) if r is not None]
    best_raw = int(min(sw[i] for i in raw_feas)) if raw_feas else None
    t_route = float(sum(r.time_s for r in routed))
    row = {"lam": lam, "lam_factor": lam_factor, "qubits": qubo.n, "sa_time_s": t_sa, "build_time_s": t_build,
           "raw_feasible_frac": len(raw_feas) / reads,
           "best_of_reads": {**_arm(reps[k_best], routed[k_best], W, Wt, D, t_sa + t_build, reads), "time_route_s": t_route},
           "argmin": _arm(reps[k_e], routed[k_e], W, Wt, D, t_sa + t_build, 1, raw_feasible=raw[k_e] is not None),
           "best_proxy_repaired": float(prox.min()), "mean_proxy_repaired": float(prox.mean()),
           "best_swaps_raw_feasible_only": best_raw,
           "best_proxy_raw_feasible_only": float(min(layout_cost(raw[i], W, D) for i in raw_feas)) if raw_feas else None,
           "mean_swaps": float(sw.mean()), "route_time_total_s": t_route,
           "min_infeasible_energy": float(min(E[i] for i in range(reads) if raw[i] is None)) if len(raw_feas) < reads else None,
           "lowest_energy_read_feasible": raw[k_e] is not None}
    pool = [(layout_cost(l, W, D), layout_cost(l, Wt, D), int(s)) for l, s in zip(reps, sw)]
    return row, pool


def run_instance(lc: LogicalCircuit, dev: Device, cfg: dict, seed: int, keep_pool: bool = False) -> dict:
    n, P, D = lc.n, dev.n, dev.dist
    W = interaction_matrix(lc, "count")
    Wt = interaction_matrix(lc, "time", cfg.get("tau_frac", 0.5))
    iseed = instance_seed(seed, lc.name, dev.name)
    router = Router(dev, seed=cfg["router_seed"], trials=cfg["router_trials"])
    R = cfg["reads"]
    row = {"name": lc.name, "family": lc.family, "n": n, "device": dev.name, "P": P, "n_2q": len(lc.gates2q),
           "distinct_pairs": int((np.triu(W, 1) > 0).sum()), "proxy_lower_bound": float(np.triu(W, 1).sum()),
           "instance_seed": iseed, "arms": {}}
    arms = row["arms"]

    # (c) SABRE, the practical baseline: native layout + routing, best of k trials, and k = 1
    for label, k in (("sabre", cfg["sabre_trials"]), ("sabre_k1", 1)):
        sf = sabre_full(lc, dev, seed=iseed % (2 ** 31), trials=k, max_iterations=cfg["sabre_iterations"])
        arms[label] = {"layout": sf["layout"], "proxy": layout_cost(sf["layout"], W, D),
                       "proxy_time": layout_cost(sf["layout"], Wt, D), "swaps": sf["swaps"], "n2q": sf["n2q"],
                       "depth2q": sf["depth2q"], "time_layout_s": sf["time_s"], "time_route_s": 0.0, "router_evals": None}
        r = router.route(lc, sf["layout"])
        arms[label + "_layout+router"] = _arm(sf["layout"], r, W, Wt, D, sf["time_s"], 1)

    # (a) QUBO + SA (count weights, tuned lambda; time-weighted; the provably feasible 'safe' lambda)
    sa_seed = iseed % (2 ** 31)
    sa_c, pool_sa = sa_arm(lc, dev, W, Wt, D, router, cfg["lam_factor"], R, sa_seed, "count", cfg["sa_sweeps"])
    sa_t, pool_sat = sa_arm(lc, dev, W, Wt, D, router, cfg["lam_factor"], R, sa_seed + 1, "time", cfg["sa_sweeps"])
    sa_s, _ = sa_arm(lc, dev, W, Wt, D, router, 1.0, R, sa_seed + 2, "count", cfg["sa_sweeps"])
    row["qubo_sa"] = {"count": {k: v for k, v in sa_c.items() if k not in ("best_of_reads", "argmin")},
                      "time": {k: v for k, v in sa_t.items() if k not in ("best_of_reads", "argmin")},
                      "safe": {k: v for k, v in sa_s.items() if k not in ("best_of_reads", "argmin")}}
    arms["qubo_sa_best"] = sa_c["best_of_reads"]
    arms["qubo_sa_argmin"] = sa_c["argmin"]
    arms["qubo_sa_time_best"] = sa_t["best_of_reads"]
    arms["qubo_sa_time_argmin"] = sa_t["argmin"]
    arms["qubo_sa_safe_best"] = sa_s["best_of_reads"]

    # classical SA over permutations on the same layout objective (artefact 9 control)
    rng_p = np.random.default_rng([iseed, 3])
    qa = qap_anneal(W, D, rng_p, restarts=cfg["perm_restarts"], steps=cfg["perm_steps_per_P"] * P)
    r = router.route(lc, qa["layout"])
    arms["perm_sa_argmin"] = _arm(qa["layout"], r, W, Wt, D, qa["time_s"], 1)
    rb = [(router.route(lc, lay), lay) for _, lay in qa["restart_bests"]]
    kb = int(np.argmin([x[0].swaps for x in rb]))
    arms["perm_sa_best"] = {**_arm(rb[kb][1], rb[kb][0], W, Wt, D, qa["time_s"], len(rb)),
                            "time_route_s": float(sum(x[0].time_s for x in rb))}

    # greedy
    t0 = time.perf_counter(); g = greedy_layout(W, D); tg = time.perf_counter() - t0
    arms["greedy"] = _arm(g, router.route(lc, g), W, Wt, D, tg, 1)

    # (d) exact layout-cost optimum (HiGHS MILP), where it fits the size / time limit
    if n <= cfg["milp_max_n"] or (lc.family == "kicked_ising" and cfg.get("milp_kicked_all", True)):
        mi = qap_milp(W, D, time_limit=cfg["milp_time_limit"], node_limit=cfg.get("milp_node_limit"))
        row["milp"] = {k: v for k, v in mi.items() if k != "layout"}
        # only a certified optimum becomes the 'exact' arm (incumbents depend on the time limit and machine load)
        if "layout" in mi and mi["optimal"]:
            arms["exact_proxy"] = _arm(mi["layout"], router.route(lc, mi["layout"]), W, Wt, D, mi["time_s"], 1,
                                       certified=mi["optimal"])

    # (e) controls: R uniform random layouts (seeded per instance), and hill climbing on the routed SWAP count
    rng_r = np.random.default_rng([iseed, 1])
    t0 = time.perf_counter()
    rl = [random_layout(n, P, rng_r) for _ in range(R)]
    rr = [router.route(lc, l) for l in rl]
    tr = time.perf_counter() - t0
    ksw = np.array([x.swaps for x in rr])
    kr = int(np.argmin(ksw))
    arms["random_best"] = _arm(rl[kr], rr[kr], W, Wt, D, 0.0, R)
    arms["random_best"]["time_route_s"] = tr
    row["random_mean_swaps"] = float(ksw.mean())
    row["random_median_swaps"] = float(np.median(ksw))
    pool_rand = [(layout_cost(l, W, D), layout_cost(l, Wt, D), int(s)) for l, s in zip(rl, ksw)]
    rng_h = np.random.default_rng([iseed, 2])
    hc = hill_climb_real(lambda lay: router.route(lc, lay).swaps, n, P, rng_h, R, start=rl[0])
    arms["hc_real"] = _arm(hc["layout"], router.route(lc, hc["layout"]), W, Wt, D, hc["time_s"], R)
    pool_hc = [(layout_cost(l, W, D), layout_cost(l, Wt, D), int(s)) for l, s in hc["trace"]]

    # router noise floor: the same layout under 8 router seeds
    noise = {}
    for label in ("sabre", "qubo_sa_best", "random_best"):
        lay = arms[label]["layout"]
        vals = [Router(dev, seed=s, trials=cfg["router_trials"]).route(lc, lay).swaps for s in range(cfg["noise_seeds"])]
        noise[label] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "min": int(min(vals)), "max": int(max(vals))}
    row["router_noise"] = noise

    # (f) proxy-vs-real audit over every layout this instance produced
    pool = pool_sa + pool_rand + pool_hc
    pc, pt, ps = (np.array([p[i] for p in pool]) for i in range(3))
    q25 = np.quantile(pc, 0.25)
    near = pc <= q25
    best_proxy = min(a["proxy"] for a in arms.values())
    # every arm whose layout attains the best layout cost found (ties reported as mean / min / max, not cherry-picked)
    tied = [a["swaps"] for a in arms.values() if abs(a["proxy"] - best_proxy) < 1e-9]
    row["audit"] = {
        "n_layouts": len(pool),
        "rho_count_all": rho(pc, ps), "rho_time_all": rho(pt, ps),
        "rho_count_random": rho([p[0] for p in pool_rand], [p[2] for p in pool_rand]),
        "rho_time_random": rho([p[1] for p in pool_rand], [p[2] for p in pool_rand]),
        "rho_count_sa_reads": rho([p[0] for p in pool_sa], [p[2] for p in pool_sa]),
        "rho_time_sa_reads": rho([p[1] for p in pool_sat], [p[2] for p in pool_sat]),
        "rho_count_lowest_quartile": rho(pc[near], ps[near]), "rho_time_lowest_quartile": rho(pt[near], ps[near]),
        "best_proxy_found": float(best_proxy), "proxy_best_swaps_mean": float(np.mean(tied)),
        "proxy_best_swaps_min": int(min(tied)), "proxy_best_swaps_max": int(max(tied)), "proxy_best_n_arms": len(tied),
        "best_swaps_found": int(min(a["swaps"] for a in arms.values())),
    }
    # is the QUBO's global minimum infeasible? certificate: an infeasible SA read with energy below a lower bound on
    # every layout's cost (sum of weights, or the MILP dual bound); weaker: below the best layout found
    lb = row["proxy_lower_bound"]
    if "milp" in row and row["milp"].get("dual_bound") is not None and np.isfinite(row["milp"]["dual_bound"]):
        lb = max(lb, row["milp"]["dual_bound"])
    row["layout_cost_lower_bound"] = float(lb)
    for w in ("count", "time", "safe"):
        d = row["qubo_sa"][w]
        mie = d["min_infeasible_energy"]
        ref_best = best_proxy if w != "time" else min(a["proxy_time"] for a in arms.values())
        ref_lb = lb if w != "time" else None
        d["infeasible_read_below_best_layout"] = bool(mie is not None and mie < ref_best - 1e-9)
        d["qubo_optimum_infeasible_certified"] = bool(mie is not None and ref_lb is not None and mie < ref_lb - 1e-9)
    if keep_pool:
        row["pool"] = {"proxy": pc.tolist(), "proxy_time": pt.tolist(), "swaps": ps.tolist(),
                       "source": ["sa"] * len(pool_sa) + ["random"] * len(pool_rand) + ["hc"] * len(pool_hc)}
    row["router_calls"] = router.n_calls
    return row


# ------------------------------------------------------------------------------------------- penalty calibration
def calibrate_lambda(instances, factors, reads, seed, sweeps=1000) -> dict:
    """SA on the count QUBO at lam = factor * safe_penalty for each factor; quality = best repaired layout cost
    relative to the best found by any factor or by permutation SA on the same instance."""
    rows = []
    for lc, dev in instances:
        W, D = interaction_matrix(lc), dev.dist
        iseed = instance_seed(seed, "calib", lc.name, dev.name)
        ref = qap_anneal(W, D, np.random.default_rng([iseed, 9]), restarts=8)["cost"]
        out = {"name": lc.name, "device": dev.name, "n": lc.n, "factors": {}}
        for f in factors:
            q = build_layout_qubo(W, D, lam=f * safe_penalty(W, D))
            X, E, dt = sa_reads(q, reads, iseed % (2 ** 31), num_sweeps=sweeps)
            reps = [repair(x, lc.n, dev.n) for x in X]
            c = np.array([layout_cost(l, W, D) for l in reps])
            feas = [i for i, x in enumerate(X) if is_feasible(x, lc.n, dev.n)]
            infe = [E[i] for i in range(reads) if i not in set(feas)]
            out["factors"][str(f)] = {"raw_feasible_frac": len(feas) / reads, "best_repaired": float(c.min()),
                                      "min_infeasible_energy": float(min(infe)) if infe else None,
                                      "qubo_optimum_infeasible_certified": bool(infe and min(infe) < np.triu(W, 1).sum() - 1e-9),
                                      "mean_repaired": float(c.mean()),
                                      "best_raw_feasible": float(c[feas].min()) if feas else None,
                                      "argmin_energy_feasible": bool(is_feasible(X[int(np.argmin(E))], lc.n, dev.n)),
                                      "sa_time_s": dt}
            ref = min(ref, float(c.min()))
        out["reference_cost"] = ref
        for f in factors:
            d = out["factors"][str(f)]
            d["ratio_best"] = ref / d["best_repaired"] if d["best_repaired"] > 0 else 1.0
            d["ratio_mean"] = ref / d["mean_repaired"] if d["mean_repaired"] > 0 else 1.0
        rows.append(out)
    summary = {}
    for f in factors:
        rb = [r["factors"][str(f)]["ratio_best"] for r in rows]
        summary[str(f)] = {"ratio_best_mean": float(np.mean(rb)),
                           "ratio_mean_mean": float(np.mean([r["factors"][str(f)]["ratio_mean"] for r in rows])),
                           "raw_feasible_mean": float(np.mean([r["factors"][str(f)]["raw_feasible_frac"] for r in rows])),
                           "argmin_feasible_frac": float(np.mean([r["factors"][str(f)]["argmin_energy_feasible"] for r in rows])),
                           "infeasible_below_best_layout_frac": float(np.mean([
                               r["factors"][str(f)]["min_infeasible_energy"] is not None and
                               r["factors"][str(f)]["min_infeasible_energy"] < r["reference_cost"] - 1e-9 for r in rows])),
                           "qubo_optimum_infeasible_certified_frac": float(np.mean([r["factors"][str(f)]["qubo_optimum_infeasible_certified"] for r in rows]))}
    best = max(factors, key=lambda f: (summary[str(f)]["ratio_best_mean"], summary[str(f)]["ratio_mean_mean"]))
    return {"rows": rows, "summary": summary, "chosen": best}


# ------------------------------------------------------------------------------------------- tiny exact suite
def run_tiny_exact(lc: LogicalCircuit, dev: Device, cfg: dict, seed: int) -> dict:
    """n <= 7 on P <= 7: exhaustive layout enumeration, exact joint layout+routing optimum (BFS), exact routing of
    sampled layouts, SABRE, QUBO-SA, random, hill climbing — the full referee on the real objective."""
    from itertools import permutations
    n, P, D = lc.n, dev.n, dev.dist
    W = interaction_matrix(lc)
    iseed = instance_seed(seed, "tiny", lc.name, dev.name)
    router = Router(dev, seed=cfg["router_seed"], trials=cfg["router_trials"])
    g2 = lc.gates2q
    row = {"name": lc.name, "family": lc.family, "n": n, "device": dev.name, "P": P, "n_2q": len(g2)}
    t0 = time.perf_counter()
    joint = exact_routing_bfs(g2, n, dev.adjacency, None, max_states=cfg["bfs_max_states"], time_limit=cfg["bfs_time_limit"])
    row["exact_joint"] = {k: v for k, v in joint.items() if k != "swap_edges"}
    # every layout: proxy and common-router SWAPs
    lays = list(permutations(range(P), n))
    t1 = time.perf_counter()
    prox = np.array([layout_cost(l, W, D) for l in lays])
    sw = np.array([router.route(lc, l).swaps for l in lays])
    row["all_layouts"] = {"count": len(lays), "route_time_s": time.perf_counter() - t1,
                          "rho_proxy_router": rho(prox, sw), "router_min_swaps": int(sw.min()),
                          "router_mean_swaps": float(sw.mean()), "proxy_min": float(prox.min()),
                          "frac_layouts_router_optimal": float(np.mean(sw == sw.min()))}
    opt_idx = np.flatnonzero(prox == prox.min())
    row["proxy_optimal"] = {"count": int(len(opt_idx)), "router_swaps_min": int(sw[opt_idx].min()),
                            "router_swaps_mean": float(sw[opt_idx].mean()), "router_swaps_max": int(sw[opt_idx].max())}
    # exact routing from a sample of layouts: all proxy-optimal (<= cap) + uniform random ones
    rng = np.random.default_rng([iseed, 5])
    cap = cfg["tiny_exact_sample"]
    take_opt = list(opt_idx[: cap // 3])
    rest = rng.choice(len(lays), size=min(cap - len(take_opt), len(lays)), replace=False)
    sample = list(dict.fromkeys([int(i) for i in take_opt] + [int(i) for i in rest]))
    ex = {}
    for i in sample:
        r = exact_routing_bfs(g2, n, dev.adjacency, lays[i], max_states=cfg["bfs_max_states"], time_limit=cfg["bfs_time_limit"])
        ex[i] = r["swaps"]
    exs = np.array([ex[i] for i in sample], float)
    allopt = exact_routing_bfs(g2, n, dev.adjacency, layouts=[lays[int(i)] for i in opt_idx],
                               max_states=cfg["bfs_max_states"], time_limit=cfg["bfs_time_limit"])
    row["proxy_optimal"]["exact_min_over_all"] = allopt["swaps"]
    row["exact_per_layout"] = {
        "sampled": len(sample),
        "rho_proxy_exact": rho(prox[sample], exs), "rho_router_exact": rho(sw[sample], exs),
        "router_minus_exact_mean": float(np.mean(sw[sample] - exs)),
        "proxy_optimal_sampled": len(take_opt),
        "proxy_optimal_exact_min": int(allopt["swaps"]),          # over ALL cost-optimal layouts (multi-source BFS)
        "proxy_optimal_exact_min_sampled": int(min(ex[int(i)] for i in take_opt)),
        "proxy_optimal_exact_mean_sampled": float(np.mean([ex[int(i)] for i in take_opt])),
    }
    # SABRE
    sf = sabre_full(lc, dev, seed=iseed % (2 ** 31), trials=cfg["sabre_trials"], max_iterations=cfg["sabre_iterations"])
    sab_exact = exact_routing_bfs(g2, n, dev.adjacency, sf["layout"], max_states=cfg["bfs_max_states"], time_limit=cfg["bfs_time_limit"])
    row["sabre"] = {"swaps": sf["swaps"], "time_s": sf["time_s"], "layout": sf["layout"],
                    "layout_router_swaps": router.route(lc, sf["layout"]).swaps, "layout_exact_swaps": sab_exact["swaps"],
                    "proxy": layout_cost(sf["layout"], W, D)}
    sf1 = sabre_full(lc, dev, seed=iseed % (2 ** 31), trials=1, max_iterations=cfg["sabre_iterations"])
    row["sabre_k1"] = {"swaps": sf1["swaps"], "time_s": sf1["time_s"]}
    # QUBO-SA, random, HC at the same budget
    R = cfg["tiny_reads"]
    q = build_layout_qubo(W, D, lam=cfg["lam_factor"] * safe_penalty(W, D))
    X, E, tsa = sa_reads(q, R, iseed % (2 ** 31), num_sweeps=cfg["sa_sweeps"])
    reps = [repair(x, n, P) for x in X]
    ssw = [router.route(lc, l).swaps for l in reps]
    qm = qubo_min_milp(q, time_limit=cfg.get("qubo_milp_time_limit", 60.0))
    qm_safe = qubo_min_milp(build_layout_qubo(W, D), time_limit=cfg.get("qubo_milp_time_limit", 60.0))
    row["qubo_exact_min"] = {
        "tuned": {"optimal": qm["optimal"], "energy": qm.get("energy"), "feasible": bool(is_feasible(qm["x"], n, P)) if "x" in qm else None,
                  "time_s": qm["time_s"], "layout_optimum": float(prox.min())},
        "safe": {"optimal": qm_safe["optimal"], "energy": qm_safe.get("energy"),
                 "feasible": bool(is_feasible(qm_safe["x"], n, P)) if "x" in qm_safe else None, "time_s": qm_safe["time_s"]}}
    row["qubo_sa"] = {"best_swaps": int(min(ssw)), "argmin_swaps": int(ssw[int(np.argmin(E))]),
                      "raw_feasible_frac": float(np.mean([is_feasible(x, n, P) for x in X])),
                      "best_proxy": float(min(layout_cost(l, W, D) for l in reps)), "time_s": tsa}
    rr = [router.route(lc, random_layout(n, P, np.random.default_rng([iseed, 6, k]))).swaps for k in range(R)]
    row["random_best_swaps"] = int(min(rr))
    hc = hill_climb_real(lambda lay: router.route(lc, lay).swaps, n, P, np.random.default_rng([iseed, 7]), R)
    row["hc_real_swaps"] = int(hc["swaps"])
    row["time_s"] = time.perf_counter() - t0
    return row


# ------------------------------------------------------------------------------------------- QAOA suite
def run_qaoa_instance(lc: LogicalCircuit, dev: Device, backend, cfg: dict, seed: int) -> dict:
    """QAOA (p <= 2, uniform or warm start from the greedy layout) on the <= 16-qubit layout QUBO at the provably
    feasible 'safe' penalty and at the SA-tuned one; equal-shot controls: the warm-start product state itself and
    uniform random bitstrings, all through the same decode / lowest-energy pick / repair / router."""
    from itertools import permutations
    from .qaoa import normalised, optimize, ramp_init, sample
    n, P, D = lc.n, dev.n, dev.dist
    W = interaction_matrix(lc)
    iseed = instance_seed(seed, "qaoa", lc.name, dev.name)
    router = Router(dev, seed=cfg["router_seed"], trials=cfg["router_trials"])
    lays = list(permutations(range(P), n))
    prox_all = {tuple(l): layout_cost(l, W, D) for l in lays}
    pmin = min(prox_all.values())
    sw_cache: dict[tuple, int] = {}

    def swaps_of(lay):
        k = tuple(int(v) for v in lay)
        if k not in sw_cache:
            sw_cache[k] = router.route(lc, k).swaps
        return sw_cache[k]
    all_sw = [swaps_of(l) for l in lays]
    best_router = min(all_sw)
    N = n * P
    assert N <= 16
    row = {"name": lc.name, "device": dev.name, "n": n, "P": P, "qubits": N, "n_feasible_bitstrings": len(lays),
           "p_feasible_uniform_analytic": len(lays) / 2 ** N, "proxy_opt": pmin, "router_opt_swaps": best_router,
           "router_swaps_of_proxy_optimal": sorted({swaps_of(l) for l in lays if prox_all[tuple(l)] == pmin}),
           "n_proxy_optimal_layouts": int(sum(v == pmin for v in prox_all.values())),
           "router_swaps_all_layouts_min_max": [int(min(all_sw)), int(max(all_sw))],
           "n_distinct_layout_costs": len(set(prox_all.values())),
           "lams": {}, "runs": {}}
    g = greedy_layout(W, D)
    row["greedy"] = {"proxy": layout_cost(g, W, D), "swaps": swaps_of(g), "proxy_optimal": bool(layout_cost(g, W, D) == pmin)}
    warm = np.where(layout_to_x(g, P) == 1, 1 - cfg["warm_eps"], cfg["warm_eps"]).astype(float)
    rng = np.random.default_rng([iseed, 1])
    shots = cfg["qaoa_shots"]
    Xw = (rng.random((shots, N)) < warm).astype(int)
    Xu = rng.integers(0, 2, size=(shots, N))

    def to_counts(X):
        c: dict[str, int] = {}
        for xr in X:
            k = "".join(map(str, xr)); c[k] = c.get(k, 0) + 1
        return c

    for lam_label in cfg["qaoa_lams"]:
        lam = (1.0 if lam_label == "safe" else cfg["lam_factor"]) * safe_penalty(W, D)
        qubo = build_layout_qubo(W, D, lam=lam)
        H = normalised(qubo.to_hamiltonian())
        diag = H.diagonal()
        gs = int(np.argmin(diag))
        x_gs = np.array([int(ch) for ch in format(gs, f"0{N}b")])
        row["lams"][lam_label] = {"lam": lam, "ground_state_feasible": bool(is_feasible(x_gs, n, P)),
                                  "ground_state_energy": float(qubo.energy(x_gs)), "n_terms": len(H.terms)}

        def score(counts: dict[str, int], label: str, extra: dict):
            tot = sum(counts.values())
            feas = optp = 0
            for b, c in counts.items():
                lay = decode_feasible(np.array([int(ch) for ch in b]), n, P)
                if lay is not None:
                    feas += c
                    if prox_all[tuple(int(v) for v in lay)] == pmin:
                        optp += c
            best_b = min(counts, key=lambda b: qubo.energy([int(ch) for ch in b]))
            xb = np.array([int(ch) for ch in best_b])
            lay = repair(xb, n, P)
            reps = {tuple(int(v) for v in repair(np.array([int(ch) for ch in b]), n, P)) for b in counts}
            row["runs"][f"{lam_label}/{label}"] = {
                "p_feasible": feas / tot, "p_proxy_optimal": optp / tot,
                "lowest_energy_raw_feasible": decode_feasible(xb, n, P) is not None,
                "lowest_energy_swaps": swaps_of(lay), "lowest_energy_proxy": layout_cost(lay, W, D),
                "best_of_shots_swaps": min(swaps_of(l) for l in reps), "distinct_repaired": len(reps), **extra}

        for p in cfg["qaoa_p"]:
            for init in ("uniform", "warm"):
                wv = None if init == "uniform" else warm
                t0 = time.perf_counter()
                x, e, nfev = optimize(backend, H, p, ramp_init(p), warm=wv, maxiter=cfg["qaoa_maxiter"])
                counts = sample(backend, H, x, p, warm=wv, shots=shots)
                score(counts, f"p{p}_{init}", {"nfev": nfev, "time_s": time.perf_counter() - t0, "energy_norm": e})
        score(to_counts(Xw), "p0_warm_product", {"nfev": 0, "time_s": 0.0})
        score(to_counts(Xu), "uniform_bits", {"nfev": 0, "time_s": 0.0})
    return row
