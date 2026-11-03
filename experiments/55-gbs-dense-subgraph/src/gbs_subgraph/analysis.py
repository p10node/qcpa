"""Per-instance pipeline: exact GBS distributions, classical samplers, heuristics, exact solvers, device emulation."""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import spearmanr

from . import exact, gbs, samplers
from .graphs import instance_rng
from .hafnian import masks_by_popcount, popcount

ARMS_EXACT = ["uniform", "degree", "photon-mean", "gbs-marginal", "maxent-marginal", "gbs-pnr", "gbs-threshold"]


def _summary(p, e, k, S_grid, opt):
    bo = samplers.best_of_S(p, e, S_grid)
    po = samplers.p_opt(p, e)
    return {
        "mean_ratio": float(p @ e) / opt if opt else None,
        "p_opt": po,
        "best_ratio": (bo / opt).tolist() if opt else None,
        "p_best_opt": [float(1 - (1 - po) ** S) for S in S_grid],
        "beta": samplers.fit_beta(p, e, k),
    }


def analyse(inst: dict, seed: int, S_grid, reps: int, mean_photon_factor: float = 1.0,
            sweep_factors=(), ilp_limit: float = 60.0, do_threshold: bool = True) -> dict:
    A = np.asarray(inst["A"], float)
    n, k = A.shape[0], inst["k"]
    name = inst["name"]
    levels = masks_by_popcount(n)
    kmasks = levels[k]
    bits = samplers.mask_to_bits(kmasks, n)
    allm = np.arange(1 << n, dtype=np.int64)
    sizes = popcount(allm)
    e_all = samplers.edge_counts(A, allm)
    e = e_all[kmasks]
    timings = {}
    out = {"family": inst["family"], "name": name, "n": n, "k": k, "m_edges": int(A.sum() // 2),
           "n_subsets": int(kmasks.size)}

    # ---- exact optimum: enumeration and ILP
    bf = exact.brute_force(A, k, kmasks)
    il = exact.ilp(A, k, time_limit=ilp_limit)
    opt = bf["edges"]
    out.update({"opt_edges": opt, "opt_density": opt / (k * (k - 1) / 2), "n_optimal_sets": bf["n_optimal"],
                "brute_time_s": bf["time_s"], "ilp_edges": il["edges"], "ilp_time_s": il["time_s"],
                "ilp_agrees": il["edges"] == opt})
    t0 = time.perf_counter()
    g = samplers.greedy_peel(A, k)
    timings["greedy_s"] = time.perf_counter() - t0
    out["greedy_ratio"] = int(e_all[g]) / opt

    # ---- GBS (PNR, collision-free k-photon sector)
    s, _ = gbs.takagi_real_symmetric(A)
    c = gbs.scale_for_mean_photons(s, mean_photon_factor * k)
    t0 = time.perf_counter()
    P_cf, h, _ = gbs.pnr_collision_free(A, c, levels=levels)
    timings["gbs_pnr_all_subsets_s"] = time.perf_counter() - t0
    w_gbs = P_cf[kmasks]
    p_gbs = w_gbs / w_gbs.sum()
    out["sector"] = gbs.sector_report(A, c, k, P_cf=P_cf, sizes=sizes)
    hk = h[kmasks]
    out["frac_k_subsets_no_perfect_matching"] = float(np.mean(hk == 0))
    out["frac_optimal_sets_no_perfect_matching"] = float(np.mean(hk[e == opt] == 0))

    # proxy audit: hafnian^2 vs edge count, globally and within one swap of an optimum
    out["spearman_haf2_edges_all"] = float(spearmanr(hk ** 2, e).statistic)
    opt_masks = kmasks[e == opt]
    near = np.zeros(kmasks.size, bool)
    for om in opt_masks[:50]:
        near |= popcount(kmasks ^ om) <= 2
    out["near_opt_sets"] = int(near.sum())
    out["spearman_haf2_edges_near_opt"] = (float(spearmanr(hk[near] ** 2, e[near]).statistic)
                                          if near.sum() > 3 and np.ptp(hk[near]) > 0 else None)
    out["argmax_haf_ratio"] = float(e[np.argmax(hk ** 2)] / opt)

    # ---- classical samplers (exact laws)
    deg = A.sum(axis=1)
    pi_gbs = samplers.inclusion_marginals(p_gbs, bits)
    nbar = samplers.device_mean_photons(A, c)
    p_unif = np.full(kmasks.size, 1.0 / kmasks.size)
    p_deg = samplers.successive_sampling_dist(np.maximum(deg, 1e-12), k, levels, kmasks)
    p_nbar = samplers.successive_sampling_dist(np.maximum(nbar, 1e-12), k, levels, kmasks)
    p_gm = samplers.successive_sampling_dist(np.maximum(pi_gbs, 1e-12), k, levels, kmasks)
    p_me, _, me_err = samplers.cps_fit(bits, pi_gbs)
    out["maxent_marginal_fit_err"] = me_err
    out["gbs_marginal_successive_err"] = float(np.max(np.abs(samplers.inclusion_marginals(p_gm, bits) - pi_gbs)))
    dists = {"uniform": p_unif, "degree": p_deg, "photon-mean": p_nbar, "gbs-marginal": p_gm,
             "maxent-marginal": p_me, "gbs-pnr": p_gbs}

    # ---- threshold detectors at the same c: exactly-k clicks, and >= k clicks shrunk greedily to k
    if do_threshold:
        t0 = time.perf_counter()
        P_thr = gbs.threshold_click_probs(A, c, levels=levels)
        timings["gbs_threshold_all_subsets_s"] = time.perf_counter() - t0
        w_thr = P_thr[kmasks]
        dists["gbs-threshold"] = w_thr / w_thr.sum()
        out["threshold"] = threshold_report(A, k, P_thr, sizes, e_all, kmasks, opt, S_grid)
    out["P_cf_over_N"] = {int(N): float(P_cf[sizes == N].sum()) for N in range(0, n + 1, 2)}

    out["arms"] = {a: _summary(p, e, k, S_grid, opt) for a, p in dists.items()}
    # the same arms counted per device shot (post-selection: only a fraction q of shots yields a usable k-set)
    per_shot = {"gbs-pnr": (samplers.best_of_S(p_gbs, e, S_grid, q=out["sector"]["P_cf_k"]) / opt).tolist()}
    if do_threshold:
        per_shot["gbs-threshold"] = (samplers.best_of_S(dists["gbs-threshold"], e, S_grid,
                                                        q=out["threshold"]["P_exactly_k_clicks"]) / opt).tolist()
        per_shot["gbs-threshold-shrunk"] = out["threshold"].pop("_shrunk_best_ratio_per_shot")
    out["per_shot"] = per_shot
    out["arms_marginal_l1_vs_gbs"] = {a: float(np.abs(samplers.inclusion_marginals(p, bits) - pi_gbs).sum())
                                      for a, p in dists.items()}
    out["tv_vs_gbs"] = {a: float(0.5 * np.abs(p - p_gbs).sum()) for a, p in dists.items()}

    # ---- emulated device and local search, seeded per instance
    rng = instance_rng(seed, name + "/mc")
    Smax = max(S_grid)
    idx = np.searchsorted(np.arange(1, Smax + 1), S_grid)
    mc = {}
    for a in ("uniform", "gbs-pnr", "maxent-marginal", "degree"):
        draws = rng.choice(kmasks.size, size=(reps, Smax), p=dists[a])
        curve = np.maximum.accumulate(e[draws], axis=1)[:, idx] / opt
        mc[a] = {"mean": curve.mean(0).tolist(), "sd": curve.std(0).tolist()}
    out["mc_device"] = mc
    t0 = time.perf_counter()
    samplers.successive_sample(np.maximum(deg, 1e-12), k, rng, 300)
    timings["degree_sampler_per_sample_s"] = (time.perf_counter() - t0) / 300
    t0 = time.perf_counter()
    rng.choice(kmasks.size, size=2000, p=p_gbs)
    timings["gbs_table_lookup_per_sample_s"] = (time.perf_counter() - t0) / 2000

    ls = {}
    lrng = instance_rng(seed, name + "/ls")
    t0 = time.perf_counter()
    curves = np.stack([samplers.local_search(A, k, Smax, lrng) for _ in range(reps)])
    timings["ls_per_eval_s"] = (time.perf_counter() - t0) / (reps * Smax)
    ls["uniform-start"] = curves[:, idx] / opt

    def gbs_start(r):
        m = int(kmasks[r.choice(kmasks.size, p=p_gbs)])
        return samplers.bool_from_mask(m, n)

    curves_g = np.stack([samplers.local_search(A, k, Smax, lrng, start=gbs_start) for _ in range(reps)])
    ls["gbs-start"] = curves_g[:, idx] / opt
    gbool = samplers.bool_from_mask(g, n)
    curves_q = np.stack([samplers.local_search(A, k, Smax, lrng, first=gbool) for _ in range(reps)])
    ls["greedy-start"] = curves_q[:, idx] / opt
    out["local_search"] = {a: {"mean": v.mean(0).tolist(), "sd": v.std(0).tolist(),
                               "p_found_opt": (v >= 1 - 1e-12).mean(0).tolist()} for a, v in ls.items()}

    # ---- sensitivity to the squeezing scale c (mean photon number)
    if sweep_factors:
        sw = []
        for f in sweep_factors:
            cf = gbs.scale_for_mean_photons(s, f * k)
            Pf, _, _ = gbs.pnr_collision_free(A, cf, levels=levels)
            row = {"factor": f, **gbs.sector_report(A, cf, k, P_cf=Pf, sizes=sizes)}
            pk = Pf[kmasks] / Pf[kmasks].sum()
            row["pnr_tv_vs_default"] = float(0.5 * np.abs(pk - p_gbs).sum())
            if do_threshold:
                Pt = gbs.threshold_click_probs(A, cf, levels=levels)
                tr = threshold_report(A, k, Pt, sizes, e_all, kmasks, opt, S_grid)
                tr.pop("_shrunk_best_ratio_per_shot", None)
                row["threshold"] = {kk: tr[kk] for kk in ("P_exactly_k_clicks", "P_at_least_k_clicks",
                                                          "exact_k_mean_ratio", "exact_k_p_opt",
                                                          "shrunk_mean_ratio", "uniform_shrunk_mean_ratio",
                                                          "mean_clicks_given_ge_k")}
            sw.append(row)
        out["sweep"] = sw
    out["c"] = c
    out["timings"] = timings
    return out


def threshold_report(A, k, P_thr, sizes, e_all, kmasks, opt, S_grid) -> dict:
    n = np.asarray(A).shape[0]
    allm = np.arange(1 << n, dtype=np.int64)
    ge = sizes >= k
    P_ge = float(P_thr[ge].sum())
    rep = {"P_exactly_k_clicks": float(P_thr[sizes == k].sum()), "P_at_least_k_clicks": P_ge}
    pk = P_thr[kmasks] / P_thr[kmasks].sum()
    ek = e_all[kmasks]
    rep["exact_k_mean_ratio"] = float(pk @ ek) / opt
    rep["exact_k_p_opt"] = samplers.p_opt(pk, ek)
    big = allm[ge]
    shr = samplers.shrink_masks(A, big, k)
    w = P_thr[ge] / P_ge
    e_shr = e_all[shr]
    rep["mean_clicks_given_ge_k"] = float(w @ sizes[ge])
    rep["frac_ge_k_needing_shrink"] = float(w[sizes[ge] > k].sum())
    rep["shrunk_mean_ratio"] = float(w @ e_shr) / opt
    rep["shrunk_p_opt"] = float(w[e_shr == opt].sum())
    rep["shrunk_best_ratio"] = (samplers.best_of_S(w, e_shr, S_grid) / opt).tolist()
    rep["_shrunk_best_ratio_per_shot"] = (samplers.best_of_S(w, e_shr, S_grid, q=P_ge) / opt).tolist()
    # control: uniform subset of the same size as the click set, through the same shrink
    size_law = np.array([P_thr[sizes == N].sum() for N in range(n + 1)]) / P_ge
    from math import comb
    binom = np.array([comb(n, N) for N in range(n + 1)], float)
    wu = size_law[sizes[big]] / binom[sizes[big]]
    rep["uniform_shrunk_mean_ratio"] = float(wu @ e_shr) / opt
    rep["uniform_shrunk_p_opt"] = float(wu[e_shr == opt].sum())
    rep["uniform_shrunk_best_ratio"] = (samplers.best_of_S(wu, e_shr, S_grid) / opt).tolist()
    return rep
