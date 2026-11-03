"""Per-instance evaluation, the r / inner-product sweeps and the wall-clock-vs-users study."""
from __future__ import annotations

import time

import numpy as np
from qcore.stats import bootstrap_ci

from .baselines import exact_truncated_svd, fold_in_scores, popularity_scores, randomized_svd
from .data import Instance, make_instance
from .metrics import (excess_error, fro2, l2_sample_hit_rate, precision_recall_at_k, relative_error,
                      sampled_topk_precision, topk_unobserved)

N_SAMPLES_IDEAL = (10, 30, 100, 300, 1000)
from .sq import SQMatrix
from .tang import build_subspace, estimate_coefficients, sample_recommendations, top_from_samples

KIND_ID = {"l2": 1, "uniform": 2}


def ci(x, seed: int = 0, n_boot: int = 1000) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    if x.size == 1 or np.ptp(x) == 0:
        return {"mean": float(x.mean()), "lo": float(x.mean()), "hi": float(x.mean()), "n": int(x.size)}
    m, lo, hi = bootstrap_ci(x, n_boot=n_boot, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": int(x.size)}


def _rec_metrics(recs, rel):
    p, r = precision_recall_at_k(recs, rel)
    return p, r


def instance_stats(inst: Instance, k: int, seed: int):
    A = inst.A_train
    V, s, t_exact = exact_truncated_svd(A, k, seed)
    f2 = fro2(A)
    opt_resid2 = max(f2 - float(np.sum(s ** 2)), 0.0)
    return V, s, t_exact, f2, opt_resid2


def evaluate_instance(inst: Instance, k: int, r: int, c: int, n_ip: int, n_groups: int, n_rec: int, algo_seeds,
                      run_seed: int, max_trials: int = 50_000, n_users: int | None = None, log=print) -> dict:
    """All arms on one instance.  Returns scalars per (arm, algorithm seed) and per-user arrays for pooled CIs."""
    A = inst.A_train
    users = np.flatnonzero(inst.eval_ok)
    if n_users is not None:
        users = users[:n_users]
    U = users.size
    obs, rel = inst.observed_eval[users], inst.relevant[users]
    Aev = inst.A_eval[users]
    V, s, t_exact, f2, opt_resid2 = instance_stats(inst, k, inst.seed)
    kF = float(np.sqrt(f2) / s[-1])
    out = {"name": inst.name, "family": inst.family, "m": inst.m, "n": inst.n, "k": k, "density": inst.density,
           "seed": inst.seed, "meta": inst.meta, "n_users": int(U),
           "spectrum": {"fro_over_sigma_k": kF, "sigma1_over_sigmak": float(s[0] / s[-1]),
                        "tail_rel": float(np.sqrt(opt_resid2 / f2)),
                        "r_theory_dkm": float(16 * k * kF ** 4)},
           "arms": {}, "per_user": {}}
    W_ex = fold_in_scores(Aev, V)
    p, rc = _rec_metrics(topk_unobserved(W_ex, obs), rel)
    hit_ex = l2_sample_hit_rate(W_ex, obs, rel)
    out["arms"]["exact_svd"] = {"rel_err": float(np.sqrt(opt_resid2 / f2)), "excess": 0.0, "time_s": t_exact}
    out["per_user"]["exact_svd"] = {"prec": p, "rec": rc, "ideal_l2_hit": hit_ex}
    rng_ideal = np.random.default_rng([run_seed, inst.seed, 33])
    for ns in sorted(set(N_SAMPLES_IDEAL) | {n_rec}):
        out["per_user"]["exact_svd"][f"prec_sampled_N{ns}"] = sampled_topk_precision(W_ex, obs, rel, ns, rng_ideal)
    # randomized SVD (Halko), seeded per instance
    Vr, _, t_r = randomized_svd(A, k, np.random.default_rng([run_seed, inst.seed, 11]))
    W_r = fold_in_scores(Aev, Vr)
    p, rc = _rec_metrics(topk_unobserved(W_r, obs), rel)
    out["arms"]["rsvd"] = {"rel_err": relative_error(A, Vr), "excess": excess_error(A, Vr, opt_resid2), "time_s": t_r}
    out["per_user"]["rsvd"] = {"prec": p, "rec": rc, "l2_hit": l2_sample_hit_rate(W_r, obs, rel)}
    Vq, _, t_q = randomized_svd(A, k, np.random.default_rng([run_seed, inst.seed, 12]), n_iter=2)
    p, rc = _rec_metrics(topk_unobserved(fold_in_scores(Aev, Vq), obs), rel)
    out["arms"]["rsvd_q2"] = {"rel_err": relative_error(A, Vq), "excess": excess_error(A, Vq, opt_resid2), "time_s": t_q}
    out["per_user"]["rsvd_q2"] = {"prec": p, "rec": rc}
    # popularity and uniform random items
    t0 = time.perf_counter()
    pop = popularity_scores(A)
    t_pop = time.perf_counter() - t0
    p, rc = _rec_metrics(topk_unobserved(np.tile(pop, (U, 1)), obs), rel)
    out["arms"]["popularity"] = {"time_s": t_pop}
    out["per_user"]["popularity"] = {"prec": p, "rec": rc}
    rng_rand = np.random.default_rng([run_seed, inst.seed, 99])
    p, rc = _rec_metrics(topk_unobserved(rng_rand.random((U, inst.n)), obs), rel)
    out["per_user"]["random"] = {"prec": p, "rec": rc}
    # SQ structures (training matrix for the subspace, held-out rows for the user queries)
    sq = SQMatrix(A)
    squ = SQMatrix(Aev)
    out["sq"] = {"csr_s": sq.csr_time_s, "tree_s": sq.tree_time_s, "bytes": sq.nbytes, "nnz": sq.nnz}
    for kind in ("l2", "uniform"):
        arm = "tang" if kind == "l2" else "uniform_ctrl"
        per = {key: [] for key in ("prec_readout", "prec_sampled", "rec_sampled", "sample_hit", "prec_exactproj",
                                    "l2_hit_exactproj", "row_err_vs_exact", "row_err_vs_own", "entry_err_vs_exact",
                                    "gap_sampled_vs_rsvd")}
        scal = []
        for a in algo_seeds:
            rng = np.random.default_rng([run_seed, inst.seed, int(a), KIND_ID[kind]])
            model = build_subspace(sq, k, r, c, rng, kind)
            Vh = model.vhat()
            W_fkv = fold_in_scores(Aev, Vh)
            pe, _ = _rec_metrics(topk_unobserved(W_fkv, obs), rel)
            t1 = time.perf_counter()
            lam, cip = estimate_coefficients(squ, np.arange(U), model, n_ip, n_groups, rng, kind)
            t_ip = time.perf_counter() - t1
            W_t = lam @ Vh.T
            pr_, _ = _rec_metrics(topk_unobserved(W_t, obs), rel)
            t2 = time.perf_counter()
            top, first10, trials, accepted, disc, short, sq_q = [], [], 0, 0, 0, 0, 0
            for u in range(U):
                o = sample_recommendations(sq, squ, u, model, lam[u], n_rec, rng, max_trials=max_trials)
                top.append(top_from_samples(o["items"], o["values"]))
                f = o["items"][:10]
                first10.append(rel[u, f].sum() / 10.0 if f else 0.0)
                trials += o["trials"]
                accepted += o["accepted"]
                disc += o["discarded_observed"]
                short += int(len(o["items"]) < n_rec)
                sq_q += o["entry_queries"]
            t_samp = time.perf_counter() - t2
            ps, rs = _rec_metrics(np.array(top), rel)
            nx = np.linalg.norm(W_ex, axis=1)
            nf = np.linalg.norm(W_fkv, axis=1)
            rms = nx / np.sqrt(inst.n)
            per["prec_readout"].append(pr_)
            per["prec_sampled"].append(ps)
            per["rec_sampled"].append(rs)
            per["sample_hit"].append(np.array(first10))
            per["prec_exactproj"].append(pe)
            per["l2_hit_exactproj"].append(l2_sample_hit_rate(W_fkv, obs, rel))
            per["row_err_vs_exact"].append(np.linalg.norm(W_t - W_ex, axis=1) / np.maximum(nx, 1e-300))
            per["row_err_vs_own"].append(np.linalg.norm(W_t - W_fkv, axis=1) / np.maximum(nf, 1e-300))
            per["entry_err_vs_exact"].append(np.mean(np.abs(W_t - W_ex), axis=1) / np.maximum(rms, 1e-300))
            per["gap_sampled_vs_rsvd"].append(ps - out["per_user"]["rsvd"]["prec"])
            scal.append({
                "algo_seed": int(a), "excess": excess_error(A, Vh, opt_resid2), "rel_err": relative_error(A, Vh),
                "orth_defect": float(np.linalg.norm(Vh.T @ Vh - np.eye(model.k), 2)),
                "distinct_rows": int(model.urows.size), "t_subspace_s": model.time_s,
                "t_coeff_per_user_s": t_ip / max(U, 1), "t_sample_per_user_s": t_samp / max(U, 1),
                "trials_per_accept": trials / max(accepted, 1), "accept_rate": accepted / max(trials, 1),
                "discarded_observed_frac": disc / max(accepted, 1), "users_short": short,
                "queries_subspace": model.cost["entry_queries"],
                "samples_subspace": model.cost["row_samples"] + model.cost["entry_samples"],
                "queries_coeff_per_user": cip["entry_queries"] / max(U, 1),
                "samples_coeff_per_user": cip["entry_samples"] / max(U, 1),
                "queries_sample_per_user": sq_q / max(U, 1), "trials_per_user": trials / max(U, 1),
            })
        out["arms"][arm] = {"per_seed": scal,
                            "excess_mean": float(np.mean([x["excess"] for x in scal])),
                            "rel_err_mean": float(np.mean([x["rel_err"] for x in scal]))}
        out["per_user"][arm] = {key: np.concatenate(v) for key, v in per.items()}
    log(f"  {inst.name:34s} ‖A‖F/σk={kF:7.1f} | prec@10 exact {out['per_user']['exact_svd']['prec'].mean():.3f} "
        f"rsvd {out['per_user']['rsvd']['prec'].mean():.3f} pop {out['per_user']['popularity']['prec'].mean():.3f} "
        f"rand {out['per_user']['random']['prec'].mean():.3f} | tang sampled {out['per_user']['tang']['prec_sampled'].mean():.3f} "
        f"readout {out['per_user']['tang']['prec_readout'].mean():.3f} exactproj {out['per_user']['tang']['prec_exactproj'].mean():.3f} "
        f"| unif sampled {out['per_user']['uniform_ctrl']['prec_sampled'].mean():.3f} | excess tang {out['arms']['tang']['excess_mean']:.4f} "
        f"unif {out['arms']['uniform_ctrl']['excess_mean']:.4f} rsvd {out['arms']['rsvd']['excess']:.5f} | "
        f"t exact {t_exact:.2f}s rsvd {t_r:.3f}s tang V̂ {np.mean([x['t_subspace_s'] for x in out['arms']['tang']['per_seed']]):.3f}s")
    return out


def summarise_instances(rows: list, seed: int) -> dict:
    """Pool per-user values over instance seeds and algorithm seeds; bootstrap CIs."""
    res = {"n_instances": len(rows), "spectrum": {}, "arms": {}}
    for key in rows[0]["spectrum"]:
        res["spectrum"][key] = float(np.mean([r["spectrum"][key] for r in rows]))
    res["meta"] = {key: float(np.mean([r["meta"][key] for r in rows])) for key in rows[0]["meta"]
                   if isinstance(rows[0]["meta"][key], (int, float)) and rows[0]["meta"][key] is not None}
    res["n_users_per_instance"] = float(np.mean([r["n_users"] for r in rows]))
    for arm in rows[0]["per_user"]:
        a = {}
        for metric in rows[0]["per_user"][arm]:
            a[metric] = ci(np.concatenate([r["per_user"][arm][metric] for r in rows]), seed=seed)
        res["arms"][arm] = a
    for arm in ("exact_svd", "rsvd", "rsvd_q2", "popularity"):
        for key in ("rel_err", "excess", "time_s"):
            if key in rows[0]["arms"].get(arm, {}):
                res["arms"][arm][key] = ci([r["arms"][arm][key] for r in rows], seed=seed)
    for arm in ("tang", "uniform_ctrl"):
        ps = [x for r in rows for x in r["arms"][arm]["per_seed"]]
        for key in ps[0]:
            if key == "algo_seed":
                continue
            res["arms"][arm][key] = ci([x[key] for x in ps], seed=seed)
    res["sq"] = {"tree_s": float(np.mean([r["sq"]["tree_s"] for r in rows])),
                 "csr_s": float(np.mean([r["sq"]["csr_s"] for r in rows])),
                 "bytes_total": float(np.mean([r["sq"]["bytes"]["total"] for r in rows])),
                 "nnz": float(np.mean([r["sq"]["nnz"] for r in rows]))}
    return res


def r_sweep(inst: Instance, k: int, r_list, n_ip: int, n_groups: int, n_rec: int, algo_seeds, run_seed: int,
            n_users: int, max_trials: int = 30_000) -> dict:
    """Error and precision against the number of sampled rows r (= c) for the l2 algorithm and the uniform control."""
    A = inst.A_train
    users = np.flatnonzero(inst.eval_ok)[:n_users]
    U = users.size
    obs, rel = inst.observed_eval[users], inst.relevant[users]
    Aev = inst.A_eval[users]
    V, s, _, f2, opt_resid2 = instance_stats(inst, k, inst.seed)
    W_ex = fold_in_scores(Aev, V)
    p_ex = precision_recall_at_k(topk_unobserved(W_ex, obs), rel)[0]
    Vr, _, _ = randomized_svd(A, k, np.random.default_rng([run_seed, inst.seed, 11]))
    p_r = precision_recall_at_k(topk_unobserved(fold_in_scores(Aev, Vr), obs), rel)[0]
    p_pop = precision_recall_at_k(topk_unobserved(np.tile(popularity_scores(A), (U, 1)), obs), rel)[0]
    p_ideal = sampled_topk_precision(W_ex, obs, rel, n_rec, np.random.default_rng([run_seed, inst.seed, 33]))
    sq, squ = SQMatrix(A), SQMatrix(Aev)
    res = {"name": inst.name, "family": inst.family, "fro_over_sigma_k": float(np.sqrt(f2) / s[-1]),
           "prec_exact": float(p_ex.mean()), "prec_rsvd": float(p_r.mean()), "prec_pop": float(p_pop.mean()),
           "prec_exact_sampled": float(p_ideal.mean()), "n_rec": int(n_rec),
           "excess_rsvd": excess_error(A, Vr, opt_resid2), "r": list(map(int, r_list)), "arms": {}}
    for kind in ("l2", "uniform"):
        arm = "tang" if kind == "l2" else "uniform_ctrl"
        rows = []
        for r in r_list:
            vals = {"excess": [], "prec_exactproj": [], "prec_readout": [], "prec_sampled": [], "t_subspace_s": [],
                    "trials_per_accept": [], "distinct_rows": []}
            for a in algo_seeds:
                rng = np.random.default_rng([run_seed, inst.seed, int(a), KIND_ID[kind], int(r)])
                model = build_subspace(sq, k, int(r), int(r), rng, kind)
                Vh = model.vhat()
                vals["excess"].append(excess_error(A, Vh, opt_resid2))
                vals["t_subspace_s"].append(model.time_s)
                vals["distinct_rows"].append(int(model.urows.size))
                vals["prec_exactproj"].append(precision_recall_at_k(topk_unobserved(fold_in_scores(Aev, Vh), obs), rel)[0].mean())
                lam, _ = estimate_coefficients(squ, np.arange(U), model, n_ip, n_groups, rng, kind)
                vals["prec_readout"].append(precision_recall_at_k(topk_unobserved(lam @ Vh.T, obs), rel)[0].mean())
                top, trials, acc = [], 0, 0
                for u in range(U):
                    o = sample_recommendations(sq, squ, u, model, lam[u], n_rec, rng, max_trials=max_trials)
                    top.append(top_from_samples(o["items"], o["values"]))
                    trials += o["trials"]
                    acc += o["accepted"]
                vals["prec_sampled"].append(precision_recall_at_k(np.array(top), rel)[0].mean())
                vals["trials_per_accept"].append(trials / max(acc, 1))
            rows.append({key: ci(v, seed=run_seed) for key, v in vals.items()})
        res["arms"][arm] = rows
    res["dkm_bound"] = [float(2 * np.sqrt(k / r)) for r in r_list]
    return res


def ip_sweep(inst: Instance, k: int, r: int, n_ip_list, n_groups: int, algo_seeds, run_seed: int, n_users: int) -> dict:
    """Coefficient and preference-row error against the number of inner-product samples (fixed subspace)."""
    A = inst.A_train
    users = np.flatnonzero(inst.eval_ok)[:n_users]
    U = users.size
    obs, rel = inst.observed_eval[users], inst.relevant[users]
    Aev = inst.A_eval[users]
    V, *_ = instance_stats(inst, k, inst.seed)
    W_ex = fold_in_scores(Aev, V)
    sq, squ = SQMatrix(A), SQMatrix(Aev)
    res = {"name": inst.name, "r": int(r), "n_ip": list(map(int, n_ip_list)), "rows": []}
    models = [build_subspace(sq, k, r, r, np.random.default_rng([run_seed, inst.seed, int(a), 1, r])) for a in algo_seeds]
    for nip in n_ip_list:
        vals = {"coef_rel_err": [], "row_err_vs_own": [], "row_err_vs_exact": [], "prec_readout": [], "queries_per_user": []}
        for a, model in zip(algo_seeds, models):
            Vh = model.vhat()
            lam_exact = np.asarray(Aev @ Vh)
            W_fkv = lam_exact @ Vh.T
            rng = np.random.default_rng([run_seed, inst.seed, int(a), 5, int(nip)])
            lam, cost = estimate_coefficients(squ, np.arange(U), model, int(nip), n_groups, rng)
            W_t = lam @ Vh.T
            vals["coef_rel_err"].append(np.linalg.norm(lam - lam_exact, axis=1) / np.maximum(np.linalg.norm(lam_exact, axis=1), 1e-300))
            vals["row_err_vs_own"].append(np.linalg.norm(W_t - W_fkv, axis=1) / np.maximum(np.linalg.norm(W_fkv, axis=1), 1e-300))
            vals["row_err_vs_exact"].append(np.linalg.norm(W_t - W_ex, axis=1) / np.maximum(np.linalg.norm(W_ex, axis=1), 1e-300))
            vals["prec_readout"].append(precision_recall_at_k(topk_unobserved(W_t, obs), rel)[0])
            vals["queries_per_user"].append(np.array([cost["entry_queries"] / U]))
        res["rows"].append({key: ci(np.concatenate(v), seed=run_seed) for key, v in vals.items()})
    nnz_u = np.diff(Aev.indptr)
    res["exact_projection_queries_per_user"] = {"mean_nnz_row": float(nnz_u.mean()), "times_r": float(nnz_u.mean() * r)}
    return res


def _best_time(fn, repeats: int):
    best, val = np.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        val = fn()
        best = min(best, time.perf_counter() - t0)
    return best, val


def scaling_study(m_list, n: int, k: int, density: float, r_list, n_ip: int, n_groups: int, n_rec: int,
                  run_seed: int, n_eval: int, exact_max_m: int, repeats: int = 3, log=print) -> dict:
    """Wall-clock against the number of users at fixed n, density, k and r: SQ build, Tang (subspace + one user),
    randomized SVD, exact truncated SVD."""
    rows = []
    for m in m_list:
        inst = make_instance("lowrank", int(m) + n_eval, n, k, density, seed=run_seed, n_eval=n_eval)
        A = inst.A_train
        users = np.flatnonzero(inst.eval_ok)
        Aev = inst.A_eval[users]
        obs, rel = inst.observed_eval[users], inst.relevant[users]
        row = {"m_train": int(A.shape[0]), "nnz": int(A.nnz)}
        t_sq, sq = _best_time(lambda: SQMatrix(A), repeats)
        row["sq_total_s"] = t_sq
        row["sq_tree_s"] = sq.tree_time_s
        row["sq_csr_s"] = sq.csr_time_s
        row["sq_bytes"] = sq.nbytes
        squ = SQMatrix(Aev)
        t_r, (Vr, _, _) = _best_time(lambda: randomized_svd(A, k, np.random.default_rng([run_seed, int(m), 11])), repeats)
        row["rsvd_s"] = t_r
        t_q, (Vq, _, _) = _best_time(lambda: randomized_svd(A, k, np.random.default_rng([run_seed, int(m), 12]), n_iter=2), repeats)
        row["rsvd_q2_s"] = t_q
        row["prec_rsvd_q2"] = float(precision_recall_at_k(topk_unobserved(fold_in_scores(Aev, Vq), obs), rel)[0].mean())
        row["prec_rsvd"] = float(precision_recall_at_k(topk_unobserved(fold_in_scores(Aev, Vr), obs), rel)[0].mean())
        if m <= exact_max_m:
            t_e, (V, s, _) = _best_time(lambda: exact_truncated_svd(A, k, run_seed, method="arpack"), 1)
            row["exact_s"] = t_e
        row["tang"] = {}
        for r in r_list:
            rng = np.random.default_rng([run_seed, int(m), 1, int(r)])
            sq.reset_counters()
            t_b, model = _best_time(lambda: build_subspace(sq, k, int(r), int(r), rng), max(1, repeats - 1))
            build_cost = sq.cost()
            lat, qcount, nreads = [], [], []
            for u in range(min(20, users.size)):
                squ.reset_counters()
                sq.reset_counters()
                t0 = time.perf_counter()
                lam, cip = estimate_coefficients(squ, np.array([u]), model, n_ip, n_groups, rng)
                o = sample_recommendations(sq, squ, u, model, lam[0], n_rec, rng, max_trials=30_000)
                lat.append(time.perf_counter() - t0)
                qcount.append(cip["entry_queries"] + o["entry_queries"])
                nreads.append(squ.cost()["node_reads"] + sq.cost()["node_reads"])
            lam_all, _ = estimate_coefficients(squ, np.arange(users.size), model, n_ip, n_groups, rng)
            prec_t = float(precision_recall_at_k(topk_unobserved(lam_all @ model.vhat().T, obs), rel)[0].mean())
            row["tang"][str(r)] = {"subspace_s": t_b, "user_s_median": float(np.median(lat)),
                                   "queries_per_user": float(np.mean(qcount)), "node_reads_per_user": float(np.mean(nreads)),
                                   "subspace_queries": int(model.cost["entry_queries"]),
                                   "subspace_node_reads": int(build_cost["node_reads"]), "prec_readout": prec_t}
        rows.append(row)
        tt = row["tang"]
        log(f"  m={row['m_train']:7d} nnz={row['nnz']:9d} | SQ trees {row['sq_tree_s']:.3f}s (+csr {row['sq_csr_s']:.3f}s, "
            f"{row['sq_bytes']['total'] / 2**20:.0f} MiB) | rSVD {t_r:.3f}s p@10 {row['prec_rsvd']:.3f} (q=2: {t_q:.3f}s, {row['prec_rsvd_q2']:.3f}) | "
            + (f"exact {row['exact_s']:.2f}s | " if "exact_s" in row else "")
            + " | ".join(f"Tang r={r}: V̂ {v['subspace_s']:.3f}s user {v['user_s_median'] * 1e3:.1f}ms p@10 {v['prec_readout']:.3f}"
                         for r, v in tt.items()))
        del inst, A, sq, squ
    return {"n": n, "k": k, "density": density, "r": list(map(int, r_list)), "rows": rows}


def _first_crossing(x, gap, extrapolate):
    """Smallest x at which gap(x) = t_rSVD − t_Tang turns positive: log-linear interpolation between measured points,
    the fitted straight line beyond the largest one, 'below_range' if rSVD is already slower at the smallest x."""
    x = np.asarray(x, float)
    gap = np.asarray(gap, float)
    if gap[0] > 0:
        return float(x[0]), "below_range"
    for i in range(1, x.size):
        if gap[i] > 0 >= gap[i - 1]:
            f = -gap[i - 1] / (gap[i] - gap[i - 1])
            return float(np.exp(np.log(x[i - 1]) + f * (np.log(x[i]) - np.log(x[i - 1])))), "measured"
    v = extrapolate()
    return (float(v), "extrapolated") if np.isfinite(v) and v > 0 else (float("inf"), "none")


def crossover(scal: dict) -> dict:
    """Where does the whole randomized-SVD factorisation start to cost more than Tang's one-user latency
    (subspace + one user), with the SQ build assumed free, with the trees charged, and with CSR + trees charged?
    Measured points first; beyond the largest m a straight line t = a + b·nnz fitted over the larger sizes."""
    rows = scal["rows"]
    nnz = np.array([r["nnz"] for r in rows], float)
    m = np.array([r["m_train"] for r in rows], float)
    big = nnz >= np.quantile(nnz, 0.3)

    def fit(y):
        y = np.asarray(y, float)
        X = np.c_[np.ones(big.sum()), nnz[big]]
        coef, *_ = np.linalg.lstsq(X, y[big], rcond=None)
        return float(coef[0]), float(coef[1])

    t_tree = np.array([r["sq_tree_s"] for r in rows])
    t_sq = np.array([r["sq_total_s"] for r in rows])
    a_t, b_t = fit(t_tree)
    a_s, b_s = fit(t_sq)
    dens = scal["density"] * scal["n"]
    out = {"tree_fit": {"a_s": a_t, "b_s_per_nnz": b_t}, "sq_total_fit": {"a_s": a_s, "b_s_per_nnz": b_s},
           "sq_bytes_per_nnz": float(rows[-1]["sq_bytes"]["total"] / rows[-1]["nnz"]), "rsvd_fit": {}, "per_r": {}}
    for variant in ("rsvd_s", "rsvd_q2_s"):
        a_r, b_r = fit([r[variant] for r in rows])
        out["rsvd_fit"][variant] = {"a_s": a_r, "b_s_per_nnz": b_r}
    for r in scal["r"]:
        sub = np.array([row["tang"][str(r)]["subspace_s"] for row in rows])
        usr = np.array([row["tang"][str(r)]["user_s_median"] for row in rows])
        L = float(np.median(sub + usr))
        user = float(np.median(usr))
        d = {"tang_one_user_latency_s": L, "tang_per_user_s": user, "tang_subspace_s": float(np.median(sub))}
        for variant, tag in (("rsvd_s", ""), ("rsvd_q2_s", "_q2")):
            a_r, b_r = out["rsvd_fit"][variant]["a_s"], out["rsvd_fit"][variant]["b_s_per_nnz"]
            t_r = np.array([row[variant] for row in rows])
            for label, extra, a_x, b_x in (("sq_free", 0.0, 0.0, 0.0), ("with_trees", t_tree, a_t, b_t),
                                           ("with_csr_and_trees", t_sq, a_s, b_s)):
                ext = (lambda a_x=a_x, b_x=b_x: ((L + a_x - a_r) / (b_r - b_x) / dens) if b_r > b_x else np.inf)
                users, kind = _first_crossing(m, t_r - (L + extra), ext)
                d[f"crossover_users_{label}{tag}"] = users
                d[f"crossover_kind_{label}{tag}"] = kind
            t_big = float(t_r[-1])
            t_1e6 = a_r + b_r * 1e6 * dens
            d.update({f"rsvd_over_tree_cost_per_nnz{tag}": float(b_r / b_t) if b_t > 0 else None,
                      f"tang_per_user_over_rsvd_amortised{tag}": float(user / (t_big / rows[-1]["m_train"])),
                      # users Tang can serve before one rSVD factorisation (which serves everyone) is cheaper
                      f"break_even_users_at_largest_m{tag}": float((t_big - d["tang_subspace_s"]) / user),
                      f"rsvd_s_extrapolated_1e6_users{tag}": float(t_1e6),
                      f"break_even_users_at_1e6_users{tag}": float((t_1e6 - d["tang_subspace_s"]) / user),
                      f"sq_mib_at_crossover{tag}": float(out["sq_bytes_per_nnz"] * d[f"crossover_users_sq_free{tag}"] * dens / 2**20)})
        out["per_r"][str(r)] = d
    return out
