"""MPS density models for anomaly detection on log-derived tabular features.

Quantum-inspired, classical only: no qubits, no circuits, no qcore backend.  ``--backend`` is
accepted for contract compatibility and ignored; ``results.json`` records
``"backend": "none (classical tensor network)"``.  See README.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from mps_logs.common import parse_args, write_results
from mps_logs.baselines import RBF_MULTIPLIERS, fit_baselines, metric_block, per_type_auc
from mps_logs.data import ANOMALY_TYPES, FEATURE_NAMES, generate_dataset, minmax_apply, minmax_fit
from mps_logs.mps import (ProductState, effective_rank, feature_map, fit_mps, kde_cosine_score,
                          mps_from_data, random_mps)
from mps_logs.plotting import (plot_auc_vs_chi, plot_entanglement, plot_roc, plot_training_curve)

BACKEND = "none (classical tensor network)"
CHI_FULL = (1, 2, 4, 8, 16)
CHI_QUICK = (1, 2, 4)
N_PERM = 3


def ci95(vals):
    a = np.asarray(vals, float)
    if a.size < 2:
        return float(a.mean()), 0.0
    return float(a.mean()), float(sps.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))


def main():
    args = parse_args("MPS anomaly detection on log-derived tabular features", lambda p: (
        p.add_argument("--sweeps", type=int, default=0, help="override DMRG sweeps"),
        p.add_argument("--seeds", type=int, default=0, help="override number of data seeds")))
    t0 = time.perf_counter()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.quick:
        chis, sweeps, n_seeds = CHI_QUICK, 3, 1
        n_train, n_test_benign, n_anom = 1000, 500, 12
        n_boot = 200
    else:
        chis, sweeps, n_seeds = CHI_FULL, 6, 3
        n_train, n_test_benign, n_anom = 5000, 2000, 60
        n_boot = 400
    sweeps = args.sweeps or sweeps
    n_seeds = args.seeds or n_seeds
    seed_list = [args.seed + s for s in range(n_seeds)]

    cfg = {"chis": list(chis), "sweeps": sweeps, "seeds": seed_list, "n_train": n_train,
           "n_test_benign": n_test_benign, "n_anom_per_type": n_anom,
           "anomaly_types": list(ANOMALY_TYPES), "n_features": len(FEATURE_NAMES),
           "feature_map": "phi(x)=[cos(pi x/2), sin(pi x/2)], local dim 2",
           "scaling": "log1p on all features, then min-max to [0,1] fitted on benign train",
           "rbf_multipliers": list(RBF_MULTIPLIERS), "n_boot": n_boot,
           "val_fraction": 0.1, "f1_threshold_percentile": 95.0}

    per_seed: list[dict] = []
    detail, diagnostics, ablation, histories = {}, {}, {}, {}
    plot_payload = None

    for si, seed in enumerate(seed_list):
        rng = np.random.default_rng(1000 + seed)
        ds = generate_dataset(seed=seed, n_train=n_train, n_test_benign=n_test_benign,
                              n_anom_per_type=n_anom)
        n_val = max(20, int(cfg["val_fraction"] * len(ds.X_train)))
        X_fit_raw, X_val_raw = ds.X_train[:-n_val], ds.X_train[-n_val:]
        sc = minmax_fit(X_fit_raw)
        X_fit, X_val = minmax_apply(X_fit_raw, sc), minmax_apply(X_val_raw, sc)
        X_te = minmax_apply(ds.X_test, sc)
        Phi_fit, Phi_val, Phi_te = feature_map(X_fit), feature_map(X_val), feature_map(X_te)
        y, types = ds.y_test, ds.type_test

        scores: dict[str, dict] = {}

        def add(name, s_tr, s_te, fit_s, score_s, **extra):
            scores[name] = {"train": np.asarray(s_tr, float), "test": np.asarray(s_te, float),
                            "fit_s": float(fit_s), "score_s": float(score_s), **extra}

        # ---------------- MPS family -------------------------------------------------
        models, val_ll = {}, {}
        for chi in chis:
            m = fit_mps(X_fit, chi, n_sweeps=sweeps, seed=seed, X_val=X_val)
            t = time.perf_counter(); s_te = m.score(Phi_te); st = time.perf_counter() - t
            add(f"mps_chi{chi}", m.score(Phi_fit), s_te, m.train_time_s, st,
                bond_dims=m.bond_dims(), train_loglik=m.history[-1]["train_loglik"],
                val_loglik=m.history[-1]["val_loglik"])
            models[chi] = m
            val_ll[chi] = m.history[-1]["val_loglik"]
            if si == 0:
                histories[chi] = m.history

            md = mps_from_data(X_fit, chi)
            t = time.perf_counter(); s_te = md.score(Phi_te); st = time.perf_counter() - t
            add(f"mps_data_chi{chi}", md.score(Phi_fit), s_te, md.train_time_s, st,
                bond_dims=md.bond_dims())

        # unsupervised model selection: highest held-out benign log-likelihood
        chi_star = int(max(val_ll, key=val_ll.get))

        # untrained-MPS control (same shape, no fit) at chi*
        r0 = random_mps(len(FEATURE_NAMES), chi_star, seed=seed)
        add(f"mps_untrained_chi{chi_star}", r0.score(Phi_fit), r0.score(Phi_te), 0.0, 0.0)

        # independently fitted product state (the chi = 1 separable optimum)
        ps = ProductState.fit(X_fit)
        t = time.perf_counter(); s_te = ps.score(Phi_te); st = time.perf_counter() - t
        add("product_state", ps.score(Phi_fit), s_te, ps.train_time_s, st)

        # exact chi = inf limit of mps_from_data
        t = time.perf_counter(); s_te = kde_cosine_score(X_fit, X_te); st = time.perf_counter() - t
        add("kde_cosine", kde_cosine_score(X_fit, X_fit), s_te, 0.0, st)

        # ---------------- classical baselines ----------------------------------------
        for name, d in fit_baselines(X_fit, X_te, seed=seed).items():
            scores[name] = d
        for name, d in fit_baselines(X_fit_raw, ds.X_test, seed=seed, tag="raw_").items():
            scores[name] = d

        aucs = {k: float(roc_auc_score(y, v["test"])) for k, v in scores.items()}
        best_rbf = max((m for m in RBF_MULTIPLIERS), key=lambda m: aucs[f"ocsvm_m{m:g}"])
        row = {"seed": seed, "chi_star": chi_star, "auc": aucs,
               "val_loglik": {str(k): v for k, v in val_ll.items()},
               "ocsvm_best_multiplier": float(best_rbf),
               "timing": {k: {"fit_s": v["fit_s"], "score_us_per_sample":
                              1e6 * v["score_s"] / len(X_te)} for k, v in scores.items()}}

        # ---------------- feature-order ablation (chain ordering matters) ------------
        perm_auc = []
        for pi in range(N_PERM):
            pmt = rng.permutation(len(FEATURE_NAMES))
            mp = fit_mps(X_fit[:, pmt], chi_star, n_sweeps=sweeps, seed=seed)
            perm_auc.append(float(roc_auc_score(y, mp.score(feature_map(X_te[:, pmt])))))
        row["perm_auc"] = perm_auc
        ablation.setdefault("permutation_auc", []).extend(perm_auc)
        ablation["identity_auc"] = ablation.get("identity_auc", []) + [aucs[f"mps_chi{chi_star}"]]

        per_seed.append(row)

        # ---------------- seed 0: full metric blocks, diagnostics, figures -----------
        if si == 0:
            headline = ([f"mps_chi{c}" for c in chis] + [f"mps_data_chi{c}" for c in chis]
                        + ["product_state", "kde_cosine", f"mps_untrained_chi{chi_star}",
                           "iforest", "gmm", "knn5", "pca_recon", f"ocsvm_m{best_rbf:g}",
                           "raw_iforest", "raw_gmm", "raw_knn5", "raw_pca_recon"])
            for name in headline:
                v = scores[name]
                blk = metric_block(y, v["test"], v["train"], n_boot=n_boot, seed=seed)
                blk["per_type_auc"] = per_type_auc(types, y, v["test"])
                blk.update({k: v[k] for k in v if k not in ("train", "test")})
                blk["score_us_per_sample"] = 1e6 * v["score_s"] / len(X_te)
                detail[name] = blk

            m = models[chi_star]
            ent = m.bond_entropies()
            base_s = m.score(Phi_te)
            base_auc = float(roc_auc_score(y, base_s))
            mu = np.median(X_fit, axis=0)
            D = np.empty((len(X_te), len(FEATURE_NAMES)))
            drop = np.empty(len(FEATURE_NAMES))
            for j in range(len(FEATURE_NAMES)):
                Z = X_te.copy(); Z[:, j] = mu[j]
                sj = m.score(feature_map(Z))
                D[:, j] = sj - base_s
                drop[j] = base_auc - float(roc_auc_score(y, sj))
            imp_ent = np.array([0.5 * (ent[max(0, j - 1)] + ent[min(len(ent) - 1, j)])
                                for j in range(len(FEATURE_NAMES))])
            diagnostics = {
                "chi_star": chi_star,
                "bond_dims": m.bond_dims(),
                "bond_entropy": ent.tolist(),
                "half_chain_entropy": m.half_chain_entropy(),
                "max_bond_entropy": float(ent.max()),
                "mean_bond_entropy": float(ent.mean()),
                "log_norm2": m.log_norm2(),
                "log_lebesgue_norm2": m.log_lebesgue_norm2(),
                "feature_names": list(FEATURE_NAMES),
                "importance_bond_entropy": imp_ent.tolist(),
                "importance_mean_abs_dscore": np.abs(D).mean(axis=0).tolist(),
                "importance_auc_drop": drop.tolist(),
                "effective_rank_dscore": effective_rank(D),
                "spearman_entropy_vs_auc_drop": float(
                    sps.spearmanr(imp_ent, drop).statistic),
                "top10_by_auc_drop": [FEATURE_NAMES[i] for i in np.argsort(-drop)[:10]],
                "top10_by_bond_entropy": [FEATURE_NAMES[i] for i in np.argsort(-imp_ent)[:10]],
            }
            plot_payload = dict(
                y=y, chis=list(chis),
                roc={f"MPS chi={chi_star}": scores[f"mps_chi{chi_star}"]["test"],
                     "product state (chi=1)": scores["product_state"]["test"],
                     "MPS-from-data/KDE": scores["kde_cosine"]["test"],
                     "GMM (BIC)": scores["gmm"]["test"],
                     f"OC-SVM (best m={best_rbf:g})": scores[f"ocsvm_m{best_rbf:g}"]["test"],
                     "kNN-5": scores["knn5"]["test"],
                     "Isolation Forest": scores["iforest"]["test"],
                     "PCA recon": scores["pca_recon"]["test"]},
                mps_auc=[detail[f"mps_chi{c}"]["roc_auc"] for c in chis],
                mps_ci=[detail[f"mps_chi{c}"]["roc_auc_ci"] for c in chis],
                data_auc=[detail[f"mps_data_chi{c}"]["roc_auc"] for c in chis],
                baselines={"gmm": detail["gmm"]["roc_auc"], "ocsvm_best":
                           detail[f"ocsvm_m{best_rbf:g}"]["roc_auc"],
                           "knn5": detail["knn5"]["roc_auc"],
                           "iforest": detail["iforest"]["roc_auc"],
                           "pca_recon": detail["pca_recon"]["roc_auc"],
                           "kde_cosine": detail["kde_cosine"]["roc_auc"]},
                ent=diagnostics["bond_entropy"],
                imp_score=diagnostics["importance_mean_abs_dscore"],
                imp_drop=diagnostics["importance_auc_drop"], chi_star=chi_star)

    # ------------------------------------------------------------------ aggregation
    names = sorted(per_seed[0]["auc"])
    agg = {}
    for nme in names:
        m_, h_ = ci95([r["auc"][nme] for r in per_seed])
        agg[nme] = {"roc_auc_mean": m_, "roc_auc_ci95": h_,
                    "per_seed": [r["auc"][nme] for r in per_seed]}
    pm, ph = ci95(ablation["permutation_auc"])
    im, ih = ci95(ablation["identity_auc"])
    ablation_out = {"identity_order_auc_mean": im, "identity_order_auc_ci95": ih,
                    "permuted_order_auc_mean": pm, "permuted_order_auc_ci95": ph,
                    "delta_mean": im - pm, "n_permutations": N_PERM * len(seed_list),
                    "permutation_auc": ablation["permutation_auc"],
                    "identity_auc": ablation["identity_auc"]}

    # proxy-vs-real audit (checklist item 2): does the training objective track the AUC?
    obj, auc_ = [], []
    for r in per_seed:
        for c in chis:
            obj.append(r["val_loglik"][str(c)]); auc_.append(r["auc"][f"mps_chi{c}"])
    proxy = {"spearman_val_loglik_vs_auc": float(sps.spearmanr(obj, auc_).statistic),
             "pearson_val_loglik_vs_auc": float(np.corrcoef(obj, auc_)[0, 1]),
             "n_points": len(obj)}

    # ------------------------------------------------------------------ figures
    p = plot_payload
    plot_roc(out / "roc_curves.png", p["y"], p["roc"])
    plot_auc_vs_chi(out / "auc_vs_chi.png", p["chis"], p["mps_auc"], p["mps_ci"],
                    p["data_auc"], p["baselines"])
    plot_entanglement(out / "entanglement_importance.png", FEATURE_NAMES, p["ent"],
                      p["imp_score"], p["imp_drop"], p["chi_star"])
    plot_training_curve(out / "training_curve.png", histories)

    metrics = {"aggregate_roc_auc": agg, "seed0_detail": detail, "diagnostics": diagnostics,
               "feature_order_ablation": ablation_out, "proxy_audit": proxy,
               "chi_star_per_seed": [r["chi_star"] for r in per_seed],
               "training_history_seed0": {str(k): v for k, v in histories.items()}}
    write_results(out, cfg, metrics, BACKEND, args.seed, t0,
                  extra={"per_seed": per_seed, "note":
                         "quantum-inspired tensor network; --backend is ignored"})


if __name__ == "__main__":
    main()
