"""Projected quantum kernels for one-class anomaly detection on syscall n-grams. See README.md.

    uv run python run.py --quick     # ~30s smoke run, d=4 only
    uv run python run.py             # full sweep, d in {4,6,8}, < 15 min
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.metrics.pairwise import linear_kernel, rbf_kernel
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from qcore import get_backend

from qkernel_anomaly.common import parse_args, write_results
from qkernel_anomaly.data import generate_dataset
from qkernel_anomaly.diagnostics import effective_dimension, geometric_difference, gram_spectrum, kernel_target_alignment
from qkernel_anomaly.feature_maps import FEATURE_MAPS
from qkernel_anomaly.features import FeaturePipeline, bigram_counts
from qkernel_anomaly.kernels import build_circuits, fidelity_kernel, median_heuristic_gamma, projected_features, projected_kernel, statevectors
from qkernel_anomaly.models import evaluate, fit_isolation_forest, fit_ocsvm_precomputed, iforest_scores, ocsvm_scores
from qkernel_anomaly.plotting import plot_auc_vs_gamma, plot_roc_curves, plot_spectra


RBF_MULTS = [0.1, 0.25, 0.5, 1.0, 4.0, 16.0, 64.0]


def main() -> None:
    args = parse_args("Projected quantum kernels for one-class syscall anomaly detection",
                       lambda p: p.add_argument("--reps", type=int, default=2, help="feature-map repetitions"))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)

    if args.quick:
        d_values = [4]
        gammas = [0.25, 1.0]
        n_train, n_test_benign, n_test_anom = 150, 100, 30
        trace_len, top_k = 30, 24
    else:
        d_values = [4, 6, 8]
        gammas = [0.1, 0.25, 0.5, 1.0]
        n_train, n_test_benign, n_test_anom = 300, 200, 60
        trace_len, top_k = 60, 40

    reps = args.reps
    fmap_names = list(FEATURE_MAPS)
    d_repr = d_values[-1]
    gamma_repr = gammas[-1]  # = 1.0 in both configs: the "no bandwidth reduction" default setting

    ds = generate_dataset(n_train, n_test_benign, n_test_anom, trace_len, seed=args.seed)
    Xc_train = bigram_counts(ds.train_traces)
    Xc_test = bigram_counts(ds.test_traces)
    y_test = ds.test_labels
    y_pm1 = np.where(y_test == 1, 1.0, -1.0)

    # ---------------------------------------------------------------- raw-space baselines (no qubit budget)
    # (a) FULL bigram vocabulary, standardised, no PCA: the classical n-gram novelty detector (Forrest et al. 1996
    #     "sense of self" / STIDE lineage). Columns that are all-zero on benign training data get scale 1, so any
    #     test trace containing a never-seen bigram is pushed far from the training cloud.
    # (b) the same restricted to the top-k benign bigrams the quantum pipeline keeps, so the effect of the
    #     vocabulary cut can be separated from the effect of PCA.
    raw_summary: dict[str, dict] = {}

    def _raw_baselines(cols, tag: str) -> None:
        sc_raw = StandardScaler().fit(Xc_train[:, cols])
        Ztr, Zte = sc_raw.transform(Xc_train[:, cols]), sc_raw.transform(Xc_test[:, cols])
        nn = NearestNeighbors(n_neighbors=5).fit(Ztr)
        s_knn = nn.kneighbors(Zte)[0][:, -1]
        p_knn = (s_knn > np.quantile(nn.kneighbors(Ztr)[0][:, -1], 0.9)).astype(int)
        raw_summary[f"raw_knn5_{tag}"] = evaluate(y_test, s_knn, p_knn, seed=args.seed).to_dict() | {"n_features": int(len(cols))}
        g_raw = median_heuristic_gamma(Ztr)
        m_raw = fit_ocsvm_precomputed(rbf_kernel(Ztr, gamma=g_raw))
        s_raw, p_raw = ocsvm_scores(m_raw, rbf_kernel(Zte, Ztr, gamma=g_raw))
        raw_summary[f"raw_rbf_{tag}"] = evaluate(y_test, s_raw, p_raw, seed=args.seed).to_dict() | {"gamma_rbf": g_raw, "n_features": int(len(cols))}
        print(f"[raw {tag} {len(cols)}-dim] kNN5 AUC={raw_summary[f'raw_knn5_{tag}']['auc_roc']:.3f}  "
              f"RBF-OCSVM AUC={raw_summary[f'raw_rbf_{tag}']['auc_roc']:.3f}", flush=True)

    _raw_baselines(np.arange(Xc_train.shape[1]), "fullvocab")
    _raw_baselines(np.argsort(-Xc_train.sum(axis=0))[:top_k], "topk")

    metric_rows: list[dict] = []
    diag_rows: list[dict] = []
    per_d_best: dict[int, dict] = {}
    auc_vs_gamma: dict[str, list[float]] = {"rbf": [], **{f"{fm}_fidelity": [] for fm in fmap_names}, **{f"{fm}_projected": [] for fm in fmap_names}}
    roc_curves_repr: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    spectra_repr: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}

    for d in d_values:
        pipe = FeaturePipeline(top_k=top_k, d=d, seed=args.seed)
        Xtr = pipe.fit_transform(Xc_train)
        Xte = pipe.transform(Xc_test)

        # ---------------------------------------------------------------- classical baselines
        gamma_med = median_heuristic_gamma(Xtr)
        lin_Ktr, lin_Kte, lin_Ktt = linear_kernel(Xtr), linear_kernel(Xte, Xtr), linear_kernel(Xte, Xte)
        m_lin = fit_ocsvm_precomputed(lin_Ktr)
        s_lin, p_lin = ocsvm_scores(m_lin, lin_Kte)
        met_lin = evaluate(y_test, s_lin, p_lin, seed=args.seed)
        metric_rows.append({"d": d, "family": "classical", "kernel": "linear", "fmap": "-", "gamma": None, **met_lin.to_dict()})
        spec_lin = gram_spectrum(lin_Ktr)
        diag_rows.append({"d": d, "kernel": "linear", "fmap": "-", "gamma": None,
                           "effective_dim": effective_dimension(spec_lin), "kta": kernel_target_alignment(lin_Ktt, y_pm1)})

        m_iso = fit_isolation_forest(Xtr, seed=args.seed)
        s_iso, p_iso = iforest_scores(m_iso, Xte)
        met_iso = evaluate(y_test, s_iso, p_iso, seed=args.seed)
        metric_rows.append({"d": d, "family": "classical", "kernel": "isolation_forest", "fmap": "-", "gamma": None, **met_iso.to_dict()})

        nn_d = NearestNeighbors(n_neighbors=5).fit(Xtr)
        s_knn_d = nn_d.kneighbors(Xte)[0][:, -1]
        p_knn_d = (s_knn_d > np.quantile(nn_d.kneighbors(Xtr)[0][:, -1], 0.9)).astype(int)
        met_knn_d = evaluate(y_test, s_knn_d, p_knn_d, seed=args.seed)
        metric_rows.append({"d": d, "family": "classical", "kernel": "knn5_pca", "fmap": "-", "gamma": None, **met_knn_d.to_dict()})

        # wide RBF bandwidth sweep: the median heuristic is only one point on this curve
        rbf_wide: dict[float, float] = {}
        for mult in RBF_MULTS:
            g = mult * gamma_med
            m_w = fit_ocsvm_precomputed(rbf_kernel(Xtr, gamma=g))
            s_w, p_w = ocsvm_scores(m_w, rbf_kernel(Xte, Xtr, gamma=g))
            met_w = evaluate(y_test, s_w, p_w, seed=args.seed)
            rbf_wide[mult] = met_w.auc_roc
            metric_rows.append({"d": d, "family": "classical", "kernel": "rbf_wide", "fmap": "-", "gamma": mult, **met_w.to_dict()})
        best_mult = max(rbf_wide, key=rbf_wide.get)
        per_d_best.setdefault(d, {})["rbf_best"] = {"mult": best_mult, "auc_roc": rbf_wide[best_mult]}
        per_d_best[d]["knn5_pca"] = met_knn_d.auc_roc
        per_d_best[d]["isolation_forest"] = met_iso.auc_roc

        print(f"[d={d}] linear AUC={met_lin.auc_roc:.3f}  isoforest AUC={met_iso.auc_roc:.3f}  kNN5 AUC={met_knn_d.auc_roc:.3f}  "
              f"RBF best AUC={rbf_wide[best_mult]:.3f} @x{best_mult}", flush=True)

        if d == d_repr:
            fpr, tpr, _ = roc_curve(y_test, s_lin); roc_curves_repr["linear"] = (fpr, tpr, met_lin.auc_roc)
            fpr, tpr, _ = roc_curve(y_test, s_iso); roc_curves_repr["isolation_forest"] = (fpr, tpr, met_iso.auc_roc)
            spectra_repr["linear"] = spec_lin
            summary["linear"] = met_lin.to_dict()
            summary["isolation_forest"] = met_iso.to_dict()

        # ---------------------------------------------------------------- bandwidth sweep
        for gm in gammas:
            g_rbf = gm * gamma_med
            rbf_Ktr, rbf_Kte, rbf_Ktt = rbf_kernel(Xtr, gamma=g_rbf), rbf_kernel(Xte, Xtr, gamma=g_rbf), rbf_kernel(Xte, Xte, gamma=g_rbf)
            m_rbf = fit_ocsvm_precomputed(rbf_Ktr)
            s_rbf, p_rbf = ocsvm_scores(m_rbf, rbf_Kte)
            met_rbf = evaluate(y_test, s_rbf, p_rbf, seed=args.seed)
            metric_rows.append({"d": d, "family": "classical", "kernel": "rbf", "fmap": "-", "gamma": gm, **met_rbf.to_dict()})
            spec_rbf = gram_spectrum(rbf_Ktr)
            diag_rows.append({"d": d, "kernel": "rbf", "fmap": "-", "gamma": gm,
                               "effective_dim": effective_dimension(spec_rbf), "kta": kernel_target_alignment(rbf_Ktt, y_pm1)})
            if d == d_repr:
                auc_vs_gamma["rbf"].append(met_rbf.auc_roc)
                if gm == gamma_repr:
                    fpr, tpr, _ = roc_curve(y_test, s_rbf); roc_curves_repr["rbf"] = (fpr, tpr, met_rbf.auc_roc)
                    spectra_repr["rbf"] = spec_rbf
                    summary["rbf"] = met_rbf.to_dict() | {"gamma_rbf": g_rbf}

            for fm in fmap_names:
                fmap_fn = FEATURE_MAPS[fm]
                circ_tr = build_circuits(Xtr, fmap_fn, reps, gm)
                circ_te = build_circuits(Xte, fmap_fn, reps, gm)
                psi_tr, psi_te = statevectors(be, circ_tr), statevectors(be, circ_te)

                # ---- fidelity kernel ----
                Kfid_tr, Kfid_te, Kfid_tt = fidelity_kernel(psi_tr, psi_tr), fidelity_kernel(psi_te, psi_tr), fidelity_kernel(psi_te, psi_te)
                m_fid = fit_ocsvm_precomputed(Kfid_tr)
                s_fid, p_fid = ocsvm_scores(m_fid, Kfid_te)
                met_fid = evaluate(y_test, s_fid, p_fid, seed=args.seed)
                metric_rows.append({"d": d, "family": "quantum", "kernel": "fidelity", "fmap": fm, "gamma": gm, **met_fid.to_dict()})
                spec_fid = gram_spectrum(Kfid_tr)
                diag_rows.append({"d": d, "kernel": "fidelity", "fmap": fm, "gamma": gm,
                                   "effective_dim": effective_dimension(spec_fid), "kta": kernel_target_alignment(Kfid_tt, y_pm1),
                                   "g_vs_rbf": geometric_difference(Kfid_tr, rbf_Ktr), "g_vs_linear": geometric_difference(Kfid_tr, lin_Ktr)})

                # ---- projected kernel ----
                feats_tr, feats_te = projected_features(be, circ_tr, d), projected_features(be, circ_te, d)
                gamma_p = median_heuristic_gamma(feats_tr)
                Kpq_tr, Kpq_te, Kpq_tt = projected_kernel(feats_tr, feats_tr, gamma_p), projected_kernel(feats_te, feats_tr, gamma_p), projected_kernel(feats_te, feats_te, gamma_p)
                m_pq = fit_ocsvm_precomputed(Kpq_tr)
                s_pq, p_pq = ocsvm_scores(m_pq, Kpq_te)
                met_pq = evaluate(y_test, s_pq, p_pq, seed=args.seed)
                metric_rows.append({"d": d, "family": "quantum", "kernel": "projected", "fmap": fm, "gamma": gm, "gamma_p": gamma_p, **met_pq.to_dict()})
                spec_pq = gram_spectrum(Kpq_tr)
                diag_rows.append({"d": d, "kernel": "projected", "fmap": fm, "gamma": gm,
                                   "effective_dim": effective_dimension(spec_pq), "kta": kernel_target_alignment(Kpq_tt, y_pm1),
                                   "g_vs_rbf": geometric_difference(Kpq_tr, rbf_Ktr), "g_vs_linear": geometric_difference(Kpq_tr, lin_Ktr)})

                print(f"[d={d} gamma={gm} fmap={fm}] fidelity AUC={met_fid.auc_roc:.3f}  projected AUC={met_pq.auc_roc:.3f}", flush=True)
                for key, val in ((f"fidelity_{fm}", met_fid.auc_roc), (f"projected_{fm}", met_pq.auc_roc)):
                    cur = per_d_best[d].get(key)
                    if cur is None or val > cur["auc_roc"]:
                        per_d_best[d][key] = {"gamma": gm, "auc_roc": val}

                if d == d_repr:
                    auc_vs_gamma[f"{fm}_fidelity"].append(met_fid.auc_roc)
                    auc_vs_gamma[f"{fm}_projected"].append(met_pq.auc_roc)
                    if gm == gamma_repr:
                        fpr, tpr, _ = roc_curve(y_test, s_fid); roc_curves_repr[f"fidelity ({fm})"] = (fpr, tpr, met_fid.auc_roc)
                        fpr, tpr, _ = roc_curve(y_test, s_pq); roc_curves_repr[f"projected ({fm})"] = (fpr, tpr, met_pq.auc_roc)
                        spectra_repr[f"fidelity ({fm})"] = spec_fid
                        spectra_repr[f"projected ({fm})"] = spec_pq
                        summary[f"fidelity_{fm}"] = met_fid.to_dict()
                        summary[f"projected_{fm}"] = met_pq.to_dict() | {"gamma_p": gamma_p}

    # ---------------------------------------------------------------- figures
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    plot_roc_curves(roc_curves_repr, out / "roc_curves.png", f"ROC, d={d_repr} qubits, bandwidth gamma={gamma_repr}")
    plot_spectra(spectra_repr, out / "gram_spectra.png", f"Train-Gram eigenvalue spectra, d={d_repr} qubits, gamma={gamma_repr}")
    plot_auc_vs_gamma(gammas, auc_vs_gamma, out / "auc_vs_gamma.png", f"AUC vs bandwidth gamma, d={d_repr} qubits")

    # AUC vs d, best setting per family (bandwidth chosen on the TEST set for every family -> optimistic for all alike)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ds_sorted = sorted(per_d_best)
    series = {"projected (best fmap/gamma)": [max(per_d_best[d][k]["auc_roc"] for k in per_d_best[d] if k.startswith("projected_")) for d in ds_sorted],
              "fidelity (best fmap/gamma)": [max(per_d_best[d][k]["auc_roc"] for k in per_d_best[d] if k.startswith("fidelity_")) for d in ds_sorted],
              "RBF (best bandwidth)": [per_d_best[d]["rbf_best"]["auc_roc"] for d in ds_sorted],
              "kNN-5 distance (PCA space)": [per_d_best[d]["knn5_pca"] for d in ds_sorted],
              "Isolation Forest": [per_d_best[d]["isolation_forest"] for d in ds_sorted]}
    for lbl, ys in series.items():
        ax.plot(ds_sorted, ys, marker="o", label=lbl)
    ax.axhline(raw_summary["raw_knn5_fullvocab"]["auc_roc"], color="k", ls="--", label="kNN-5, full bigram vocabulary, no PCA")
    ax.axhline(raw_summary["raw_knn5_topk"]["auc_roc"], color="k", ls="-.", label=f"kNN-5, top-{top_k} bigrams, no PCA")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("d = PCA dimension = number of qubits"); ax.set_ylabel("ROC-AUC (best over bandwidth)"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "auc_vs_d.png", dpi=150)

    summary.update(raw_summary)
    summary["per_d_best"] = {str(d): v for d, v in per_d_best.items()}

    pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out / "diagnostics.csv", index=False)

    config = {
        "d_values": d_values, "gammas": gammas, "reps": reps, "feature_maps": fmap_names,
        "n_train_benign": n_train, "n_test_benign": n_test_benign, "n_test_anomaly": n_test_anom,
        "trace_len": trace_len, "top_k_bigrams": top_k, "nu": 0.1, "rbf_multipliers": RBF_MULTS, "d_repr": d_repr, "gamma_repr": gamma_repr,
        "dataset": ds.meta,
    }
    write_results(args.out, config, summary, be.name, args.seed, t0,
                   extra={"metric_rows": metric_rows, "diagnostics": diag_rows, "auc_vs_gamma": auc_vs_gamma})


if __name__ == "__main__":
    main()
