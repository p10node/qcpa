"""Figures for the MPS log-anomaly experiment.  Agg backend, no interactive state."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

__all__ = ["plot_roc", "plot_auc_vs_chi", "plot_entanglement", "plot_training_curve"]

_BASE_STYLE = {"iforest": "tab:gray", "gmm": "tab:green", "knn5": "tab:orange",
               "pca_recon": "tab:brown", "ocsvm_best": "tab:red", "kde_cosine": "tab:purple"}


def plot_roc(path, y, curves: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for name, s in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=1.6, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("ROC, log-session anomaly detection")
    ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_auc_vs_chi(path, chis, mps_auc, mps_ci, data_auc, baselines: dict[str, float]):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    chis = np.asarray(chis, float)
    lo = np.array([c[0] for c in mps_ci]); hi = np.array([c[1] for c in mps_ci])
    ax.errorbar(chis, mps_auc, yerr=[np.array(mps_auc) - lo, hi - np.array(mps_auc)],
                marker="o", lw=1.8, capsize=3, color="tab:blue", label="MPS (DMRG sweeps)")
    if data_auc is not None:
        ax.plot(chis, data_auc, marker="s", ls="--", lw=1.4, color="tab:cyan",
                label="MPS-from-data (one-pass sketch)")
    ax.axvline(1.0, color="k", lw=0.7, ls=":")
    ax.annotate("chi = 1\nproduct state", (1.0, ax.get_ylim()[0]), fontsize=7,
                xytext=(2, 4), textcoords="offset points")
    for name, v in baselines.items():
        ax.axhline(v, lw=1.0, ls="--", alpha=0.75,
                   color=_BASE_STYLE.get(name, "tab:pink"), label=f"{name} = {v:.3f}")
    ax.set_xscale("log", base=2); ax.set_xticks(chis); ax.set_xticklabels([f"{int(c)}" for c in chis])
    ax.set_xlabel("bond dimension chi"); ax.set_ylabel("ROC-AUC")
    ax.set_title("AUC vs bond dimension (95 % bootstrap CI)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_entanglement(path, feature_names, entropies, imp_score, imp_auc_drop, chi):
    n = len(feature_names)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=False)
    ax = axes[0]
    ax.bar(np.arange(len(entropies)) + 0.5, entropies, width=0.8, color="tab:blue")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(np.arange(n)); ax.set_xticklabels(feature_names, rotation=90, fontsize=6)
    ax.set_ylabel("bond entropy S (nats)")
    ax.set_title(f"Per-bond entanglement entropy of the trained MPS (chi = {chi}); "
                 f"bar k sits between feature k and k+1")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    w = 0.42
    ax.bar(np.arange(n) - w / 2, imp_score, width=w, color="tab:orange",
           label="mean |score change| under mean-imputation")
    ax2 = ax.twinx()
    ax2.bar(np.arange(n) + w / 2, imp_auc_drop, width=w, color="tab:green",
            label="AUC drop under mean-imputation")
    ax.set_xticks(np.arange(n)); ax.set_xticklabels(feature_names, rotation=90, fontsize=6)
    ax.set_ylabel("mean |delta score|"); ax2.set_ylabel("AUC drop")
    ax.set_title("Per-feature importance")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_training_curve(path, histories: dict[int, list[dict]]):
    """Left: from the random initialisation.  Right: zoom on sweeps >= 1 (train and held-out)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    cmap = plt.get_cmap("viridis")
    chis = sorted(histories)
    for i, chi in enumerate(chis):
        h = histories[chi]
        c = cmap(i / max(1, len(chis) - 1))
        sw = [r["sweep"] for r in h]
        tr = [r["train_loglik"] for r in h]
        axes[0].plot(sw, tr, marker="o", lw=1.6, color=c, label=f"chi = {chi}")
        axes[1].plot(sw[1:], tr[1:], marker="o", lw=1.6, color=c, label=f"chi = {chi} (train)")
        if "val_loglik" in h[0]:
            va = [r["val_loglik"] for r in h]
            axes[0].plot(sw, va, marker="x", ls="--", lw=1.0, color=c)
            axes[1].plot(sw[1:], va[1:], marker="x", ls="--", lw=1.1, color=c,
                         label=f"chi = {chi} (val)")
    for ax, ttl in zip(axes, ("from the random initialisation", "zoom, sweeps >= 1")):
        ax.set_xlabel("DMRG sweep"); ax.set_title(ttl); ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean log( |<Phi|Psi>|^2 / <Psi|Psi> )  (nats)")
    axes[0].legend(fontsize=7, title="solid = train, dashed = val", title_fontsize=7)
    axes[1].legend(fontsize=6, ncol=2)
    fig.suptitle("Training convergence", y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
