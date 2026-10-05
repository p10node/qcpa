"""The four figures. All take plain dict/array data (already computed by run.py) and write a
PNG; no computation happens here."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_collision_curves(curves: dict, out_path: str | Path) -> None:
    """curves: {label: {"theta":[...], "p_mean":[...], "p_lo":[...], "p_hi":[...]}}, plus the
    Charikar theory line, one subplot per swept axis (n, feature map, weight, gamma)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    panels = ["vary_n", "vary_map", "vary_weight", "vary_gamma"]
    titles = ["vs n_qubits", "vs feature map / reps", "vs Pauli weight w", "vs input scaling gamma"]
    theta_th = np.linspace(0, np.pi, 100)
    for ax, panel, title in zip(axes.flat, panels, titles):
        for label, c in curves.get(panel, {}).items():
            th = np.array(c["theta"])
            ax.plot(th, c["p_mean"], marker="o", ms=3, label=label)
            ax.fill_between(th, c["p_lo"], c["p_hi"], alpha=0.15)
        ax.plot(theta_th, 1 - theta_th / np.pi, "k--", lw=1.5, label="Charikar 1-theta/pi")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("theta(x,y) [rad]"); ax.grid(alpha=.3)
        ax.legend(fontsize=6, loc="upper right")
    axes[0, 0].set_ylabel("P[collision]"); axes[1, 0].set_ylabel("P[collision]")
    fig.suptitle("Empirical single-bit collision probability vs angular distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_recall_vs_candidates(rows: list[dict], out_path: str | Path) -> None:
    """rows: list of dicts with keys family, dataset, K, L, recall_at_10_mean, candidate_fraction_mean."""
    datasets = sorted(set(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.2), squeeze=False)
    markers = {"quantum": "o", "charikar": "s", "rff": "^"}
    colors = {"quantum": "tab:blue", "charikar": "tab:orange", "rff": "tab:green"}
    for ax, ds in zip(axes[0], datasets):
        sub = [r for r in rows if r["dataset"] == ds]
        for fam in sorted(set(r["family"] for r in sub)):
            fr = sorted([r for r in sub if r["family"] == fam], key=lambda r: r["candidate_fraction_mean"])
            ax.plot([r["candidate_fraction_mean"] for r in fr], [r["recall_at_10_mean"] for r in fr],
                    marker=markers.get(fam, "x"), color=colors.get(fam), label=fam, ls="-")
        ax.set_xlabel("candidate-set fraction"); ax.set_ylabel("recall@10")
        ax.set_title(ds); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_xlim(0, min(1.0, ax.get_xlim()[1])); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bit_correlation(C_quantum: np.ndarray, C_charikar: np.ndarray, out_path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, C, title in zip(axes, [C_quantum, C_charikar], ["quantum hash bits", "Charikar hash bits"]):
        im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("bit index"); ax.set_ylabel("bit index")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson correlation")
    fig.suptitle("Pairwise hash-bit correlation (ideal: identity)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_kernel_comparison(rows: list[dict], out_path: str | Path) -> None:
    """rows: list of dicts {dataset, kernel, alignment_cosine, alignment_rbf, g_vs_rbf}."""
    datasets = sorted(set(r["dataset"] for r in rows))
    kernels = sorted(set(r["kernel"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.2), squeeze=False)
    x = np.arange(len(kernels)); width = 0.35
    for ax, ds in zip(axes[0], datasets):
        sub = {r["kernel"]: r for r in rows if r["dataset"] == ds}
        cos_align = [sub[k]["alignment_cosine"] for k in kernels]
        rbf_align = [sub[k]["alignment_rbf"] for k in kernels]
        ax.bar(x - width / 2, cos_align, width, label="alignment vs cosine")
        ax.bar(x + width / 2, rbf_align, width, label="alignment vs RBF")
        ax.set_xticks(x); ax.set_xticklabels(kernels, rotation=20, fontsize=8)
        ax.set_ylabel("kernel-target alignment"); ax.set_title(ds); ax.grid(alpha=.3, axis="y")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
