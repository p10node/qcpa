"""The four figures. Everything is already computed by run.py; this module only draws."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

QUANTUM = ("ctqw_qjsd", "ctqw_qjsd_pm", "ctqw_qjsd_lab", "ctqw_amm", "ctqw_spec",
           "ctqw_qjsd_faast")


def _style(name: str) -> dict:
    if name == "size":
        return {"color": "0.45", "ls": ":", "lw": 1.8}
    if name.startswith("svm"):
        return {"color": "crimson", "ls": "-", "lw": 2.2}
    if name in QUANTUM:
        return {"ls": "-", "lw": 1.6}
    return {"ls": "--", "lw": 1.4}


def plot_roc(curves: dict[str, dict], out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name}  AUC={c['auc']:.3f}", **_style(name))
    ax.plot([0, 1], [0, 1], color="0.8", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Clone vs non-clone, held-out families (random negatives)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_auc_per_type(rows: dict[str, dict[str, float]], out_path: str | Path) -> None:
    """rows: kernel -> {clone type -> AUC}."""
    kernels = list(rows)
    types = ["T1", "T2", "T3"]
    x = np.arange(len(kernels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(1.05 * len(kernels) + 3, 4.6))
    for i, t in enumerate(types):
        vals = [rows[k].get(t, np.nan) for k in kernels]
        ax.bar(x + (i - 1) * width, vals, width, label=f"Type-{t[1]}")
    ax.axhline(0.5, color="0.5", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(kernels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC vs random negatives")
    ax.set_ylim(0.35, 1.02)
    ax.set_title("AUC per clone type (held-out families)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_time_vs_size(timing: dict[str, dict], sweep: dict[str, dict], out_path: str | Path) -> None:
    """timing / sweep: kernel -> {"size": [...], "ms": [...]} binned means."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for ax, data, title, xl in (
        (axes[0], timing, "Corpus pairs (real ASTs)", "n_a + n_b  (AST nodes in the pair)"),
        (axes[1], sweep, "Random labelled trees (cost scaling)", "n_a + n_b  (synthetic)"),
    ):
        for name, t in data.items():
            if t["size"]:
                ax.plot(t["size"], t["ms"], marker="o", ms=4, label=name, **_style(name))
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3, which="both")
    axes[1].set_xscale("log")
    axes[0].set_ylabel("kernel evaluation time per pair [ms]")
    axes[1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.suptitle("Kernel cost per pair vs graph size")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_diagnostics(diag: dict[str, dict], out_path: str | Path) -> None:
    names = list(diag)
    eff = [diag[k]["effective_dimension"] for k in names]
    ali = [diag[k]["alignment"] for k in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(1.0 * len(names) + 5, 4.4))
    colors = ["tab:blue" if k in QUANTUM else "tab:orange" for k in names]
    axes[0].bar(x, eff, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    axes[0].set_ylabel("effective dimension  1/sum(p_i^2)")
    axes[0].set_title("Gram spectrum concentration")
    axes[0].grid(axis="y", alpha=.3)
    axes[1].bar(x, ali, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    axes[1].set_ylabel("alignment <K, T>_F / (||K|| ||T||)")
    axes[1].set_title("Kernel-target alignment (blue = CTQW)")
    axes[1].grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
