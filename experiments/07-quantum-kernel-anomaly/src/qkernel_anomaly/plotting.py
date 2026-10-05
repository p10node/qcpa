"""Matplotlib figures. Agg backend (headless), saved as PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_spectra(spectra: dict[str, np.ndarray], path: str | Path, title: str, topk: int = 40) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, eigs in spectra.items():
        k = min(topk, len(eigs))
        ax.semilogy(np.arange(1, k + 1), eigs[:k] + 1e-16, marker="o", ms=3, label=name)
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("normalised eigenvalue (log scale)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_auc_vs_gamma(gammas: list[float], series: dict[str, list[float]], path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, aucs in series.items():
        ax.plot(gammas, aucs, marker="o", label=name)
    ax.set_xlabel("bandwidth multiplier gamma")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
