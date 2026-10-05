"""Figures for the HP folding experiment (matplotlib Agg)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_p_vs_depth(agg: dict, ps: list[int], out: str | Path) -> None:
    """P(optimal) and P(feasible) vs QAOA depth p, one line per N, both objectives."""
    Ns = sorted(agg)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharex=True)
    cmap = plt.get_cmap("viridis")
    for k, N in enumerate(Ns):
        col = cmap(k / max(len(Ns) - 1, 1))
        for metric, ax in (("p_optimal", axes[0]), ("p_feasible", axes[1])):
            ax.plot(ps, [agg[N][f"pen_p{p}_{metric}"] for p in ps], "-o", color=col,
                    label=f"N={N} penalty")
            ax.plot(ps, [agg[N][f"free_p{p}_{metric}"] for p in ps], "--s", color=col,
                    label=f"N={N} penalty-free")
    for ax, ttl, base in ((axes[0], "P(optimal)", "p_optimal"), (axes[1], "P(feasible walk)", "p_feasible")):
        rnd = [agg[N][f"random_{base}"] for N in Ns]
        ax.set_xlabel("QAOA depth p"); ax.set_ylabel(ttl); ax.set_yscale("log")
        ax.set_xticks(ps); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6, ncol=2)
    # uniform-superposition reference (p = 0) as horizontal dotted lines
    for k, N in enumerate(Ns):
        col = cmap(k / max(len(Ns) - 1, 1))
        axes[0].axhline(agg[N]["random_p_optimal"], color=col, ls=":", lw=.8)
        axes[1].axhline(agg[N]["random_p_feasible"], color=col, ls=":", lw=.8)
    axes[1].set_title("dotted = uniform superposition (p = 0)", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_landscape_hist(L, out: str | Path) -> None:
    """Histogram of E_pen and E_free over feasible vs infeasible bitstrings."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, diag, name, w in ((axes[0], L.E_pen, r"$E_{\rm pen}$", f"$\\lambda$={L.lam:g}, $\\mu$={L.mu:g}"),
                              (axes[1], L.E_free, r"$E_{\rm free}$", f"$\\lambda_1$={L.lam1:g}")):
        lo, hi = float(diag.min()), float(diag.max())
        bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
        ax.hist(diag[L.feasible], bins=bins, color="tab:green", alpha=.75,
                label=f"feasible walks ({int(L.feasible.sum())})")
        ax.hist(diag[~L.feasible], bins=bins, color="tab:red", alpha=.55,
                label=f"infeasible ({int((~L.feasible).sum())})")
        ax.axvline(L.E_min, color="k", ls="--", lw=1, label=f"true optimum {L.E_min:g}")
        ax.axvline(float(diag.min()), color="tab:blue", ls=":", lw=1.4,
                   label=f"argmin {float(diag.min()):g}")
        ax.set_yscale("log"); ax.set_xlabel(f"{name}  ({w})"); ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("bitstrings")
    fig.suptitle(f"{L.seq}  (N={L.N}, n={L.n} qubits, {L.M} bitstrings)", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_grid_heatmaps(gp_pen: dict, gp_free: dict, seq: str, out: str | Path) -> None:
    """p = 1 (gamma, beta) heat maps of <E> for both objectives."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, gp, ttl in ((axes[0], gp_pen, r"$E_{\rm pen}$"), (axes[1], gp_free, r"$E_{\rm free}$")):
        g, b, Z = gp["gammas"], gp["betas"], gp["Z"]
        im = ax.pcolormesh(b, g, Z, shading="nearest", cmap="viridis")
        i, j = np.unravel_index(np.argmin(Z), Z.shape)
        ax.plot(b[j], g[i], "r*", ms=11, label=f"min ⟨E⟩={Z[i, j]:.3f}")
        ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\gamma$"); ax.set_title(f"⟨{ttl}⟩, p=1", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"{seq}  ({len(seq)} beads)", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
