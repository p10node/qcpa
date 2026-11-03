"""Figures for run.py (matplotlib, Agg)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARM_STYLE = {
    "sabre": ("SABRE k=20 (native)", "#1f77b4", "o"),
    "qubo_sa_best": ("QUBO-SA best of R", "#d62728", "s"),
    "qubo_sa_argmin": ("QUBO-SA argmin", "#ff9896", "s"),
    "perm_sa_argmin": ("perm-SA argmin (layout cost)", "#9467bd", "^"),
    "exact_proxy": ("exact layout-cost optimum", "#000000", "*"),
    "random_best": ("random best of R", "#7f7f7f", "v"),
    "hc_real": ("hill climb on SWAPs (R evals)", "#2ca02c", "D"),
}


def swaps_vs_n(rows, devices, out: Path):
    fams = sorted({r["family"] for r in rows})
    fig, axes = plt.subplots(len(fams), len(devices), figsize=(4.2 * len(devices), 3.2 * len(fams)), squeeze=False)
    for fi, fam in enumerate(fams):
        for di, dev in enumerate(devices):
            ax = axes[fi][di]
            sub = [r for r in rows if r["device"] == dev and r["family"] == fam]
            ns = sorted({r["n"] for r in sub})
            for arm, (lab, col, mk) in ARM_STYLE.items():
                ys = []
                for n in ns:
                    v = [r["arms"][arm]["swaps"] for r in sub if r["n"] == n and arm in r["arms"]]
                    ys.append(np.mean(v) if v else np.nan)
                if np.all(np.isnan(ys)):
                    continue
                ax.plot(ns, ys, marker=mk, color=col, label=lab, lw=1.2, ms=4)
            ys = [np.mean([r["random_mean_swaps"] for r in sub if r["n"] == n]) for n in ns]
            ax.plot(ns, ys, ls=":", color="#7f7f7f", label="random layout (mean)")
            ax.set_title(f"{fam} on {dev}", fontsize=9)
            ax.set_xlabel("logical qubits n")
            ax.set_ylabel("SWAPs after routing")
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def proxy_scatter(rows_with_pool, out: Path):
    k = len(rows_with_pool)
    fig, axes = plt.subplots(1, k, figsize=(4.0 * k, 3.4), squeeze=False)
    for ax, r in zip(axes[0], rows_with_pool):
        pool = r["pool"]
        src = np.array(pool["source"])
        for s, col in (("random", "#7f7f7f"), ("hc", "#2ca02c"), ("sa", "#d62728")):
            m = src == s
            ax.scatter(np.array(pool["proxy"])[m], np.array(pool["swaps"])[m], s=8, alpha=0.5, color=col, label=s)
        ax.axhline(r["arms"]["sabre"]["swaps"], color="#1f77b4", ls="--", lw=1, label="SABRE k=20")
        a = r["audit"]
        ax.set_title(f"{r['name']} / {r['device']}\nrho all {a['rho_count_all']:.2f}, low-quartile {a['rho_count_lowest_quartile']:.2f}", fontsize=8)
        ax.set_xlabel("layout cost (QUBO proxy)")
        ax.set_ylabel("routed SWAPs")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def lambda_sweep(calib, out: Path):
    fs = sorted(calib["summary"], key=float)
    x = [float(f) for f in fs]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    ax[0].plot(x, [calib["summary"][f]["raw_feasible_mean"] for f in fs], "o-", label="raw reads feasible")
    ax[0].plot(x, [calib["summary"][f]["argmin_feasible_frac"] for f in fs], "s--", label="lowest-energy read feasible")
    ax[0].set_xscale("log"); ax[0].set_xlabel("lambda / safe bound"); ax[0].set_ylabel("fraction"); ax[0].legend(fontsize=7)
    ax[1].plot(x, [calib["summary"][f]["ratio_best_mean"] for f in fs], "o-", label="best repaired read")
    ax[1].plot(x, [calib["summary"][f]["ratio_mean_mean"] for f in fs], "s--", label="mean repaired read")
    ax[1].set_xscale("log"); ax[1].set_xlabel("lambda / safe bound"); ax[1].set_ylabel("best-known cost / cost"); ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def tiny_exact(tiny, out: Path):
    labels = [f"{r['name'].split('_')[0]} {r['name'].split('_')[-1]}\n{r['device']}" for r in tiny]
    x = np.arange(len(tiny))
    series = [("exact joint optimum", [r["exact_joint"]["swaps"] for r in tiny], "#000000"),
              ("SABRE k=20", [r["sabre"]["swaps"] for r in tiny], "#1f77b4"),
              ("layout-cost optimum + SabreSwap (mean of ties)", [r["proxy_optimal"]["router_swaps_mean"] for r in tiny], "#d62728"),
              ("layout-cost optimum + exact routing (best over all ties)", [r["exact_per_layout"]["proxy_optimal_exact_min"] for r in tiny], "#ff9896"),
              ("best of all layouts + SabreSwap", [r["all_layouts"]["router_min_swaps"] for r in tiny], "#2ca02c")]
    w = 0.16
    fig, ax = plt.subplots(figsize=(max(8, 0.65 * len(tiny)), 3.6))
    for k, (lab, ys, col) in enumerate(series):
        ax.bar(x + (k - 2) * w, ys, w, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_ylabel("SWAPs"); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.grid(alpha=0.3, axis="y")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def time_vs_n(rows, out: Path):
    arms = {"sabre": "SABRE k=20", "sabre_k1": "SABRE k=1", "qubo_sa_best": "QUBO-SA (R reads + R routings)",
            "perm_sa_argmin": "perm-SA", "exact_proxy": "HiGHS MILP (layout cost; n > 8: chains only)", "hc_real": "hill climb (R routings)"}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ns = sorted({r["n"] for r in rows})
    for arm, lab in arms.items():
        ys = []
        for n in ns:
            v = [r["arms"][arm]["time_layout_s"] + r["arms"][arm]["time_route_s"] for r in rows if r["n"] == n and arm in r["arms"]]
            ys.append(np.median(v) if v else np.nan)
        ax.plot(ns, ys, "o-", label=lab)
    ax.set_yscale("log"); ax.set_xlabel("logical qubits n"); ax.set_ylabel("median wall-clock per instance [s]")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
