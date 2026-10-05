"""Figures. All inputs come from the metrics dict that run.py writes to results.json."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


def fig_error_vs_samples(qpe_rows, out: Path, k: int = 1, stoch_rows=None):
    rows = [r for r in qpe_rows if r["k"] == k]
    ms = sorted({r["m"] for r in rows})
    Ss = sorted({r["S"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    for m in ms:
        y = [np.mean([r["mean_abs_err"] for r in rows if r["m"] == m and r["S"] == S]) for S in Ss]
        ax.plot(Ss, y, marker="o", label=f"m = {m} ancillas")
    nk = np.mean([r["n_k"] for r in rows]) if rows else 1.0
    ax.plot(Ss, [nk * 0.5 / np.sqrt(S) for S in Ss], "k--", lw=1,
            label=r"shot noise $\bar{n}_k/(2\sqrt{S})$")
    if stoch_rows:
        srows = [r for r in stoch_rows if r["k"] == k]
        y = [np.mean([r["mean_abs_err"] for r in srows if r["S"] == S]) for S in Ss]
        ax.plot(Ss, y, marker="D", ls="-", color="crimson",
                label="classical Chebyshev + Hutchinson")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("S (LGZ runs)"); ax.set_ylabel(rf"mean $|\hat\beta_{k} - \beta_{k}|$")
    ax.set_title(rf"(a) $\beta_{k}$ estimation error vs samples")
    ax.grid(alpha=.3); ax.legend(fontsize=8)

    ax = axes[1]
    for m in ms:
        sub = [r for r in rows if r["m"] == m and r["S"] == max(Ss)]
        ax.scatter([r["leakage"] for r in sub], [abs(r["exact_est_inf_S"] - r["beta"]) for r in sub],
                   s=22, label=f"m = {m}")
    lim = [1e-6, 10]
    ax.plot(lim, lim, "k--", lw=1, label="y = x")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-6, 10); ax.set_ylim(1e-6, 10)
    ax.set_xlabel(r"analytic leakage $\sum_{\lambda\neq 0}$ Fejér$(2^m\lambda/\Lambda)$")
    ax.set_ylabel(r"$|n_k\,\overline{P(0)} - \beta_k|$  (S $\to\infty$)")
    ax.set_title("(b) the estimator's floor is the QPE leakage")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_gap_and_ancillas(graph_rows, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    marks = {0: "o", 1: "s", 2: "^"}
    for k, mk in marks.items():
        pts = [(g["n"], g["spectrum"][str(k)]["lambda_min"]) for g in graph_rows
               if str(k) in g["spectrum"] and g["spectrum"][str(k)]["lambda_min"]]
        if pts:
            x, y = zip(*pts)
            ax.scatter(x, y, marker=mk, s=28, alpha=.8, label=rf"$k = {k}$")
    ns = sorted({g["n"] for g in graph_rows})
    ax.set_xlabel("n (vertices = qubits of the simplex register)")
    ax.set_ylabel(r"$\lambda_{\min}(\Delta_k)$  (smallest non-zero)")
    ax.set_yscale("log"); ax.set_xticks(ns)
    ax.set_title(r"(a) spectral gap of the combinatorial Laplacian")
    ax.grid(alpha=.3); ax.legend(fontsize=8)

    ax = axes[1]
    for k, mk in marks.items():
        pts = [(g["n"], g["spectrum"][str(k)]["m_required"]) for g in graph_rows
               if str(k) in g["spectrum"] and g["spectrum"][str(k)]["m_required"]]
        if pts:
            x, y = zip(*pts)
            ax.scatter(np.array(x) + 0.12 * (k - 1), y, marker=mk, s=28, alpha=.8, label=rf"$k = {k}$")
    for mm in (3, 5, 7):
        ax.axhline(mm, color="k", ls=":", lw=.8)
        ax.text(min(ns), mm + .08, f"m = {mm} run here", fontsize=7)
    ax.set_xlabel("n"); ax.set_ylabel(r"$m_{\mathrm{req}} = \lceil\log_2(\Lambda/\lambda_{\min})\rceil$")
    ax.set_xticks(ns); ax.set_title("(b) ancillas needed to resolve the gap")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def _layout(G, seed: int = 3):
    """Spring layout per connected component, laid out side by side (spring_layout collapses
    disconnected components on top of each other)."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    pos = {}
    for i, comp in enumerate(comps):
        sub = nx.spring_layout(G.subgraph(comp), seed=seed, scale=1.0)
        dx = 2.6 * (i - (len(comps) - 1) / 2)
        for v, (x, y) in sub.items():
            pos[v] = (x + dx, y)
    return pos


def fig_gallery(instances, graph_rows, out: Path):
    rows_by_name = {g["graph"]: g for g in graph_rows}
    insts = [i for i in instances if i.kind == "dependency"]
    ncol = min(4, max(1, len(insts)))
    nrow = int(np.ceil(len(insts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.1 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, inst in zip(axes, insts):
        g = rows_by_name[inst.name]
        pos = _layout(inst.graph)
        b = g["betti"]
        in_cycle = set()
        for c in nx.cycle_basis(inst.graph):
            in_cycle.update(c)
        colors = ["#d95f02" if v in in_cycle else "#7fb3d5" for v in inst.graph.nodes]
        nx.draw_networkx_edges(inst.graph, pos, ax=ax, alpha=.55, width=1.1)
        nx.draw_networkx_nodes(inst.graph, pos, ax=ax, node_size=320, node_color=colors,
                               edgecolors="k", linewidths=.5)
        nx.draw_networkx_labels(inst.graph, pos, ax=ax, font_size=6,
                                labels={v: inst.labels[v] for v in inst.graph.nodes})
        ax.set_title(f"{inst.name}\n"
                     rf"$(\beta_0,\beta_1,\beta_2)$ = ({b[0]},{b[1]},{b[2]})   "
                     f"cycle basis = {g['diagnostics']['n_cycle_basis']}", fontsize=7.5)
        ax.axis("off")
    for ax in axes[len(insts):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
