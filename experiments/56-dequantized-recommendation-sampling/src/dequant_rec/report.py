"""Figures for run.py (matplotlib, Agg)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

COLORS = {"tang": "#c0392b", "uniform_ctrl": "#7f8c8d", "rsvd": "#2471a3", "exact": "#1e8449", "pop": "#b9770e"}
FAM_COLORS = ["#2471a3", "#c0392b", "#1e8449", "#7d3c98", "#b9770e", "#17a589"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_error_vs_r(sweeps: list, out: Path):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, sw in enumerate(sweeps):
        col = FAM_COLORS[i % len(FAM_COLORS)]
        r = np.array(sw["r"])
        for arm, ls in (("tang", "-"), ("uniform_ctrl", "--")):
            ex = [x["excess"]["mean"] for x in sw["arms"][arm]]
            pr = [x["prec_sampled"]["mean"] for x in sw["arms"][arm]]
            lab = f"{sw['label']} ({'ℓ²' if arm == 'tang' else 'uniform'})"
            axs[0].plot(r, np.maximum(ex, 1e-5), ls, color=col, marker="o" if arm == "tang" else None, ms=3,
                        label=lab if arm == "tang" or i == 0 else None)
            axs[1].plot(r, pr, ls, color=col, marker="o" if arm == "tang" else None, ms=3)
        axs[0].axhline(max(sw["excess_rsvd"], 1e-5), color=col, lw=0.8, ls=":")
        axs[1].axhline(sw["prec_exact_sampled"], color=col, lw=0.8, ls=":")
    r = np.array(sweeps[0]["r"])
    axs[0].plot(r, sweeps[0]["dkm_bound"], "k-", lw=1.5, label="DKM bound 2√(k/r)")
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("sampled rows r (= sampled columns c)")
    axs[0].set_ylabel("excess error (‖A−AV̂V̂ᵀ‖² − ‖A−A_k‖²)/‖A‖²")
    axs[0].set_title("Frobenius excess (dotted: randomized SVD, floored at 1e-5)", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("sampled rows r (= c)")
    axs[1].set_ylabel("precision@10, top-10 of sampled items")
    axs[1].set_title("Tang (solid), uniform control (dashed); dotted: exact A_k, same sampling", fontsize=9)
    for a in axs:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "error_vs_r.png", dpi=120)
    plt.close(fig)


def fig_walltime(scal: dict, cross: dict, out: Path):
    plt = _plt()
    rows = scal["rows"]
    m = np.array([r["m_train"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(m, [r["rsvd_s"] for r in rows], "-o", color=COLORS["rsvd"], label="randomized SVD q=7 (all users)")
    ax.plot(m, [r["rsvd_q2_s"] for r in rows], "--o", color=COLORS["rsvd"], ms=3, lw=1, label="randomized SVD q=2")
    me = [r["m_train"] for r in rows if "exact_s" in r]
    ax.plot(me, [r["exact_s"] for r in rows if "exact_s" in r], "-s", color=COLORS["exact"], label="exact truncated SVD")
    ax.plot(m, [r["sq_tree_s"] for r in rows], "-^", color="#555", label="SQ trees (preprocessing)")
    ax.plot(m, [r["sq_total_s"] for r in rows], ":", color="#555", label="SQ: CSR canonicalise + trees")
    for j, r in enumerate(scal["r"]):
        sub = [row["tang"][str(r)]["subspace_s"] for row in rows]
        lat = [row["tang"][str(r)]["subspace_s"] + row["tang"][str(r)]["user_s_median"] for row in rows]
        c = ["#c0392b", "#e67e22", "#8e44ad"][j % 3]
        ax.plot(m, lat, "-D", color=c, ms=4, label=f"Tang r={r}: V̂ + one user")
        ax.plot(m, [row["tang"][str(r)]["user_s_median"] for row in rows], "--", color=c, lw=1, label=f"Tang r={r}: per user")
        x = cross["per_r"][str(r)]["crossover_users_sq_free"]
        if np.isfinite(x) and x > 0 and cross["per_r"][str(r)]["crossover_kind_sq_free"] != "below_range":
            ax.axvline(x, color=c, lw=0.8, ls="-.")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"training users m (n = {scal['n']}, density {scal['density']})")
    ax.set_ylabel("wall-clock [s]")
    ax.set_title("Wall-clock vs users (dash-dot: rSVD = Tang one-user latency, SQ assumed free)", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "walltime_vs_users.png", dpi=120)
    plt.close(fig)


def fig_precision_by_family(main: dict, out: Path):
    plt = _plt()
    names = list(main)
    series = [("exact SVD", "exact_svd", "prec", COLORS["exact"]),
              ("rSVD", "rsvd", "prec", COLORS["rsvd"]),
              ("ℓ² rows, exact proj.", "tang", "prec_exactproj", "#f1948a"),
              ("Tang readout", "tang", "prec_readout", "#e74c3c"),
              ("Tang top-10 of samples", "tang", "prec_sampled", COLORS["tang"]),
              ("Tang one-sample hit", "tang", "sample_hit", "#641e16"),
              ("uniform ctrl, samples", "uniform_ctrl", "prec_sampled", COLORS["uniform_ctrl"]),
              ("popularity", "popularity", "prec", COLORS["pop"]),
              ("random", "random", "prec", "#d5d8dc")]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    w = 0.85 / len(series)
    x = np.arange(len(names))
    for j, (lab, arm, met, col) in enumerate(series):
        mu = np.array([main[nm]["arms"][arm][met]["mean"] for nm in names])
        lo = np.array([main[nm]["arms"][arm][met]["lo"] for nm in names])
        hi = np.array([main[nm]["arms"][arm][met]["hi"] for nm in names])
        ax.bar(x + (j - len(series) / 2 + 0.5) * w, mu, w, color=col, label=lab,
               yerr=np.vstack([mu - lo, hi - mu]), error_kw={"lw": 0.6})
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_ylabel("precision@10 (held-out users)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.tight_layout()
    fig.savefig(out / "precision_by_family.png", dpi=120)
    plt.close(fig)


def fig_ip(ip: dict, out: Path):
    plt = _plt()
    n = np.array(ip["n_ip"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, lab, c in (("coef_rel_err", "‖λ̂ − a_uV̂‖ / ‖a_uV̂‖", "#c0392b"),
                        ("row_err_vs_own", "‖ŵ − a_uV̂V̂ᵀ‖ / ‖a_uV̂V̂ᵀ‖", "#2471a3"),
                        ("row_err_vs_exact", "‖ŵ − a_uV_kV_kᵀ‖ / ‖a_uV_kV_kᵀ‖", "#1e8449")):
        mu = np.array([r[key]["mean"] for r in ip["rows"]])
        ax.plot(n, mu, "-o", color=c, label=lab, ms=4)
    y0 = ip["rows"][0]["coef_rel_err"]["mean"]
    ax.plot(n, y0 * np.sqrt(n[0] / n), "k:", lw=1, label="∝ 1/√N")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("inner-product samples per user N (median of 5 means)")
    ax.set_ylabel("relative error (median over users: mean shown)")
    ax.set_title(f"Inner-product estimation, r = {ip['r']} ({ip['name']})", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "ip_samples.png", dpi=120)
    plt.close(fig)
