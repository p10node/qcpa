"""Figures for README section 5 (matplotlib, Agg). One fixed colour per arm across every figure."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = {"qpe1": "#2a78d6", "qpe5": "#6250d6", "mlae": "#1baf7a", "iqae": "#008300",
       "samp_wr": "#eb6834", "samp_wor": "#e34948", "ctrl": "#8a8986", "hll": "#eda100"}
LAB = {"qpe1": "QPE counting, 1 readout", "qpe5": "QPE counting, median of 5", "mlae": "MLAE (LIS schedule)",
       "iqae": "IQAE (relative eps)", "samp_wr": "sampling with replacement", "samp_wor": "sampling w/o replacement"}
MRK = {"qpe1": "o", "qpe5": "s", "mlae": "^", "iqae": "D", "samp_wr": "v", "samp_wor": "x"}


def _style(ax):
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#e4e3df", lw=0.6)
    ax.grid(True, which="minor", color="#f1f0ec", lw=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def _curve(ax, pts, key, arm, floor=1e-5, **kw):
    Q = np.array([p["Q"] for p in pts])
    y = np.maximum(np.array([p[key] for p in pts]), floor)
    marker = kw.pop("marker", MRK.get(arm, None))
    ax.plot(Q, y, color=COL.get(arm, COL["ctrl"]), marker=marker, ms=4, lw=1.6,
            label=kw.pop("label", LAB.get(arm, arm)), **kw)


def fig_error_vs_queries(curves_list, path: Path, n: int, Ms_show):
    sel = [c for c in curves_list if c["n"] == n and c["M"] in Ms_show]
    fig, axes = plt.subplots(1, len(sel), figsize=(4.1 * len(sel), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cv in zip(axes, sel):
        for arm in ("qpe1", "qpe5", "mlae", "iqae", "samp_wr", "samp_wor"):
            pts = cv["arms"][arm] if arm != "samp_wor" else [p for p in cv["arms"][arm] if p["Q"] <= cv["N"]]
            _curve(ax, pts, "median", arm)
        _curve(ax, cv["arms"]["ctrl_phase5"], "median", "ctrl", ls="--", marker=None, label="control: random phase (median of 5)")
        _curve(ax, cv["arms"]["ctrl_mlae_coin"], "median", "ctrl", ls=":", marker=None, label="control: MLAE on coin flips")
        ax.axvline(cv["N"], color="#52514e", lw=0.8, ls="-.")
        ax.text(cv["N"] * 1.1, 2e-5, "Q = N\n(exact scan)", fontsize=7, color="#52514e")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(1e-5, 5e3)
        ax.set_title(f"N = {cv['N']}, M = {cv['M']} (M/N = {cv['M'] / cv['N']:.1e})", fontsize=9)
        ax.set_xlabel("predicate evaluations / oracle queries Q", fontsize=8)
        _style(ax)
    axes[0].set_ylabel("median relative error |M_hat - M| / M", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=110); plt.close(fig)


def fig_median_vs_rms(cv, tail: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, key, title in ((axes[0], "median", "sampled: median relative error"), (axes[1], "rms", "sampled: RMS relative error")):
        for arm in ("qpe1", "qpe5", "mlae", "samp_wr"):
            _curve(ax, cv["arms"][arm], key, arm)
        Q = np.geomspace(10, 4 * cv["N"], 50)
        pref = math.sqrt((cv["N"] - cv["M"]) / cv["M"])
        ax.plot(Q, pref / Q, color="#0b0b0b", lw=0.8, ls="--", label="sqrt((N-M)/M) / Q")
        ax.plot(Q, pref / np.sqrt(Q), color="#0b0b0b", lw=0.8, ls=":", label="sqrt((N-M)/M) / sqrt(Q)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 300)
        ax.set_title(f"{title}, N = {cv['N']}, M = {cv['M']}", fontsize=9)
        ax.set_xlabel("queries Q", fontsize=8)
        _style(ax)
    axes[0].set_ylabel("relative error", fontsize=8)
    ax = axes[2]
    lss = ["-", "--", ":"]
    for i, b in enumerate(tail["bands"]):
        ax.plot(b["Q1"], b["rms1"], color=COL["qpe1"], ls=lss[i % 3], marker="o", ms=3, lw=1.4)
        ax.plot(b["Qr"], b["rmsr"], color=COL["qpe5"], ls=lss[i % 3], marker="s", ms=3, lw=1.4)
        ax.plot(b["Q1"], b["samp_wr_rms_at_Q1"], color=COL["samp_wr"], ls=lss[i % 3], lw=1.0)
        ax.plot([], [], color="#52514e", ls=lss[i % 3], label=f"M = {b['M_from']}..{b['M_to']}")
    ax.plot([], [], color=COL["qpe1"], marker="o", label="QPE 1 readout (exact)")
    ax.plot([], [], color=COL["qpe5"], marker="s", label=f"QPE median of {tail['reps']} (exact)")
    ax.plot([], [], color=COL["samp_wr"], label="sampling w/ repl. (exact)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("queries Q", fontsize=8)
    ax.set_title(f"exact RMS, averaged over bands of M (N = {tail['N']})", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    _style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=110); plt.close(fig)


def fig_crossover(crossovers: dict, path: Path, eps: float):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ax = axes[0]
    by_n = {}
    for cv in crossovers.values():
        by_n.setdefault(cv["N"], []).append(cv)
    styles = ["-", "--"]
    for si, (N, lst) in enumerate(sorted(by_n.items())):
        lst = sorted(lst, key=lambda c: c["M"])
        x = np.array([c["N"] / c["M"] for c in lst])
        for arm in ("qpe5", "mlae", "iqae", "samp_wor", "samp_wr"):
            y = [c["arms"][arm].get(f"Q_needed_{eps}") for c in lst]
            xs = [xx for xx, yy in zip(x, y) if yy is not None]
            ys = [yy for yy in y if yy is not None]
            ax.plot(xs, ys, color=COL[arm], marker=MRK[arm], ms=4, lw=1.4, ls=styles[si % 2],
                    label=f"{LAB[arm]}" if si == 0 else None)
        ax.axhline(N, color="#52514e", lw=0.7, ls=styles[si % 2])
        ax.text(1.3e4 if si else 3e3, N * 1.2, f"exact scan, N = {N}", fontsize=7, color="#52514e", ha="right")
    xx = np.geomspace(1, max(c["N"] / c["M"] for c in crossovers.values()), 50)
    ax.plot(xx, np.sqrt(xx) / eps, color="#0b0b0b", lw=0.8, ls=":", label="sqrt(N/M) / eps")
    ax.plot(xx, 0.4549 * xx / eps ** 2, color="#0b0b0b", lw=0.8, ls="-.", label="0.45 (N/M) / eps^2")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("N / M (inverse selectivity)", fontsize=8)
    ax.set_ylabel(f"Q to reach median relative error {eps}", fontsize=8)
    ax.set_title(f"queries needed for eps = {eps} (solid: smaller N, dashed: larger N)", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _style(ax)
    ax = axes[1]
    for si, (N, lst) in enumerate(sorted(by_n.items())):
        lst = sorted(lst, key=lambda c: c["M"])
        for j, arm in enumerate(("qpe5", "mlae")):
            for c in lst:
                w = c["arms"][arm]["win_window"]
                xm = c["M"] / c["N"] * (1.0 + 0.12 * j + 0.3 * si)
                if w:
                    ax.plot([xm, xm], w, color=COL[arm], lw=3 - si, ls=styles[si % 2], solid_capstyle="round")
                    ax.plot([xm], [w[0]], color=COL[arm], marker=MRK[arm], ms=4)
        ax.plot([], [], color="#52514e", ls=styles[si % 2], label=f"N = {N}")
    for arm in ("qpe5", "mlae"):
        ax.plot([], [], color=COL[arm], lw=2.5, label=LAB[arm])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("selectivity M / N", fontsize=8)
    ax.set_ylabel("budgets Q where quantum beats sampling w/o repl.", fontsize=8)
    ax.set_title("win window (median error, 95% bootstrap CIs disjoint)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def fig_qpe_bias(bias: dict, path: Path):
    N = bias["N"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    cols = ["#2a78d6", "#1baf7a", "#eda100", "#e34948", "#6250d6"]
    for i, (t, rows) in enumerate(sorted(bias["t"].items(), key=lambda kv: int(kv[0]))):
        small = [r for r in rows if 0 < r["M"] <= N // 4]
        Ms = np.array([r["M"] for r in small])
        axes[0].plot(Ms, [max(abs(r["bias"]) / r["M"], 1e-6) for r in small], color=cols[i % 5], lw=1.4, label=f"t = {t}: |E[M_hat]/M - 1|")
        axes[0].plot(Ms, [abs(r["median"] - r["M"]) / r["M"] for r in small], color=cols[i % 5], lw=1.0, ls=":",
                     label=f"t = {t}: |median - M| / M")
        half = [r for r in rows if r["M"] >= N // 4]
        axes[1].plot([r["M"] / N for r in half], [r["bias"] for r in half], color=cols[i % 5], lw=1.4, label=f"t = {t}")
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_ylim(1e-4, 1e2)
    axes[0].set_xlabel("M (N = %d)" % N, fontsize=8); axes[0].set_ylabel("relative error of the mean / median", fontsize=8)
    axes[0].set_title("QPE counting near M/N = 0: mean vs median", fontsize=9)
    axes[1].axhline(0, color="#52514e", lw=0.7)
    axes[1].set_xlabel("M / N", fontsize=8); axes[1].set_ylabel("bias E[M_hat] - M (rows)", fontsize=8)
    axes[1].set_title("QPE counting near M/N = 1/2 (exact at 1/2)", fontsize=9)
    for ax in axes:
        ax.legend(fontsize=6.5, frameon=False, ncol=2)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def fig_hll(h: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    mem = np.array(h["memory_bits"])
    ests = {"raw": ("#6250d6", "raw"), "ffgm": ("#eb6834", "FFGM small-range corrected"), "ertl": ("#eda100", "Ertl improved")}
    for e, (c, lab) in ests.items():
        rr = h["large_set"]["by_estimator"][e]
        ax.plot(mem, [r["rmse"] for r in rr], color=c, marker="o", ms=4, lw=1.4, label=f"{lab}, D = {h['large_set']['D']}")
    ax.plot(mem, h["theory_rse"], color="#0b0b0b", lw=0.8, ls="--", label="1.04 / sqrt(m)")
    for row, c in zip(h["table_stream"][-3:], ("#2a78d6", "#1baf7a", "#e34948")):
        ax.plot(mem, row["rel_rmse"], color=c, lw=1.0, ls=":", marker=".", label=f"table stream, M = {row['M']}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("sketch memory (bits, 6 per register)", fontsize=8)
    ax.set_ylabel("relative RMSE", fontsize=8)
    ax.set_title("HyperLogLog: error vs memory (one pass, Q = N)", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    _style(ax)
    ax = axes[1]
    key = sorted(h["bias_vs_cardinality"], key=int)[-1]
    rows = h["bias_vs_cardinality"][key]
    D = np.array([r["D"] for r in rows])
    for e, (c, lab) in ests.items():
        b = np.array([r[e]["bias"] for r in rows])
        lo = np.array([r[e]["bias_ci"][0] for r in rows]); hi = np.array([r[e]["bias_ci"][1] for r in rows])
        ax.plot(D, b, color=c, marker="o", ms=3, lw=1.4, label=lab)
        ax.fill_between(D, lo, hi, color=c, alpha=0.18, lw=0)
    ax.axhline(0, color="#52514e", lw=0.7)
    ax.axvline(2.5 * int(key), color="#52514e", lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-2); ax.set_ylim(-0.05, 2e3)
    ax.set_xlabel("true cardinality D", fontsize=8); ax.set_ylabel("mean relative bias", fontsize=8)
    ax.set_title(f"HyperLogLog bias vs cardinality, m = {key} (dotted: 2.5 m)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def fig_costs(costs: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ns = sorted(set(r["n"] for r in costs["oracles"]))
    lss = ["-", "--", ":"]
    for i, n in enumerate(ns):
        rows = [r for r in costs["oracles"] if r["n"] == n]
        Ms = [r["M"] for r in rows]
        for kind, c in (("range", "#2a78d6"), ("hash", "#1baf7a"), ("lookup", "#e34948")):
            ax.plot(Ms, [r[kind]["controlled"]["cx_equiv"] for r in rows], color=c, ls=lss[i % 3], marker="o", ms=3, lw=1.3,
                    label=f"{kind} oracle" if i == 0 else None)
        ax.plot(Ms, [r["log2_binom_bits"] for r in rows], color="#0b0b0b", ls=lss[i % 3], lw=0.8,
                label="log2 C(N, M) bits (any arbitrary-set oracle)" if i == 0 else None)
        ax.plot([], [], color="#52514e", ls=lss[i % 3], label=f"n = {n}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("marked rows M", fontsize=8); ax.set_ylabel("CX-equivalent gates per controlled query", fontsize=8)
    ax.set_title("oracle cost: structured predicate vs data loading", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    _style(ax)
    ax = axes[1]
    rows = costs["per_estimate"]
    first = min(r["n"] for r in rows)
    for n, ls in zip(sorted(set(r["n"] for r in rows)), ("-", "--")):
        rr = sorted([r for r in rows if r["n"] == n and r["arms"].get("mlae")], key=lambda r: r["M"])
        x = [r["selectivity"] for r in rr]
        lab = (lambda s: s) if n == first else (lambda s: None)
        ax.plot(x, [r["arms"]["mlae"]["queries"] for r in rr], color=COL["mlae"], ls=ls, marker="^", ms=4, lw=1.4,
                label=lab("MLAE: oracle queries"))
        ax.plot(x, [r["arms"]["mlae"]["cx_equiv_hash"] for r in rr], color=COL["qpe5"], ls=ls, marker="s", ms=4, lw=1.4,
                label=lab("MLAE: CX-equivalent gates (hash oracle)"))
        ax.plot(x, [r["arms"]["mlae"]["cx_equiv_lookup"] for r in rr], color="#e34948", ls=ls, marker="x", ms=4, lw=1.4,
                label=lab("MLAE: CX-equivalent gates (lookup oracle)"))
        ax.plot(x, [r["classical_wor_evals"] for r in rr], color=COL["samp_wr"], ls=ls, marker="v", ms=4, lw=1.0,
                label=lab("sampling w/o repl.: predicate evaluations"))
        ax.plot([], [], color="#52514e", ls=ls, label=f"N = {2 ** n}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("selectivity M / N", fontsize=8)
    ax.set_ylabel(f"cost to reach median rel. error {rows[0]['eps']}", fontsize=8)
    ax.set_title("what one estimate costs", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)
