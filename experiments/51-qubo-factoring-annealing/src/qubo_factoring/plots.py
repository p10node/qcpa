"""Figures from results.json (light theme; fixed categorical slot per entity, one y-axis per panel)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ARM_COLOR = {"SA*": SLOT[0], "LS": SLOT[1], "dSB": SLOT[2], "SQA": SLOT[3], "uniform": SLOT[4],
             "trial division": SLOT[5], "Pollard rho": SLOT[6], "MILP": SLOT[7]}
ARM_LABEL = {"SA*": "SA (neal, best anneal length per n)", "LS": "random-restart 1-flip local search",
             "dSB": "discrete simulated bifurcation", "SQA": "PIMC-SQA (P = 16)", "uniform": "uniform guess (exact)"}
VAR_COLOR = {"direct": SLOT[0], "table": SLOT[1], "table+elim": SLOT[2], "block2+elim": SLOT[3],
             "direct+elim": SLOT[4], "table+elim+sym": SLOT[6]}
INK, INK2 = "#0b0b0b", "#52514e"


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def _legend(ax, **kw):
    leg = ax.legend(fontsize=7, frameon=False, labelcolor=INK, **kw)
    return leg


def fig_encoding(m, out):
    es = m["encoding_summary"]
    ns = sorted(int(n) for n in es)
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for v, c in VAR_COLOR.items():
        xs = [n for n in ns if v in es[str(n)]]
        if not xs:
            continue
        axs[0].plot(xs, [es[str(n)][v]["n_vars"] for n in xs], "-o", color=c, lw=2, ms=4, label=v)
        ys = [es[str(n)][v]["qubo_range"] for n in xs]
        ok = [(x, y) for x, y in zip(xs, ys) if y > 0]
        if ok:
            axs[1].semilogy(*zip(*ok), "-o", color=c, lw=2, ms=4, label=v)
    axs[0].axhline(300, color=INK2, lw=0.8, ls=":")
    _style(axs[0], "bits of N", "QUBO variables (median of instances)", "(a) qubits vs bit length")
    _legend(axs[0], loc="upper left")
    axs[1].axhline(2 ** 53, color=INK2, lw=0.8, ls=":"); axs[1].text(ns[-1], 2 ** 53 * 2, "float64 exact limit", fontsize=7, color=INK2, ha="right")
    _style(axs[1], "bits of N", "largest / smallest |QUBO coefficient|", "(b) coefficient dynamic range")
    _legend(axs[1], loc="upper left")
    before = [es[str(n)]["free_pq_before"] for n in ns]
    after = [es[str(n)]["table+elim"]["free_pq"] for n in ns]
    axs[2].plot(ns, before, "-o", color=SLOT[0], lw=2, ms=4, label="LSB / MSB fixed only")
    axs[2].plot(ns, after, "-o", color=SLOT[2], lw=2, ms=4, label="after rule-based preprocessing")
    _style(axs[2], "bits of N", "free p, q bits (median)", "(c) search space left by preprocessing"); _legend(axs[2], loc="upper left")
    axs[3].bar(ns, [100 * es[str(n)]["frac_solved_by_preprocessing"] for n in ns], color=SLOT[2], width=0.7)
    _style(axs[3], "bits of N", "% of instances", "(d) solved outright by preprocessing")
    fig.tight_layout(); fig.savefig(out / "encoding_scaling.png", dpi=130); plt.close(fig)


def _arm_series(per_n, arm, key):
    xs, y, lo, hi, cens = [], [], [], [], []
    for n in sorted(int(k) for k in per_n):
        d = per_n[str(n)]
        if arm not in d or d[arm][key]["stat"] is None:
            continue
        xs.append(n); y.append(d[arm][key]["stat"]); lo.append(d[arm][key]["lo"]); hi.append(d[arm][key]["hi"])
        cens.append(d[arm].get("n_censored", 0) * 2 >= d[arm]["n"])
    return np.array(xs), np.array(y), np.array(lo), np.array(hi), np.array(cens, bool)


def fig_success(m, out):
    per_n = m["per_n"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for arm in ("SA*", "LS", "dSB", "SQA", "uniform"):
        xs, y, lo, hi, cens = _arm_series(per_n, arm, "p_ub")
        if not len(xs):
            continue
        ax.fill_between(xs, lo, hi, color=ARM_COLOR[arm], alpha=0.12, lw=0)
        ax.semilogy(xs, y, "-", color=ARM_COLOR[arm], lw=2, label=ARM_LABEL[arm])
        ax.semilogy(xs[~cens], y[~cens], "o", color=ARM_COLOR[arm], ms=5)
        if cens.any():
            ax.semilogy(xs[cens], y[cens], "v", mfc="white", color=ARM_COLOR[arm], ms=7)
    _style(ax, "bits of N", "P(factors found) per sample (median over instances, 95 % CI)",
           "Success per read / restart / guess (open triangle: median is a 3/samples upper bound)")
    _legend(ax, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "p_success_vs_bits.png", dpi=130); plt.close(fig)


def fig_tts(m, out):
    per_n, fits = m["per_n"], m["fits"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axs[0]
    for arm in ("SA*", "LS", "dSB", "SQA", "uniform"):
        xs, y, lo, hi, cens = _arm_series(per_n, arm, "log10_E99")
        if not len(xs):
            continue
        ax.fill_between(xs, lo, hi, color=ARM_COLOR[arm], alpha=0.15, lw=0)
        ax.plot(xs, y, "-", color=ARM_COLOR[arm], lw=2, label=ARM_LABEL[arm])
        ax.plot(xs[~cens], y[~cens], "o", color=ARM_COLOR[arm], ms=5)
        if cens.any():
            ax.plot(xs[cens], y[cens], "^", mfc="white", color=ARM_COLOR[arm], ms=6)
    for key, name, lab in (("trial_log10_div", "trial division", "trial division (divisions)"),
                           ("rho_log10_evals", "Pollard rho", "Pollard-Brent rho (f evaluations)")):
        xs = [int(n) for n in sorted(per_n, key=int) if key in per_n[n]]
        ax.plot(xs, [per_n[str(n)][key]["stat"] for n in xs], "--", color=ARM_COLOR[name], lw=2, label=lab)
    _style(ax, "bits of N", "log10 evaluations to 99 % success (median, 95 % CI)",
           "(a) evaluations to solution (open = lower bound)")
    lo_y, hi_y = ax.get_ylim(); ax.set_ylim(lo_y, hi_y + 0.45 * (hi_y - lo_y))     # head-room for the legend
    _legend(ax, loc="upper left", ncol=2)
    ax = axs[1]
    for arm in ("SA*", "LS"):
        xs, y, lo, hi, cens = _arm_series(per_n, arm, "log10_TTS99_s")
        if not len(xs):
            continue
        ax.fill_between(xs, lo, hi, color=ARM_COLOR[arm], alpha=0.15, lw=0)
        ax.plot(xs, y, "-", color=ARM_COLOR[arm], lw=2, label=ARM_LABEL[arm])
        ax.plot(xs[~cens], y[~cens], "o", color=ARM_COLOR[arm], ms=5)
        if cens.any():
            ax.plot(xs[cens], y[cens], "^", mfc="white", color=ARM_COLOR[arm], ms=6)
    for key, name in (("trial_time_s", "trial division"), ("rho_time_s", "Pollard rho")):
        xs = [int(n) for n in sorted(per_n, key=int) if key in per_n[n]]
        ax.plot(xs, [np.log10(per_n[str(n)][key]) for n in xs], "--", color=ARM_COLOR[name], lw=2, label=f"{name} (Python)")
    _style(ax, "bits of N", "log10 seconds to 99 % success (this laptop)", "(b) wall-clock time to solution")
    _legend(ax, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "tts_scaling.png", dpi=130); plt.close(fig)


def fig_landscape(m, out):
    det = m.get("_audit_details")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for v, c, lab in (("table+elim", VAR_COLOR["table+elim"], "column QUBO (table+elim)"),
                      ("direct+elim", VAR_COLOR["direct+elim"], "direct QUBO (direct+elim)")):
        pts = [(a["n_vars"], a["basin_ground"], a["uniform_factor"]) for rows in det.values() for r in rows
               if v in r and r[v].get("exhaustive") and r[v]["n_vars"] > 0 for a in [r[v]]] if det else []
        if pts:
            x, b, u = map(np.array, zip(*pts))
            axs[0].semilogy(x, b, "o", color=c, ms=6, label=f"{lab}: ground-state basin of steepest descent")
    qa = [(r["quartic_pq"]["free"], r["quartic_pq"]["basin_ground"]) for rows in (det or {}).values() for r in rows
          if r["quartic_pq"].get("exhaustive") and r["quartic_pq"]["free"] > 0]
    if qa:
        x, b = map(np.array, zip(*qa))
        axs[0].semilogy(x, b, "s", color=SLOT[0], ms=6, mfc="white", label="quartic (N - pq)^2 over p, q bits only")
    xs = np.arange(1, 25)
    _style(axs[0], "variables in the landscape", "fraction of states", "(a) exact 1-flip steepest-descent basin of the factors")
    _legend(axs[0], loc="lower left")
    es = m["encoding_summary"]; ns = sorted(int(n) for n in es)
    for v in ("table+elim", "block2+elim", "direct+elim", "table"):
        xs = [n for n in ns if v in es[str(n)]]
        axs[1].semilogy(xs, [es[str(n)][v]["unit_gap_after_autoscale"] for n in xs], "-o", color=VAR_COLOR[v], lw=2, ms=4, label=v)
    _style(axs[1], "bits of N", "an energy difference of 1 after scaling h to [-2, 2], J to [-1, 1]",
           "(b) the integer gap after annealer auto-scaling")
    _legend(axs[1], loc="lower left")
    fig.tight_layout(); fig.savefig(out / "landscape.png", dpi=130); plt.close(fig)


def fig_variants(m, out, var):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for v in ("table+elim", "block2+elim", "direct+elim", "table+elim+sym"):
        xs, ys = [], []
        for n in sorted(int(k) for k in var):
            ps = [r[v]["p"] for r in var[str(n)] if v in r]
            if ps:
                xs.append(n); ys.append(max(np.median(ps), 1e-5))
        if xs:
            ax.semilogy(xs, ys, "-o", color=VAR_COLOR[v], lw=2, ms=5, label=v)
    _style(ax, "bits of N", "median P(factors) per SA read, 128 sweeps (0 drawn at 1e-5)",
           "Fewer qubits is not easier: SA on four encodings")
    _legend(ax, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "encoding_variants_sa.png", dpi=130); plt.close(fig)


def make_all(payload: dict, out):
    out = Path(out)
    m = dict(payload["metrics"])
    det = payload.get("details", {})
    m["_audit_details"] = det.get("audit")
    fig_encoding(m, out)
    fig_success(m, out)
    fig_tts(m, out)
    fig_landscape(m, out)
    if det.get("variants"):
        fig_variants(m, out, det["variants"])
