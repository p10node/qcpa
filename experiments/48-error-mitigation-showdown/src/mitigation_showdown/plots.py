"""Figures for run.py (matplotlib, Agg). Palette as in experiments 34–38: fixed categorical order for identities
(here: the arms), one blue ramp for ordered magnitudes (lattice size)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUES = ["#9ec5f4", "#3987e5", "#0d366b"]
GREY = "#6b6a66"
ARM_ORDER = ["raw", "trex", "zne", "pea", "fold"]
ARM_COLOUR = {a: CAT[i] for i, a in enumerate(ARM_ORDER)}
MARK = {"raw": "o", "trex": "s", "zne": "^", "pea": "D", "fold": "v"}


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                         "lines.linewidth": 1.6, "legend.frameon": False})
    return plt


def pareto(rows: list[dict], path: Path, title_note: str = "", device: list[dict] | None = None) -> None:
    """Per lattice size: x = QPU seconds per circuit point (4 000 shots × noise factors), y = total error at that
    budget |bias| + 1.96·SE (median over the informative certified points, bar = interquartile range), one marker per
    arm, k = 5 filled and k = 10 open. `device` (scripts/analyse_hardware_offline.py → `pareto_points`) adds the measured
    points of the real runs, drawn larger with a black edge at the billed QPU seconds per circuit."""
    plt = _setup()
    from matplotlib.lines import Line2D
    ns = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(1, len(ns), figsize=(3.6 * len(ns), 3.5 if device else 3.3), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], ns):
        for a in ARM_ORDER:
            for k, fill in ((5, True), (10, False)):
                sel = [r for r in rows if r["n"] == n and r["arm"] == a and r["k"] == k and r["informative"]
                       and r["certified"] and r["model_reliable"] and np.isfinite(r["total_error_95"])]
                if not sel:
                    continue
                y = np.array([r["total_error_95"] for r in sel])
                x = sel[0]["qpu_s_point"] * (1.06 if k == 10 else 1.0)
                med, lo, hi = np.median(y), np.percentile(y, 25), np.percentile(y, 75)
                ax.errorbar([x], [med], yerr=[[med - lo], [hi - med]], fmt=MARK[a], ms=6 if device else 7,
                            color=ARM_COLOUR[a], mfc=ARM_COLOUR[a] if fill else "white", capsize=2,
                            alpha=0.75 if device else 1.0, label=f"{a}" if k == 5 else None)
        for d in device or []:
            if d["n"] != n:
                continue
            x = d["x"] * (1.06 if d["k"] == 10 else 1.0)
            med = d["y_median"]
            ax.errorbar([x], [med], yerr=[[med - d["y_q25"]], [d["y_q75"] - med]], fmt=MARK[d["arm"]], ms=9,
                        color=ARM_COLOUR[d["arm"]], mfc=ARM_COLOUR[d["arm"]] if d["k"] == 5 else "white",
                        mec="#0b0b0b", mew=1.3, capsize=3, ecolor=ARM_COLOUR[d["arm"]], zorder=5,
                        label=f"{d['arm']}" if d["k"] == 5 else None)
        ax.axhline(0.02, color=GREY, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        if device:
            from matplotlib.ticker import FixedLocator, NullFormatter
            ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 5]))
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("QPU s per circuit point (4 000 shots)")
        ax.set_title(f"n = {n}")
        ax.grid(True, which="both")
    axes[0][0].set_ylabel("|bias| + 1.96·SE  (certified points)" if device else
                          "|bias| + 1.96·SE  (model, certified points)")
    h, lab = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        hh, ll = ax.get_legend_handles_labels()
        for a, b in zip(hh, ll):
            if b not in lab:
                h.append(a)
                lab.append(b)
    if device:
        h = [Line2D([], [], marker=MARK[a], ls="", color=ARM_COLOUR[a], ms=7) for a in ARM_ORDER]
        lab = list(ARM_ORDER)
        h += [Line2D([], [], marker="o", ls="", color="#b9b8b4", ms=6, alpha=0.75),
              Line2D([], [], marker="o", ls="", color="#b9b8b4", mec="#0b0b0b", mew=1.3, ms=9)]
        lab += ["Pauli model (fake:fez)", "ibm_fez 2026-10-08"]
    fig.legend(h, lab, loc="lower center", ncol=7 if device else 5, fontsize=8, title="filled k = 5, open k = 10",
               title_fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(("Bias vs cost per mitigation arm: Pauli model (fake:fez calibration) and the ibm_fez runs (black edge)"
                  if device else "Bias vs cost per mitigation arm (fake:fez calibration, Pauli noise model)") + title_note,
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_to_target(rows: list[dict], path: Path) -> None:
    """QPU seconds to reach |bias| + 1.96·SE ≤ 0.02 per arm (median over informative certified points), per (n, k);
    arms whose median point cannot reach it at any shot count are marked '∞' at the top."""
    plt = _setup()
    keys = sorted({(r["n"], r["k"]) for r in rows})
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    width = 0.8 / len(ARM_ORDER)
    meds = {}
    for a in ARM_ORDER:
        for key in keys:
            sel = [float(r["qpu_s_to_target"]) for r in rows if (r["n"], r["k"]) == key and r["arm"] == a
                   and r["informative"] and r["certified"] and r["model_reliable"]]
            if sel:
                meds[(a, key)] = float(np.median(sel))
    fin = [v for v in meds.values() if np.isfinite(v)]
    top = (max(fin) if fin else 10.0) * 8
    for j, a in enumerate(ARM_ORDER):
        xs, ys = [], []
        for i, key in enumerate(keys):
            v = meds.get((a, key))
            if v is None:
                continue
            x = i + (j - 2) * width
            if np.isfinite(v):
                xs.append(x)
                ys.append(v)
            else:
                ax.text(x, top / 2.2, "∞", ha="center", va="center", fontsize=10, color=ARM_COLOUR[a], fontweight="bold")
        if xs:
            ax.bar(xs, ys, width=width, color=ARM_COLOUR[a])
    from matplotlib.patches import Patch
    handles = [Patch(color=ARM_COLOUR[a], label=a) for a in ARM_ORDER]
    ax.set_yscale("log")
    ax.set_ylim(0.3, top)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"n={n}\nk={k}" for n, k in keys])
    ax.set_ylabel("QPU s to |bias| + 1.96σ ≤ 0.02")
    ax.legend(handles=handles, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(True, axis="y", which="major")
    ax.set_title("Cost to reach the 0.02 target (median over certified, informative points; model; ∞ = bias ≥ 0.02)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def zne_curves(examples: list[dict], path: Path) -> None:
    """Noisy model values E(λ) vs noise factor at a few points, with the exponential / linear extrapolations of the
    ZNE (1, 3, 5) and PEA (1, 1.5, 2) arms and the referee at λ = 0."""
    plt = _setup()
    fig, axes = plt.subplots(1, len(examples), figsize=(3.4 * len(examples), 3.0), squeeze=False)
    for ax, ex in zip(axes[0], examples):
        E = ex["E"]
        lam = [1.0, 1.5, 2.0, 3.0, 5.0]
        ys = [E["l1"], E["l1.5"], E["l2"], E["l3"], E["l5"]]
        ax.plot(lam, ys, "o", color=GREY, label="model E(λ)")
        xx = np.linspace(0, 5, 100)
        for a, col, fx in (("zne", ARM_COLOUR["zne"], (1.0, 3.0, 5.0)), ("pea", ARM_COLOUR["pea"], (1.0, 1.5, 2.0))):
            p = ex["arms"][a]
            fy = [E["l1"] if f == 1 else E[f"l{f:g}"] for f in fx]
            if p["extrapolator"] == "exponential" and all(v * fy[0] > 0 for v in fy):
                b = np.polyfit(fx, np.log(np.abs(fy)), 1)
                ax.plot(xx, np.sign(fy[0]) * np.exp(np.polyval(b, xx)), color=col, lw=1, ls=":")
            elif p["extrapolator"] == "linear":
                b = np.polyfit(fx, fy, 1)
                ax.plot(xx, np.polyval(b, xx), color=col, lw=1, ls=":")
            ax.plot([0], [p["value"]], MARK[a], color=col, ms=8,
                    label=f"{a} → {p['value']:+.3f} ± {p['se']:.3f} ({p['extrapolator']})")
        ax.axhline(ex["referee"], color="#0b0b0b", lw=0.8, ls="--", label=f"referee {ex['referee']:+.3f}")
        ax.set_xlabel("noise factor λ")
        ax.set_title(ex["title"], fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True)
    axes[0][0].set_ylabel("⟨O⟩ (readout-corrected)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
