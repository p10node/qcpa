"""Figures: LER vs p per family (all decoders), time per shot, threshold crossings, gap to ILP."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["mwpm", "mwpm_corr", "bposd_cs", "bposd0", "bp_ms", "bp_ps", "ilp", "none", "random"]
LABEL = {"mwpm": "MWPM (PyMatching)", "mwpm_corr": "correlated MWPM", "bposd_cs": "BP+OSD-CS7", "bposd0": "BP+OSD-0", "bp_ms": "BP min-sum",
         "bp_ps": "BP product-sum", "ilp": "exact min-weight (ILP)", "none": "no decoder", "random": "random consistent corr."}
# categorical slots of the reference palette, fixed order; controls in neutral grey
COLOR = {"mwpm": "#2a78d6", "bposd_cs": "#eb6834", "bposd0": "#1baf7a", "bp_ms": "#eda100", "bp_ps": "#e87ba4",
         "ilp": "#008300", "mwpm_corr": "#4a3aa7", "none": "#8a8984", "random": "#b5b4ae"}
MARKER = {"mwpm": "o", "mwpm_corr": "P", "bposd_cs": "s", "bposd0": "D", "bp_ms": "^", "bp_ps": "v", "ilp": "*", "none": "x", "random": "+"}
LS = {"none": ":", "random": ":", "ilp": "--"}
D_SHADES = ["#9ec5f4", "#5b9be6", "#2a78d6", "#1a4f93", "#0d2f5c"]


def _style(ax):
    ax.grid(alpha=0.25, which="both", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _series(points: dict, dec: str):
    xs, ys, lo, hi, zero_x, zero_hi = [], [], [], [], [], []
    for pk, pt in sorted(points.items(), key=lambda kv: float(kv[0])):
        m = pt["decoders"].get(dec)
        if m is None:
            continue
        p = float(pk)
        if m["failures"] == 0:
            zero_x.append(p)
            zero_hi.append(m["ci_hi"])
        else:
            xs.append(p)
            ys.append(m["ler"])
            lo.append(m["ci_lo"])
            hi.append(m["ci_hi"])
    return np.array(xs), np.array(ys), np.array(lo), np.array(hi), zero_x, zero_hi


def plot_ler_vs_p(family_res: dict, title: str, xlabel: str, path) -> None:
    keys = list(family_res)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.1 * len(keys), 4.0), sharey=True, squeeze=False)
    for ax, key in zip(axes[0], keys):
        pts = family_res[key]
        for dec in ORDER:
            xs, ys, lo, hi, zx, zh = _series(pts, dec)
            if len(xs) == 0 and not zx:
                continue
            if len(xs):
                ax.errorbar(xs, ys, yerr=np.clip([ys - lo, hi - ys], 0, None), color=COLOR[dec], marker=MARKER[dec], ms=5,
                            ls=LS.get(dec, "-"), lw=1.6, capsize=2, label=LABEL[dec])
            if zx:
                ax.scatter(zx, zh, marker="v", facecolors="none", edgecolors=COLOR[dec], s=28, lw=1.0,
                           label=None if len(xs) else LABEL[dec] + " (0 fails: 95% upper bound)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(key, fontsize=10)
        ax.set_xlabel(xlabel)
        _style(ax)
    axes[0][0].set_ylabel("logical error rate per shot (Wilson 95% CI)")
    h, l = axes[0][-1].get_legend_handles_labels()
    seen = {}
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=min(5, len(seen)), fontsize=8, frameon=False)
    fig.suptitle(title + "  (hollow ▽ = zero failures, plotted at the 95% upper bound)", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_time_per_shot(rows: list[tuple[str, dict]], path) -> None:
    """rows: [(instance label, timing dict)]"""
    decs = [d for d in ["mwpm", "mwpm_corr", "bp_ms", "bp_ps", "bposd0", "bposd_cs", "ilp"] if any(d in t for _, t in rows)]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.85 * len(rows) + 2), 4.3))
    width = 0.8 / len(decs)
    x = np.arange(len(rows))
    for j, d in enumerate(decs):
        vals = [t[d]["us_per_shot"] if d in t else np.nan for _, t in rows]
        ax.bar(x + (j - (len(decs) - 1) / 2) * width, vals, width * 0.92, color=COLOR[d], label=LABEL[d])
    ax.set_yscale("log")
    for xi, (_, t) in zip(x, rows):
        if "mwpm" not in t and "mwpm" in decs:
            ax.text(xi - 0.4 + width / 2, 0.02, "MWPM\nn/a", transform=ax.get_xaxis_transform(), fontsize=6.5,
                    color="#52514e", ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("decoding time per shot (µs, single thread)")
    ax.set_title("Decoding cost per shot (timing pass; MWPM via decode_batch, others per-shot calls)", fontsize=9)
    _style(ax)
    ax.legend(fontsize=7.5, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_thresholds(panels: list[dict], path) -> None:
    """panels: [{"title", "curves": {label: (p, ler, lo, hi)}, "crossings": [(label, p, lo, hi)], "xlabel"}]"""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.0), squeeze=False)
    for ax, pan in zip(axes[0], panels):
        for i, (lab, (p, y, lo, hi)) in enumerate(pan["curves"].items()):
            p, y, lo, hi = map(np.asarray, (p, y, lo, hi))
            ok = y > 0
            ax.errorbar(p[ok], y[ok], yerr=np.clip([y[ok] - lo[ok], hi[ok] - y[ok]], 0, None), color=D_SHADES[min(i + 1, 4)], marker="o",
                        ms=4, lw=1.6, capsize=2, label=lab)
        notes = []
        for lab, pc, clo, chi in pan["crossings"]:
            if pc is None:
                notes.append(f"{lab}: none on grid")
                continue
            ax.axvline(pc, color="#52514e", lw=1.0, ls="--")
            if clo is not None and chi is not None:
                ax.axvspan(clo, chi, color="#52514e", alpha=0.08)
            notes.append(f"{lab}: {pc:.2g}")
        if notes:
            ax.text(0.98, 0.03, "crossings\n" + "\n".join(notes), transform=ax.transAxes, fontsize=7, ha="right",
                    va="bottom", color="#0b0b0b", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c3c2b7", lw=0.6))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(pan["title"], fontsize=9.5)
        ax.set_xlabel(pan["xlabel"])
        _style(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    axes[0][0].set_ylabel("logical error rate per shot")
    fig.suptitle("Adjacent-size crossings (dashed; shaded = 95% parametric-bootstrap interval; coarse grid)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gap(panels: list[dict], path) -> None:
    """panels: [{"title", "p": [...], "series": {dec: [frac per p]}, "xlabel"}]"""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), squeeze=False)
    for ax, pan in zip(axes[0], panels):
        for dec, ys in pan["series"].items():
            ax.plot(pan["p"], ys, color=COLOR[dec.split(":")[0]], marker=MARKER[dec.split(":")[0]], lw=1.6, ms=5,
                    label=pan.get("labels", {}).get(dec, LABEL[dec.split(":")[0]]))
        ax.set_xscale("log")
        ax.set_title(pan["title"], fontsize=9.5)
        ax.set_xlabel(pan["xlabel"])
        ax.set_ylabel(pan.get("ylabel", "fraction of shots"))
        _style(ax)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Distance to the exact minimum-weight decoder (ILP) on the same shots", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
