"""Figures for run.py (matplotlib, Agg). Same palette as experiments 34–37: a fixed categorical order (blue, orange,
aqua, yellow, magenta, green, violet, red) for identities, one blue ramp (light → dark) for ordered magnitudes
(θ_h, δ, p1, step). One y-axis per panel, legends on every multi-series panel, log axes where the data span decades."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
GREY = "#6b6a66"


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                         "lines.linewidth": 1.8, "legend.frameon": False})
    return plt


def _ramp(k: int) -> list[str]:
    if k <= 1:
        return [BLUES[-2]]
    idx = np.linspace(1, len(BLUES) - 1, k).round().astype(int)
    return [BLUES[i] for i in idx]


def _pos(v):
    v = np.asarray(v, float)
    return np.where(v > 0, v, np.nan)


def _yerr(e, se):
    """Error bars that stay positive on a log axis: lower bar capped just below the point."""
    e = np.asarray(e, float); se = np.asarray(se, float)
    return np.vstack([np.minimum(se, 0.999 * e), se])


def make_figures(m: dict, out: Path, hw: list[dict] | None = None) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt = _setup()
    made = []
    for fn in (_trotter, _entanglement, _cost_vs_theta, _noise, _utility):
        try:
            name = fn(plt, m, out, hw) if fn is _utility else fn(plt, m, out)
            if name:
                made.append(name)
        except Exception as e:  # a missing section must not kill the run
            print(f"[plots] {fn.__name__} skipped: {e!r}")
    return made


def _trotter(plt, m, out):
    tr = m["trotter"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ns = sorted(tr["per_n"], key=int)
    for ci, n in enumerate(ns):
        for order, ls in (("1", "--"), ("2", "-")):
            rows = tr["per_n"][n]["orders"].get(order, [])
            if not rows:
                continue
            dt = [r["dt"] for r in rows]
            axes[0].plot(dt, _pos([r["err_z"] for r in rows]), ls, color=CAT[ci % 8], marker="o", ms=3,
                         label=f"n = {n}, order {order}")
            axes[1].plot(dt, _pos([r["infidelity"] for r in rows]), ls, color=CAT[ci % 8], marker="o", ms=3)
    for ax, yl in zip(axes, ["|Δ⟨Z_mid⟩| vs exp(−iHT)", "1 − F vs exp(−iHT)"]):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major"); ax.set_xlabel("Trotter step dt (T = %.1f)" % tr["T"])
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=7, ncol=2)
    sl = tr["per_n"][ns[-1]]["slopes"]
    axes[0].set_title(f"TFIM chain, h/J = {tr['h_over_J']:g}; fitted slopes at n = {ns[-1]}: "
                      + ", ".join(f"order {o}: {sl[o]['z']:.2f}" for o in sorted(sl)), fontsize=8)
    axes[1].set_title("infidelity slopes: " + ", ".join(f"order {o}: {sl[o]['infid']:.2f}" for o in sorted(sl)), fontsize=8)
    fig.tight_layout(); fig.savefig(out / "trotter_error.png", dpi=150); plt.close(fig)
    return "trotter_error.png"


def _entanglement(plt, m, out):
    ch = m["chain_quench"]; ki = m["kicked_ising"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ci, n in enumerate(sorted(ch, key=int)):
        r = ch[n]
        axes[0].plot(r["t"], r["S_half"], color=CAT[ci % 8], label=f"n = {n}")
        axes[1].plot(r["t"], r["chi_1e-3"], color=CAT[ci % 8], label=f"n = {n}")
        if "chi_1e-2" in r:
            axes[1].plot(r["t"], r["chi_1e-2"], "--", color=CAT[ci % 8], label=f"n = {n}, ε = 10⁻²")
    axes[0].set_xlabel("t (J = 1)"); axes[0].set_ylabel("S_half (bits)"); axes[0].set_title("TFIM quench, 2nd-order Trotter dt = %g" % ch[next(iter(ch))]["dt"], fontsize=8)
    axes[1].set_xlabel("t"); axes[1].set_ylabel("χ_ε: Schmidt values for 1 − ε weight (middle cut)"); axes[1].set_yscale("log", base=2)
    axes[1].set_title("exact lower bound on any MPS bond dimension", fontsize=8)
    thetas = ki["thetas"]; cols = _ramp(len(thetas))
    for th, c in zip(thetas, cols):
        r = ki["per_theta"][f"{th:.4f}"]
        axes[2].plot(range(1, len(r["S_half"]) + 1), r["S_half"], color=c, label=f"θ_h = {th:.2f}")
    axes[2].set_xlabel("Floquet step"); axes[2].set_ylabel("S_half (bits), MPS middle cut"); axes[2].set_title(f"kicked Ising, {ki['lattice']['name']}", fontsize=8)
    for ax in axes:
        ax.grid(True); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "entanglement_growth.png", dpi=150); plt.close(fig)
    return "entanglement_growth.png"


def _cost_vs_theta(plt, m, out):
    ki = m["kicked_ising"]; thetas = ki["thetas"]; K = ki["steps"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    deltas = ki["deltas"]; cols = _ramp(len(deltas))
    for d, c in zip(deltas, cols):
        terms, errs, budget_x = [], [], []
        for th in thetas:
            s = ki["per_theta"][f"{th:.4f}"]["spd"].get(f"{d:g}")
            if s is None or s["status"] == "skipped":
                terms.append(np.nan); errs.append(np.nan); continue
            if s["steps_done"] == K:
                terms.append(s["terms"][-1]); errs.append(s["err_z_bulk"][-1])
            else:
                terms.append(np.nan); errs.append(np.nan); budget_x.append(th)
        axes[0].plot(thetas, terms, "o-", color=c, ms=4, label=f"δ = {d:g}")
        axes[2].plot(thetas, _pos(errs), "o-", color=c, ms=4, label=f"δ = {d:g}")
        if budget_x:
            axes[0].plot(budget_x, [ki["spd_max_terms"]] * len(budget_x), "x", color=c, ms=7)
    axes[0].axhline(ki["spd_max_terms"], color=GREY, lw=0.8, ls=":")
    axes[0].set_yscale("log"); axes[0].set_ylabel(f"Pauli terms after {K} steps (× = budget hit)"); axes[0].set_title("sparse Pauli dynamics, ⟨Z_bulk⟩", fontsize=8)
    axes[2].set_yscale("log"); axes[2].set_ylabel(f"|Δ⟨Z_bulk⟩| after {K} steps"); axes[2].set_title("SPD error vs exact (only runs that finished)", fontsize=8)
    rs = ki["record_steps"]; cols = _ramp(len(rs))
    for s, c in zip(rs, cols):
        y = [ki["summary"]["chi_99"][str(s)].get(f"{th:.4f}") for th in thetas]
        y = [v if v is not None else np.nan for v in y]
        axes[1].plot(thetas, y, "o-", color=c, ms=4, label=f"after {s} steps")
    axes[1].set_yscale("log", base=2); axes[1].set_ylabel("smallest χ with F ≥ 0.99 (NaN: > max χ)"); axes[1].set_title(f"MPS, χ ≤ {max(ki['chis'])}", fontsize=8)
    for ax in axes:
        ax.set_xlabel("θ_h"); ax.grid(True); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "classical_cost_vs_theta.png", dpi=150); plt.close(fig)
    return "classical_cost_vs_theta.png"


def _noise(plt, m, out):
    nz = m["noise"]; ks = nz["k_list"]; p1s = nz["p1_list"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    cols = _ramp(len([p for p in p1s if p > 0]))
    ci = 0
    for p in p1s:
        g = nz["grid"][f"{p:g}"]
        raw = [g[str(k)]["err_raw"] for k in ks]
        rich = [g[str(k)]["err_zne_richardson"] for k in ks]
        if p == 0:
            for ax in axes:
                ax.plot(ks, _pos(raw), "k--", marker="o", ms=3, label="p = 0 (Trotter error only)")
        else:
            axes[0].plot(ks, _pos(raw), "o-", color=cols[ci], ms=3, label=f"p1 = {p:g}")
            axes[1].plot(ks, _pos(rich), "o-", color=cols[ci], ms=3, label=f"p1 = {p:g}")
            ci += 1
    axes[0].set_title("raw noisy ⟨Z_mid⟩: Trotter + depolarising error", fontsize=8)
    axes[1].set_title(f"after Richardson ZNE over scales {nz['zne_scales']} (amplification {nz['amplification']['richardson']:.2f}×)", fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel(f"Trotter steps k (T = {nz['T']:g}, 2nd order, n = {nz['n']})"); ax.grid(True); ax.legend(fontsize=7)
    axes[0].set_ylabel("|⟨Z_mid⟩ − exact continuous-time|")
    fig.tight_layout(); fig.savefig(out / "noise_vs_trotter.png", dpi=150); plt.close(fig)
    return "noise_vs_trotter.png"


def _utility(plt, m, out, hw=None):
    ut = m["utility"]; thetas = list(ut["per_theta"])
    fig, axes = plt.subplots(1, len(thetas), figsize=(4.6 * len(thetas), 3.6), squeeze=False)
    for ax, key in zip(axes[0], thetas):
        r = ut["per_theta"][key]; steps = r["steps"]
        p1s = sorted(r["noisy"], key=float); cols = _ramp(len(p1s))
        for p, c in zip(p1s, cols):
            e = [r["noisy"][p][str(s)]["err_z_bulk"] for s in steps]
            se = [r["noisy"][p][str(s)]["se_z_bulk"] for s in steps]
            ax.errorbar(steps, e, yerr=_yerr(e, se), fmt="o-", color=c, ms=5, capsize=2, label=f"noisy device p1 = {float(p):g}")
        if r.get("zne"):
            zs = sorted(int(k) for k in r["zne"])
            e = [r["zne"][str(s)]["err_z_bulk"] for s in zs]; se = [r["zne"][str(s)]["se_z_bulk"] for s in zs]
            ax.errorbar(zs, e, yerr=_yerr(e, se), fmt="s", color=CAT[4], ms=7, capsize=3, label=f"ZNE (scales 1, 3) at p1 = {r['zne_p1']:g}")
        for i, chi in enumerate(sorted(r["mps_err"], key=int)):
            ax.plot(steps, _pos([r["mps_err"][chi][str(s)] for s in steps]), ["-", "--", ":"][i % 3], color=CAT[1], marker="^", ms=5, label=f"MPS χ = {chi}")
        for i, d in enumerate(sorted(r["spd_err"], key=float, reverse=True)):
            y = [r["spd_err"][d].get(str(s)) for s in steps]
            y = [v if v is not None else np.nan for v in y]
            ax.plot(steps, _pos(y), ["-", "--", ":"][i % 3], color=CAT[2], marker="v", ms=5, label=f"SPD δ = {float(d):g}")
        hw_marks = ["D", "P", "X", "h"]; hw_cols = ["#0b0b0b", "#52514e", "#8a8984", "#b5b4ae"]
        for hi, rec in enumerate(hw or []):          # real-device points, one marker per record
            raw = [x for x in rec["rows"] if abs(x["theta"] - r["theta"]) < 1e-9 and x["scale"] == 1]
            lab = rec.get("plot_label", rec["backend"]); mk = hw_marks[hi % 4]; col = hw_cols[hi % 4]
            if raw:
                xs = [x["steps"] for x in raw]; e = [x["err_z_bulk"] for x in raw]; se = [x["device"]["se_z_bulk"] for x in raw]
                ax.errorbar(xs, e, yerr=_yerr(e, se), fmt=mk, color=col, ms=7, capsize=3, label=f"{lab} (real device, raw)")
            z = rec.get("zne", {}).get(f"{r['theta']:.4f}")
            if z:
                st = next((x["steps"] for x in rec["rows"] if x["scale"] != 1 and abs(x["theta"] - r["theta"]) < 1e-9), None)
                if st:
                    ez = max(z["err_z_bulk"], 1e-5)
                    ax.errorbar([st], [ez], yerr=_yerr([ez], [z["se_z_bulk"]]), fmt=mk, mfc="white", color=col, ms=7, capsize=3, label=f"{lab} ZNE (scales 1, 3)")
        ax.set_yscale("log"); ax.set_ylim(bottom=1e-5); ax.set_xlabel("Floquet step"); ax.set_ylabel("|Δ⟨Z_bulk⟩| vs exact statevector (floor 10⁻⁵)")
        ax.set_title(f"{ut['lattice']}, θ_h = {r['theta']:.2f}", fontsize=8); ax.grid(True); ax.legend(fontsize=6.5)
        ax.set_xticks(steps)
    fig.tight_layout(); fig.savefig(out / "utility_plot.png", dpi=150); plt.close(fig)
    return "utility_plot.png"
