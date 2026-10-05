"""Figures for run.py (matplotlib, Agg). Colours: fixed categorical order blue, orange, aqua, yellow, magenta,
green, violet, red; diverging blue <-> grey <-> red for the crossover (blue = tensor network cheaper)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TOP_LABEL = {"1d": "1-D chain", "2d": "2-D grid"}


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 2})
    return plt


def make_figures(agg, records, tn_records, dens, cfg, out, traj=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt = _setup()
    _crossover(plt, agg, cfg, out)
    _xeb_noise(plt, agg, cfg, out)
    if traj:
        _xeb_noise_exact(plt, records, traj, cfg, out)
    if agg["mps"]:
        _mps(plt, agg, cfg, out)
    if dens:
        _density(plt, agg, out, traj or [])


def _crossover(plt, agg, cfg, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#104281", "#6da7ec", "#f0efec", "#f19a99", "#a32322"])
    table = agg["crossover"]["table"]
    ns, ds = cfg["sizes"], cfg["depths"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    for i, top in enumerate(("1d", "2d")):
        for j, metric in enumerate(("flops", "wall")):
            ax = axes[i, j]
            M = np.full((len(ds), len(ns)), np.nan)
            est = np.zeros_like(M, dtype=bool)
            for a, d in enumerate(ds):
                for b, n in enumerate(ns):
                    row = table.get(f"{top}_n{n}_d{d}")
                    if row and row[f"log10_ratio_{metric}"] is not None:
                        M[a, b] = row[f"log10_ratio_{metric}"]
                        est[a, b] = metric == "wall" and row["t_amp_estimated"]
            lim = max(3.0, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 3.0)
            im = ax.imshow(M, origin="lower", cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
            for a in range(len(ds)):
                for b in range(len(ns)):
                    if np.isfinite(M[a, b]):
                        ax.text(b, a, f"{M[a, b]:+.1f}{'*' if est[a, b] else ''}", ha="center", va="center", fontsize=7.5,
                                color="#0b0b0b" if abs(M[a, b]) < 0.6 * lim else "#ffffff")
            ax.set_xticks(range(len(ns)), [str(n) for n in ns])
            ax.set_yticks(range(len(ds)), [str(d) for d in ds])
            ax.set_xlabel("qubits n")
            ax.set_ylabel("depth d (CZ cycles)")
            what = "contraction cost (complex MACs)" if metric == "flops" else "wall-clock, this laptop"
            ax.set_title(f"{TOP_LABEL[top]}: {what}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.85, label="log10 ratio  (<0: TN cheaper)")
    fig.suptitle("log10( cost of 1000 single-amplitude contractions (quimb + cotengra) / cost of one full statevector (Aer) )"
                 "\n> 0 (red): the statevector is cheaper;  * = amplitude time extrapolated from the contraction cost", fontsize=9.5)
    fig.savefig(out / "crossover_heatmap.png", dpi=150)
    plt.close(fig)


def _xeb_noise(plt, agg, cfg, out):
    nmax = max(cfg["sizes"])
    depths = [4, 12 if 12 in cfg["depths"] else cfg["depths"][-1]]
    S = cfg["shots"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), constrained_layout=True)
    p1s = np.logspace(-4, math.log10(0.03), 200)
    from rcs_xeb.xeb import fidelity_model
    spoof_style = [("product_exact_marginals", "product of exact marginals", CAT[1]),
                   ("patch", "patch (cut CZs deleted)", CAT[2]),
                   (f"patch_top1of{cfg['K']}", f"patch + top-1-of-{cfg['K']} (sampled)", CAT[3]),
                   ("truncated_k1", "last CZ layer deleted", CAT[4]),
                   ("mps_chi64", "MPS chi = 64", CAT[6]),
                   ("mps_chi16", "MPS chi = 16", CAT[5])]
    for i, top in enumerate(("1d", "2d")):
        for j, d in enumerate(depths):
            ax = axes[i, j]
            g = agg["per_point"].get(f"{top}_n{nmax}_d{d}")
            if not g:
                ax.set_visible(False)
                continue
            xid = g["xeb_ideal_exact"]
            ax.plot(p1s, [fidelity_model(g["n_1q"], g["n_cz"], p) * xid for p in p1s], color=CAT[0],
                    label="noisy device (global-depolarising model)")
            pts = [(float(k), v) for k, v in g["noisy_model"].items() if float(k) > 0]
            xp = [p for p, _ in pts]
            yp = [v["xeb_sampled"] for _, v in pts]
            ep = [v["xeb_sampled_se_samples"] for _, v in pts]
            ok = [k for k in range(len(yp)) if yp[k] > 0]
            ax.errorbar([xp[k] for k in ok], [yp[k] for k in ok], yerr=[ep[k] for k in ok], fmt="o", ms=5, color=CAT[0],
                        mec="white", mew=1, capsize=2, label=f"device samples ({S}), mean of seeds, ±SE")
            ax.axhline(xid, color=CAT[0], ls=":", lw=1.2)
            ax.axhspan(1e-7, 2 / math.sqrt(S), color="#e4e3df", alpha=0.6, lw=0)
            ax.text(1.1e-4, 2 / math.sqrt(S) * 0.6, f"< 2 SE at {S} samples: unresolvable", fontsize=7, color="#52514e")
            for name, lab, col in spoof_style:
                v = g["spoofers"].get(name)
                if v is None:
                    continue
                val = v["exact"] if v["exact"] is not None else v["sampled"]
                if val is not None and val > 0:
                    ax.axhline(val, color=col, ls="--", lw=1.6, label=f"{lab}: {val:.2g}")
                else:
                    ax.plot([], [], color=col, ls="--", label=f"{lab}: {val:.1g} (<= 0)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-6, max(3, 3 * xid))
            ax.set_xlim(1e-4, 0.035)
            ax.grid(True, which="major")
            ax.set_xlabel("single-qubit depolarising p1  (p2 = 10 p1)")
            ax.set_ylabel("expected linear XEB")
            ax.set_title(f"{TOP_LABEL[top]}, n = {nmax}, depth {d}: noiseless XEB {xid:.2f}", fontsize=9)
            ax.legend(fontsize=6.5, loc="lower left", frameon=False)
    fig.suptitle(f"n = {nmax}: device XEB from the global-depolarising MODEL (underestimates the exact value, see §5.6)\n"
                 f"vs classical spoofers (exact expectations, mean of {len(cfg.get('seeds', [0, 1, 2]))} circuit seeds)", fontsize=9.5)
    fig.savefig(out / "xeb_vs_noise_model_nmax.png", dpi=150)
    plt.close(fig)


def _mps(plt, agg, cfg, out):
    n_full = max({v["n"] for v in agg["mps"].values()}, key=lambda n: (len(next(x for x in agg["mps"].values() if x["n"] == n)["chis"]), n))
    mps = {f"{v['topology']}_d{v['depth']}": v for v in agg["mps"].values() if v["n"] == n_full}
    chis = [int(c) for c in next(iter(mps.values()))["chis"]]
    ramp = BLUES[1:] if len(chis) <= 6 else BLUES
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    n = None
    for i, top in enumerate(("1d", "2d")):
        ax = axes[i]
        ds = sorted(v["depth"] for v in mps.values() if v["topology"] == top)
        for c, chi in enumerate(chis):
            F = [mps[f"{top}_d{d}"]["chis"][str(chi)]["F"] for d in ds]
            ax.plot(ds, F, marker="o", ms=5, color=ramp[min(c, len(ramp) - 1)], label=f"chi = {chi}")
        n = next(v["n"] for v in mps.values())
        ax.axhline(0.99, color="#52514e", ls=":", lw=1)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("depth d")
        ax.set_ylabel("fidelity |<psi|psi_chi>|^2")
        ax.set_title(f"{TOP_LABEL[top]}, n = {n}: MPS fidelity (mean of seeds)", fontsize=9)
        ax.grid(True)
        ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    for i, top in enumerate(("1d", "2d")):
        ds = sorted(v["depth"] for v in mps.values() if v["topology"] == top)
        cs = [mps[f"{top}_d{d}"]["chi_star_F099"] for d in ds]
        y = [c if c is not None else 2 * max(chis) for c in cs]
        ax.plot(ds, y, marker="o", ms=6, color=CAT[i], label=f"{TOP_LABEL[top]}: smallest chi with F >= 0.99")
        miss = [k for k, c in enumerate(cs) if c is None]
        ax.plot([ds[k] for k in miss], [y[k] for k in miss], "o", ms=9, mfc="white", mec=CAT[i], mew=1.5)
        ax.plot(ds, [mps[f"{top}_d{d}"]["chi_exact_bound"] for d in ds], ls="--", lw=1.2, color=CAT[i],
                label=f"{TOP_LABEL[top]}: exact-MPS bound (max over bonds)")
    ax.axhline(max(chis), color="#52514e", ls=":", lw=1)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("depth d")
    ax.set_ylabel("bond dimension chi")
    ax.set_title(f"smallest chi with F >= 0.99 (open: > {max(chis)})", fontsize=9)
    ax.grid(True)
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(out / "mps_chi_vs_depth.png", dpi=150)
    plt.close(fig)


def _xeb_noise_exact(plt, records, traj, cfg, out):
    """Exact expected noisy XEB (Pauli trajectories) vs the model and vs spoofers, one circuit per panel (same seed)."""
    n_fig = max(r["n"] for r in traj)
    ds_avail = sorted({r["depth"] for r in traj if r["n"] == n_fig})
    depths = ds_avail[:1] + ds_avail[-1:] if len(ds_avail) > 1 else ds_avail
    from rcs_xeb.xeb import fidelity_model
    fig, axes = plt.subplots(2, len(depths), figsize=(5 * len(depths), 7.2), constrained_layout=True, squeeze=False)
    p1s = np.logspace(-4, math.log10(0.035), 200)
    S = cfg["shots"]
    spoof_style = [("product_exact_marginals", "product of exact marginals", CAT[1]),
                   ("patch", "patch (cut CZs deleted)", CAT[2]),
                   (f"patch_top1of{cfg['K']}", f"patch + top-1-of-{cfg['K']} (sampled)", CAT[3]),
                   ("truncated_k1", "last CZ layer deleted", CAT[4]),
                   ("mps_chi16", "MPS chi = 16", CAT[5]),
                   ("mps_chi64", "MPS chi = 64", CAT[6])]
    for i, top in enumerate(("1d", "2d")):
        for j, d in enumerate(depths):
            ax = axes[i, j]
            tr = sorted([r for r in traj if (r["topology"], r["n"], r["depth"]) == (top, n_fig, d)], key=lambda r: r["p1"])
            if not tr:
                ax.set_visible(False)
                continue
            rec = next(x for x in records if (x["topology"], x["n"], x["depth"], x["seed"]) == (top, n_fig, d, tr[0]["seed"]))
            xid = rec["xeb_ideal_exact"]
            ax.plot(p1s, [fidelity_model(rec["n_1q"], rec["n_cz"], p) * xid for p in p1s], color=CAT[0], ls=":", lw=1.6,
                    label="global-depolarising model F x XEB_ideal")
            ok = [r for r in tr if r["xeb"] > 0]
            ax.errorbar([r["p1"] for r in ok], [r["xeb"] for r in ok], yerr=[r["se"] for r in ok], fmt="o-", ms=6,
                        color=CAT[0], mec="white", mew=1, capsize=2, label=f"noisy device, exact (Pauli trajectories, T = {tr[0]['T']})")
            ax.axhline(xid, color=CAT[0], ls="-", lw=0.8, alpha=0.6)
            ax.axhspan(1e-7, 2 / math.sqrt(S), color="#e4e3df", alpha=0.6, lw=0)
            ax.text(1.1e-4, 2 / math.sqrt(S) * 0.6, f"< 2 SE at {S} samples", fontsize=7, color="#52514e")
            for name, lab, col in spoof_style:
                v = rec["spoofers"].get(name)
                if v is None:
                    continue
                val = v["exact"] if v["exact"] is not None else v["xeb"]
                if val > 0:
                    ax.axhline(val, color=col, ls="--", lw=1.6, label=f"{lab}: {val:.2g}")
                else:
                    ax.plot([], [], color=col, ls="--", label=f"{lab}: {val:.1g} (<= 0)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-4, max(3, 3 * xid))
            ax.set_xlim(1e-4, 0.035)
            ax.grid(True)
            ax.set_xlabel("single-qubit depolarising p1  (p2 = 10 p1)")
            ax.set_ylabel("expected linear XEB")
            ax.set_title(f"{TOP_LABEL[top]}, n = {n_fig}, depth {d}, seed {tr[0]['seed']}: noiseless XEB {xid:.2f}", fontsize=9)
            ax.legend(fontsize=6.3, loc="lower left", frameon=False)
    fig.suptitle(f"n = {n_fig}: exact expected XEB of the noisy circuit vs classical spoofers at zero quantum cost", fontsize=9.5)
    fig.savefig(out / "xeb_vs_noise.png", dpi=150)
    plt.close(fig)


def _density(plt, agg, out, traj):
    """Exact noisy XEB (density matrix, n <= 10; Pauli trajectories, n = 8-20) vs the two global-depolarising models."""
    rows = [dict(r, src="density") for r in agg["density_validation"]["rows"].values() if r["p1"] > 0]
    rows += [dict(xeb_exact=r["xeb"], se=r["se"], src="trajectories", **{k: r[k] for k in ("topology", "n", "depth", "p1",
             "model_pauli", "model_replace")}) for r in traj]
    ns = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True, sharey=True)
    for j, (form, lab) in enumerate((("replace", "F = prod(1 - p_gate)"), ("pauli", "F = prod(1 - p_gate (1 - 4^-k))"))):
        ax = axes[j]
        for c, n in enumerate(ns):
            for src, mk in (("density", "o"), ("trajectories", "^")):
                rr = [r for r in rows if r["n"] == n and r["src"] == src and r["xeb_exact"] > 0]
                if rr:
                    ax.plot([r[f"model_{form}"] for r in rr], [r["xeb_exact"] for r in rr], mk, ms=6, color=CAT[c % len(CAT)],
                            mec="white", mew=0.8, ls="none", label=f"n = {n}, {src}")
        lo = 1e-4
        ax.plot([lo, 3], [lo, 3], color="#52514e", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, 3)
        ax.set_ylim(lo, 3)
        ax.set_xlabel(f"global-depolarising prediction, {lab}")
        ax.set_ylabel("exact noisy XEB")
        ax.set_title(f"model '{form}' vs exact (dotted: y = x); depths 4-12, both topologies", fontsize=9)
        ax.grid(True)
    axes[0].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.savefig(out / "density_validation.png", dpi=150)
    plt.close(fig)
