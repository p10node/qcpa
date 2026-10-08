"""Figures for run.py (matplotlib, Agg)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ARM_STYLE = {
    "gs_exact": ("#1b9e77", "-", "exact ground state (ideal sampler)"),
    "trotter_noiseless": ("#3366cc", "-", "noiseless Trotter states"),
    "noise_model": ("#d95f02", "-", "Trotter + depolarising/readout model"),
    "noise_model+rec": ("#d95f02", ":", "  + configuration recovery"),
    "fake_fez": ("#e7298a", "-", "fake:fez rehearsal (harness)"),
    "fake_fez+rec": ("#e7298a", ":", "  + configuration recovery"),
    "device": ("#7570b3", "-", "ibm_fez device (job db3ll7imb58s73880ej0)"),
    "device+rec": ("#7570b3", ":", "  + configuration recovery"),
    "uniform_sector": ("#999999", "-", "uniform in sector"),
}
CLASSICAL_STYLE = {"cipsi": ("k", "--", "CIPSI selected CI (classical)"),
                   "bfs": ("#555555", "-.", "local-move expansion (classical)"),
                   "oracle_topK": ("k", ":", "top-K by exact |ψ0|² (oracle)")}


def _rel(v, E0):
    return None if v is None else max(v / abs(E0), 1e-7)


def energy_vs_size(fams: dict, path, title: str = ""):
    keys = list(fams)
    ns = sorted({int(n) for f in fams.values() for n in f})
    W = max(4.4 * len(ns), 10.0)
    fig, axes = plt.subplots(len(keys), len(ns), figsize=(W, 3.2 * len(keys) + 1.2), squeeze=False)
    for r, fk in enumerate(keys):
        for c, n in enumerate(ns):
            ax = axes[r][c]
            res = fams[fk].get(str(n)) or fams[fk].get(n)
            if res is None:
                ax.axis("off")
                continue
            E0 = res["E0"]
            for name, a in res["arms"].items():
                col, ls, lab = ARM_STYLE.get(name, ("#666666", "-", name))
                cv = a["curve"]
                xs = [k for k, m in zip(cv["sizes"], cv["median"]) if m is not None]
                if not xs:
                    continue
                med = [_rel(m, E0) for m in cv["median"] if m is not None]
                lo = [_rel(m, E0) for m in cv["lo"] if m is not None]
                hi = [_rel(m, E0) for m in cv["hi"] if m is not None]
                ax.plot(xs, med, ls, color=col, label=lab, lw=1.5, marker="o", ms=2.5)
                ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
            for name, cv in res["classical"].items():
                col, ls, lab = CLASSICAL_STYLE[name]
                ax.plot(cv["sizes"], [_rel(e, E0) for e in cv["err"]], ls, color=col, label=lab, lw=1.2)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_title(f"{fk}, n = {n} (dt {res['dt']:g}, D {res['D']})", fontsize=9)
            ax.grid(alpha=0.3, which="both", lw=0.4)
            if r == len(keys) - 1:
                ax.set_xlabel("subspace size K (distinct configurations)")
            if c == 0:
                ax.set_ylabel("(E_K − E_0) / |E_0|")
    h, l = [], []
    for ax in np.ravel(axes):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(title or "SKQD subspace energy error vs subspace size (median, 95 % band over replicates)", fontsize=10)
    fig.tight_layout(rect=(0, 0.9 / (3.2 * len(keys) + 1.2) + 0.02, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dt_sweep_plot(sweep: dict, path):
    keys = list(sweep["per_family"])
    nc = min(3, len(keys))
    nr = (len(keys) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.4 * nr), squeeze=False)
    for ax in np.ravel(axes)[len(keys):]:
        ax.axis("off")
    for ax, fk in zip(np.ravel(axes), keys):
        d = sweep["per_family"][fk]
        for nk, s in d["per_n"].items():
            E0 = s["E0"]
            ax.plot(s["dts"], [max(e / abs(E0), 1e-7) for e in s["full_pool_err"]], "o-", ms=3, label=f"n = {nk}")
            ch = d["chosen"].get(nk)
            if ch is not None:
                i = s["dts"].index(ch)
                ax.plot([ch], [max(s["full_pool_err"][i] / abs(E0), 1e-7)], "k*", ms=9)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(sweep["dts"], [f"{v:g}" for v in sweep["dts"]], fontsize=7, rotation=45)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("dt"); ax.set_title(fk, fontsize=9)
        if "trotter_error_n12" in d:
            ax2 = ax.twinx()
            ax2.plot(d["trotter_error_n12"]["dts"], d["trotter_error_n12"]["max_infidelity"], "r--", lw=1)
            ax2.set_yscale("log"); ax2.set_ylabel("n = 12 Trotter infidelity (j = D)", color="r", fontsize=8)
        ax.grid(alpha=0.3, lw=0.4)
    for r in range(nr):
        axes[r][0].set_ylabel("noiseless SKQD (E − E0)/|E0|, equal shots", fontsize=8)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Krylov/Trotter step sweep (★ = chosen dt; red dashed = n = 12 Trotter infidelity at j = D)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def d_dependence_plot(dd: dict, path):
    keys = list(dd)
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2), squeeze=False)
    for ax, fk in zip(axes[0], keys):
        for nk, s in dd[fk].items():
            ax.errorbar(s["D"], [e / abs(s["E0"]) for e in s["err_median"]],
                        yerr=[[(m - lo) / abs(s["E0"]) for m, lo in zip(s["err_median"], s["err_lo"])],
                              [(hi - m) / abs(s["E0"]) for m, hi in zip(s["err_median"], s["err_hi"])]],
                        fmt="o-", ms=3, capsize=2, label=f"n = {nk}")
        ax.set_yscale("log"); ax.set_xscale("log", base=2)
        ax.set_xlabel("Krylov dimension D (circuits j = 0 … D)"); ax.set_title(fk, fontsize=9)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0][0].set_ylabel("noiseless SKQD (E − E0)/|E0|")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Energy error vs number of time steps D (4 000 shots per circuit, all distinct configurations)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def quality_plot(fams: dict, path):
    """Ground-state weight captured by each arm's full pool, per family and n."""
    keys = list(fams)
    nc = min(3, len(keys))
    nr = (len(keys) + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.2 * nr + 1.0), squeeze=False)
    for ax in np.ravel(axes)[len(keys):]:
        ax.axis("off")
    for ax, fk in zip(np.ravel(axes), keys):
        ns = sorted(int(n) for n in fams[fk])
        arms = [a for a in ARM_STYLE if any(a in fams[fk][str(n)]["arms"] for n in ns)]
        w = 0.8 / max(1, len(arms))
        for i, a in enumerate(arms):
            ys = [fams[fk][str(n)]["arms"].get(a, {}).get("quality", {}).get("gs_weight_captured", np.nan) for n in ns]
            ys = [max(y, 1e-12) if y == y else np.nan for y in ys]
            ax.bar(np.arange(len(ns)) + i * w, ys, w, color=ARM_STYLE[a][0], alpha=0.55 if "+rec" in a else 1.0,
                   label=ARM_STYLE[a][2].strip(), hatch="//" if "+rec" in a else None)
        ax.set_xticks(np.arange(len(ns)) + 0.4 - w / 2, [f"n={n}" for n in ns])
        ax.set_yscale("log"); ax.set_ylim(1e-12, 2); ax.set_title(fk, fontsize=9)
        ax.set_ylabel("ground-state weight W in subspace", fontsize=8)
        ax.grid(alpha=0.3, axis="y", lw=0.4)
    h, l = [], []
    for ax in np.ravel(axes):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Sample quality: ground-state probability inside each arm's full-pool subspace (20 000 shots)", fontsize=10)
    fig.tight_layout(rect=(0, 0.8 / (3.2 * nr + 1.0) + 0.03, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def hardware_plot(ha: dict, path):
    """Device run summary: (a) XXZ in-sector fraction per circuit vs ISA CZ count, device vs the depolarising + readout
    model and the effective-rate fit; (b) where the excess excitations sit at n = 48, j = 4; (c) device minus each arm
    at equal subspace size, with CIs."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1.25, 1.35]})
    ax = axes[0]
    cols = {"12": "#1b9e77", "24": "#d95f02", "48": "#7570b3"}
    for nk, r in ha["sector_leakage"]["per_n"].items():
        x = r["n_cz_isa"]
        y = r["device"]
        e = np.array(r["device_ci"]).T
        ax.errorbar(x, y, yerr=[np.array(y) - e[0], e[1] - np.array(y)], fmt="o", color=cols[nk], ms=4, capsize=2,
                    label=f"device n = {nk}")
        ax.plot(x, r["model_record"], "--", color=cols[nk], lw=1)
        ax.plot(x, r["fit"]["pred"], ":", color=cols[nk], lw=1.2)
        ax.axhline(r["fit"]["u"], color=cols[nk], lw=0.6, alpha=0.4)
    ax.plot([], [], "k--", lw=1, label="model, calibration medians")
    ax.plot([], [], "k:", lw=1.2, label="model, fitted e per CZ")
    ax.set_xlabel("CZ gates in the circuit (ISA)"); ax.set_ylabel("fraction of shots in the Néel sector")
    ax.set_title("(a) XXZ sector fraction per circuit j = 0…4", fontsize=9)
    ax.set_ylim(0, 1); ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=7)
    ax = axes[1]
    w = 0.4
    for i, (key, lab, c) in enumerate((("xxz_d1_chain48", "XXZ (Néel start)", "#7570b3"),
                                       ("tfim_h1_z_chain48", "TFIM (|0…0⟩ start)", "#e7298a"))):
        se = ha["site_excess"].get(key)
        if not se:
            continue
        d = se["per_j"][-1]["excess_per_site"]
        ax.bar(np.arange(len(d)) + (i - 0.5) * w, d, w, color=c, label=lab)
        if i == 0:
            for q, phys, v in se["per_j"][-1]["excess_top6"][:4]:
                ax.annotate(f"q{phys}", (q - 0.5 * w, v), fontsize=7, ha="center", va="bottom")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("chain site (label = physical qubit)"); ax.set_ylabel("P(1) device − P(1) noiseless")
    ax.set_title("(b) excess excitation per site, n = 48, j = 4", fontsize=9)
    ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=7)
    ax = axes[2]
    keys = list(ha["extended"])
    comps = [("device-trotter_noiseless", "− noiseless Trotter", "#3366cc"), ("device-noise_model", "− noise model", "#d95f02"),
             ("device-cipsi", "− CIPSI", "k")]
    for t, (tag, mk) in enumerate((("K_common", "o"), ("K_boot", "s"))):
        for c, (ck, lab, col) in enumerate(comps):
            xs, ys, lo, hi = [], [], [], []
            for g, key in enumerate(keys):
                d = ha["extended"][key]["diff"][tag][ck]
                xs.append(g + (c - 1) * 0.22 + (t - 0.5) * 0.08)
                ys.append(d["median"]); lo.append(d["median"] - d["lo"]); hi.append(d["hi"] - d["median"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, color=col, ms=3.5, capsize=2, mfc=col if t == 0 else "white",
                        label=f"device {lab} ({'K_common, subset CI' if t == 0 else 'K_boot, bootstrap CI'})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(keys)), [k.replace("_chain", "\nn = ").replace("tfim_h1_z", "TFIM").replace("xxz_d1", "XXZ")
                                     for k in keys], fontsize=8)
    ax.set_ylabel("difference in (E_K − E_0)/|E_0| at equal K")
    ax.set_title("(c) device minus other subspaces at equal size (95 % CI)", fontsize=9)
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.suptitle("Experiment 45 on ibm_fez (job db3ll7imb58s73880ej0, 2026-10-08, 30 circuits × 4 000 shots)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
