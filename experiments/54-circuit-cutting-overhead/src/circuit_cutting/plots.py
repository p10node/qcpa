"""Figures from results.json (`run.py --replot` redraws them). Fixed categorical order, thin marks, log axes where
the quantity spans decades, one y-scale per panel."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#8a8984"
INK = "#0b0b0b"
INK2 = "#52514e"


def _style(ax, title=None):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="major", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")


def _series(points: dict, n: int, th: float, tc: str) -> list[dict]:
    recs = [r for key, r in points.items() if key.startswith(f"{n}|{th}|{tc}|")]
    return sorted(recs, key=lambda r: r["k"])


def make_figures(payload: dict, out: Path) -> None:
    out = Path(out)
    cfg, m = payload["config"], payload["metrics"]
    ch = m["chain"]
    n = max(cfg["chain_n"]); th = max(cfg["theta_h"])
    a, b = n // 2 - 1, n // 2
    zz = f"Z{a}Z{b}"
    tcs = [f"{-math.pi / 2:.4f}"] + [f"{t:.4f}" for t in cfg["theta_cut_reduced"]]

    # 1 variance vs k -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, oname, title in ((axes[0], zz, f"(a) cross-cut ⟨Z{a}Z{b}⟩"), (axes[1], "M", "(b) magnetisation M")):
        for i, tc in enumerate(tcs):
            recs = _series(ch["points"], n, th, tc)
            if not recs:
                continue
            ks = np.array([r["k"] for r in recs])
            v = np.array([r["obs"][oname]["cut"]["var_per_draw"] for r in recs])
            lo = np.array([r["obs"][oname]["cut"]["var_ci"][0] for r in recs])
            hi = np.array([r["obs"][oname]["cut"]["var_ci"][1] for r in recs])
            vt = np.array([r["obs"][oname]["var_theory"] for r in recs])
            g = recs[0]["gamma_per_cut"]
            ax.errorbar(ks, v, yerr=[v - lo, hi - v], fmt="o", ms=5, color=C[i], lw=1.2, capsize=2,
                        label=f"θ_cut = {float(tc):+.3f} (γ = {g:.2f})")
            ax.plot(ks, vt, "--", color=C[i], lw=1.2)
            if i == 0:
                vu = [r["obs"][oname]["uncut"]["var_per_draw"] for r in recs]
                ax.plot(ks, vu, "s-", color=GRAY, ms=4, lw=1.2, label="un-cut circuit, per shot")
        ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel("variance per shot", fontsize=9)
        _style(ax, title)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Kicked-Ising chain n = {n}, θ_h = {th}: measured per-shot variance (points, 95% CI) vs exact theory (dashed)",
                 fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(out / "variance_vs_k.png", dpi=130); plt.close(fig)

    # 2 shots for SE 0.02 ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, tc in enumerate(tcs):
        recs = _series(ch["points"], n, th, tc)
        if not recs:
            continue
        ks = [r["k"] for r in recs]
        ax.plot(ks, [r["obs"][zz]["cut"]["shots_for_se_0.02"] for r in recs], "o-", color=C[i], ms=5, lw=1.5,
                label=f"chain, θ_cut = {float(tc):+.3f}")
        if i == 0:
            ax.plot(ks, [r["obs"][zz]["uncut"]["shots_for_se_0.02"] for r in recs], "s-", color=GRAY, ms=4, lw=1.2,
                    label="un-cut circuit")
    q = m["qaoa"]["points"]
    ks = sorted(int(x) for x in q)
    ax.plot(ks, [q[str(x)]["obs"]["cut_fraction"]["cut"]["shots_for_se_0.02"] for x in ks], "D-", color=C[4], ms=5,
            lw=1.5, label="QAOA cut fraction (k = separator edges)")
    ax.axhline(cfg["shot_budget"], color=C[7], lw=1, ls=":")
    ax.text(0.98, cfg["shot_budget"] * 1.3, "budget 10⁶ shots", color=INK2, fontsize=7, ha="right",
            transform=ax.get_yaxis_transform())
    ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel("shots for standard error 0.02", fontsize=9)
    _style(ax, f"Shots for SE 0.02 on ⟨Z{a}Z{b}⟩ (chain n = {n}) and on the QAOA cut fraction")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "shots_vs_k.png", dpi=130); plt.close(fig)

    # 3 RMSE vs equal-shot un-cut, and controls -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for i, nn in enumerate(cfg["chain_n"]):
        recs = _series(ch["points"], nn, th, tcs[0])
        aa, bb = nn // 2 - 1, nn // 2
        ks = [r["k"] for r in recs]
        ax.plot(ks, [r["obs"][f"Z{aa}Z{bb}"]["cut"]["rmse"] for r in recs], "o-", color=C[i], ms=5, lw=1.5,
                label=f"cut, n = {nn}")
        ax.plot(ks, [r["obs"][f"Z{aa}Z{bb}"]["uncut"]["rmse"] for r in recs], "s:", color=C[i], ms=4, lw=1.0,
                label=f"un-cut, n = {nn}")
    recs = _series(ch["points"], n, th, tcs[0])
    Nd = recs[0]["obs"][zz]["cut"]["draws_per_rep"]
    ks = [r["k"] for r in recs]
    ax.plot(ks, [math.sqrt(r["Gamma2"] / Nd) for r in recs], "--", color=GRAY, lw=1, label="Γ/√N")
    ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel(f"RMSE over repetitions ({Nd} shots each)", fontsize=9)
    _style(ax, f"(a) ⟨Z_aZ_b⟩ error at equal shots, θ_h = {th}")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[1]
    names = {"control_no_meas_sign": "drop measurement signs", "control_no_sign": "drop all signs",
             "control_random_sign": "random signs"}
    for i, (cn, lab) in enumerate(names.items()):
        for j, oname in enumerate((zz, "M")):
            ax.plot(ks, [max(abs(r["obs"][oname]["controls"][cn]["exact_bias"]), 1e-17) for r in recs],
                    ("o-" if j == 0 else "^--"), color=C[i + 1], ms=5, lw=1.3, label=f"{lab}, {'ZZ' if j == 0 else 'M'}")
    ax.plot(ks, [max(abs(r["obs"][zz]["cut"]["bias_ci"][0]), abs(r["obs"][zz]["cut"]["bias_ci"][1])) for r in recs],
            "s-", color=C[0], ms=4, lw=1.2, label="QPD estimator: |95% CI bound| of bias, ZZ")
    ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel("|bias| (exact, controls)", fontsize=9)
    _style(ax, f"(b) Removing the sign bookkeeping, n = {n}")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "bias_and_controls.png", dpi=130); plt.close(fig)

    # 4 allocation strategies ---------------------------------------------------------------------
    al = m["allocation"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    zza = f"Z{al['n'] // 2 - 1}Z{al['n'] // 2}"
    ks = sorted(int(x) for x in al["points"])
    for i, S in enumerate(al["S_list"]):
        y = [al["points"][str(k)]["sampled"][str(S)][zza]["var_per_shot"] / al["points"][str(k)]["Gamma2"] for k in ks]
        yt = [al["points"][str(k)]["sampled"][str(S)][zza]["var_per_shot_theory"] / al["points"][str(k)]["Gamma2"] for k in ks]
        ax.plot(ks, y, "o", color=C[i], ms=5, label=f"sampled terms, S = {S} shots per draw")
        ax.plot(ks, yt, "-", color=C[i], lw=1.2)
    y = [al["points"][str(k)]["exhaustive"][zza]["var_per_shot"] / al["points"][str(k)]["Gamma2"] for k in ks]
    ax.plot(ks, y, "D", color=C[4], ms=5, label=f"every sub-experiment, {al['exhaustive_S']} shots each")
    yt = [al["points"][str(k)]["exhaustive"][zza].get("var_per_shot_theory") for k in ks]
    if all(v is not None for v in yt):
        ax.plot(ks, [v / al["points"][str(k)]["Gamma2"] for v, k in zip(yt, ks)], "-", color=C[4], lw=1.2)
    ax.axhline(1.0, color=GRAY, lw=1, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel("per-shot variance / Γ²", fontsize=9)
    _style(ax, f"Shot allocation at equal total shots, ⟨{zza}⟩, n = {al['n']} (lines: exact theory)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "allocation.png", dpi=130); plt.close(fig)

    # 5 wall-clock ---------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    recs = _series(ch["points"], n, th, tcs[0])
    ks = [r["k"] for r in recs]
    ax.plot(ks, [r["time"]["full_statevector_s"] for r in recs], "s-", color=GRAY, ms=4, lw=1.5, label=f"full statevector (Aer, {n} qubits)")
    if "cut_exact_enumeration_s" in recs[0]["time"]:
        ax.plot(ks, [r["time"]["cut_exact_enumeration_s"] for r in recs], "o-", color=C[0], ms=5, lw=1.5,
                label="exact term sum: all 2·5^k fragments")
    ax.plot(ks, [r["time"]["cut_tree_with_sampling_s"] for r in recs], "^-", color=C[1], ms=5, lw=1.5,
            label="cut sampler (fragments + shots)")
    if "mps" in recs[0]:
        ax.plot(ks, [r["mps"][str(2 ** r["k"])]["time_s"] for r in recs], "D-", color=C[2], ms=5, lw=1.5,
                label="MPS χ = 2^k (exact)")
    ax.set_yscale("log"); ax.set_xlabel("cut gates k", fontsize=9); ax.set_ylabel("wall-clock (s)", fontsize=9)
    _style(ax, f"Classical cost on this laptop, chain n = {n}, θ_h = {th}")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "wallclock.png", dpi=130); plt.close(fig)
