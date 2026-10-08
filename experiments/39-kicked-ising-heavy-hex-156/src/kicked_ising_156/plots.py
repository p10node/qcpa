"""Figures for run.py (matplotlib, light theme; categorical colours in fixed order from the repository's reference
palette, identity also carried by marker/line style and a legend)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

C = {"spd": "#2a78d6", "mps": "#eb6834", "model": "#1baf7a", "aer": "#eda100", "exp38": "#e87ba4", "device": "#008300",
     "zne": "#4a3aa7", "ink": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df", "band": "#2a78d6"}
DEVICE = {"raw": ("h", True, "device, raw"), "folded": ("h", False, "device, scale-3 fold"),
          "zne": ("*", True, "device, two-point ZNE")}
LABEL = {"z_bulk": "⟨Z_b⟩ (bulk qubit)", "m": "magnetisation M", "z10": "weight-10 Z string", "z17": "weight-17 Z string"}


def _style(ax):
    ax.grid(True, color=C["grid"], lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=C["muted"], labelsize=8)


def _grid(n):
    cols = min(3, n)
    rows = math.ceil(n / cols)
    return rows, cols


def _legend(fig, axes, ncol=3):
    h, lab = [], []
    for ax in np.ravel(axes):
        for a, b in zip(*ax.get_legend_handles_labels()):
            if b not in lab:
                h.append(a)
                lab.append(b)
    fig.legend(h, lab, loc="lower center", ncol=ncol, fontsize=8, frameon=False)
    return len(lab)


def observable_grid(path: Path, M: dict, thetas: list[str], o: str) -> None:
    """One observable vs Floquet step, one panel per θ_h: exact light-cone points, SPD (smallest completed δ solid,
    next δ dotted; × = the step where it collapsed to exactly 0), MPS (χ = 128 solid, χ = 32 dotted), the calibration
    model's prediction, the fake-backend Aer light cone and experiment 38's 21-qubit hardware points; with
    R["device"] (rows {k, obs, value, se, kind: raw | folded | zne}) the hardware points of this experiment's own job."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = _grid(len(thetas))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.0 * rows + 1.0), squeeze=False)
    for idx, tk in enumerate(thetas):
        ax = axes[idx // cols][idx % cols]
        _style(ax)
        R = M["referees_by_theta"][tk]
        ks = np.arange(1, R["K"] + 1)
        spd = R["spd"].get(o, {})
        done = [d for d in sorted(spd, key=float) if spd[d]["steps_done"] > 0]
        for n_, d in enumerate(done[:2]):
            v = spd[d]["values"]
            ax.plot(ks[:len(v)], v, color=C["spd"], lw=2 if n_ == 0 else 1, ls="-" if n_ == 0 else ":",
                    label="SPD, smallest δ" if n_ == 0 else "SPD, next larger δ")
            c = spd[d]["collapsed_at_step"]
            if c:
                ax.plot([c], [0], marker="x", color=C["spd"], ms=7, ls="none", label="SPD collapsed to 0")
        for chi, mv in R["mps"].items():
            kk = sorted(int(k) for k in mv["per_step"])
            big = int(chi) >= 128
            ax.plot(kk, [mv["per_step"][str(k)][o] for k in kk], color=C["mps"], lw=2 if big else 1,
                    ls="-" if big else ":", marker="s" if big else None, ms=3, label=f"MPS χ={chi}")
        ex = sorted((int(k), v[o]) for k, v in R["lightcone"].items() if v.get(o) is not None)
        if ex:
            ax.plot([a for a, _ in ex], [b for _, b in ex], ls="none", marker="o", ms=6, mfc=C["ink"], mec="white",
                    mew=1.5, label="exact (light cone)", zorder=5)
        lm = sorted((int(k), v[o]) for k, v in (R.get("lightcone_mps") or {}).items() if v.get(o) is not None)
        if lm:
            ax.plot([a for a, _ in lm], [b for _, b in lm], ls="none", marker="o", ms=7, mfc="white", mec=C["ink"],
                    mew=1.5, label="exact (light-cone MPS, error ≤ 0.01)", zorder=5)
        pm = R["model"].get(o)
        if pm:
            ax.plot(ks[:len(pm)], pm, color=C["model"], lw=1.5, ls="--", label="calibration model (noisy SPD)")
        if o == "z_bulk":
            for k, v in R["aer"].items():
                ax.errorbar([int(k)], [v["z_bulk"]], yerr=[v["se_z_bulk"]], fmt="D", ms=6, color=C["aer"], mec="white",
                            label="fake_fez Aer noise, light cone", zorder=6)
        for row in R.get("exp38_hw", []):
            if o in row:
                ax.errorbar([row["steps"]], [row[o]], yerr=[row.get(f"se_{o}", 0)], fmt="^", ms=6, mfc="white",
                            color=C["exp38"], label="exp 38: ibm_fez, 21-qubit patch")
        for row in R.get("device", []):
            if row["obs"] != o:
                continue
            mk, filled, lab = DEVICE[row["kind"]]
            col = C["zne"] if row["kind"] == "zne" else C["device"]
            dx = {"raw": 0.0, "folded": -0.35, "zne": 0.35}[row["kind"]]
            ax.errorbar([row["k"] + dx], [row["value"]], yerr=[row["se"]], fmt=mk, ls="none", elinewidth=1.4, capsize=0,
                        ms=10 if mk == "*" else 7, color=col, mfc=col if filled else "white",
                        mec=col if not filled else "white", mew=1.2, label=lab, zorder=7)
        for k in R["hw_steps"]:
            ax.axvline(k, color=C["grid"], lw=1, zorder=0)
        ax.set_title(f"θ_h = {float(tk):.2f}", fontsize=10, color=C["ink"])
        if idx % cols == 0:
            ax.set_ylabel(LABEL[o], fontsize=9, color=C["ink"])
        if idx // cols == rows - 1:
            ax.set_xlabel("Floquet steps k", fontsize=9, color=C["ink"])
    for idx in range(len(thetas), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    nl = _legend(fig, axes)
    gl = M.get("graph_label")
    fig.suptitle(f"{LABEL[o]} on the {M['graph_n']}-qubit fake_fez graph (grey verticals: hardware steps)" if gl is None
                 else f"{LABEL[o]}: {gl}\n(grey verticals: hardware steps)", fontsize=11, color=C["ink"])
    fig.tight_layout(rect=(0, 0.03 + 0.03 * math.ceil(nl / 3), 1, 0.96 if gl is None else 0.90))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ladder(path: Path, lad: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = _grid(len(lad))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.0 * rows + 0.9), squeeze=False)
    shades = ["#9ec3ee", "#5f9de3", "#2a78d6", "#174a8a"]          # one blue ramp, light = large δ
    for idx, (tk, L) in enumerate(lad.items()):
        ax = axes[idx // cols][idx % cols]
        _style(ax)
        ds = sorted(L["spd"], key=lambda d: -float(d))
        for n_, d in enumerate(ds):
            errs = L["spd"][d]
            kk = [k for k, e in zip(L["k"], errs) if e is not None]
            ee = [max(e, 1e-6) for e in errs if e is not None]
            ax.semilogy(kk, ee, color=shades[min(n_, 3)], lw=1.4, marker="o", ms=3, label=f"SPD δ = {d}")
        for chi, errs in sorted(L["mps"].items(), key=lambda t: int(t[0])):
            kk = [k for k, e in zip(L["k"], errs) if e is not None]
            ee = [max(e, 1e-6) for e in errs if e is not None]
            big = int(chi) >= 128
            ax.semilogy(kk, ee, color=C["mps"], lw=2 if big else 1, marker="s", ms=3, ls="-" if big else ":",
                        label=f"MPS χ = {chi}")
        ax.axhline(1 / math.sqrt(4000), color=C["muted"], lw=1, ls="--", label="one shot SE at 4 000 shots (⟨Z⟩ ≈ 0)")
        ax.set_title(f"θ_h = {float(tk):.2f}", fontsize=10, color=C["ink"])
        if idx % cols == 0:
            ax.set_ylabel("|referee − exact ⟨Z_b⟩|", fontsize=9)
        if idx // cols == rows - 1:
            ax.set_xlabel("Floquet steps k (light cone ≤ 19 qubits)", fontsize=9)
    for idx in range(len(lad), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    nl = _legend(fig, axes, ncol=4)
    fig.suptitle("Track record of the approximate referees on the exact light-cone ⟨Z_b⟩ (151 qubits; 10⁻⁶ = exact)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.03 + 0.03 * math.ceil(nl / 4), 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def clifford_checks(path: Path, rows: list[dict], n: int, title: str | None = None,
                    model_label: str = "calibration model (noisy SPD)", prereg_label: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    _style(ax)
    ks = [r["k"] for r in rows if r.get("model") is not None]
    ax.axhline(1.0, color=C["ink"], lw=1.5, label="exact (Stim): every check = +1")
    ax.plot(ks, [r["model"] for r in rows if r.get("model") is not None], color=C["model"], ls="--", marker="o",
            label=model_label)
    ss = [r for r in rows if r.get("stim") is not None]
    if ss:
        ax.errorbar([r["k"] for r in ss], [r["stim"] for r in ss], yerr=[r["stim_se"] for r in ss], fmt="D",
                    color=C["aer"], mec="white", label="Stim sample, 4 000 shots (same model)")
    pp = [r for r in rows if r.get("prereg") is not None]
    if pp:
        ax.plot([r["k"] for r in pp], [r["prereg"] for r in pp], ls=":", marker="o", mfc="white", color=C["muted"],
                label=prereg_label)
    dd = [r for r in rows if r.get("device") is not None]
    if dd:
        ax.errorbar([r["k"] for r in dd], [r["device"] for r in dd], yerr=[r["device_se"] for r in dd], fmt="h", ms=8,
                    color=C["device"], mec="white", label="device, 4 000 shots", zorder=6)
        for r in dd:
            ax.annotate(f"{r['device']:.3f}", (r["k"], r["device"]), textcoords="offset points", xytext=(8, -10),
                        fontsize=7, color=C["ink"])
    for r in rows:
        if r.get("dimension") == 0:
            ax.annotate("k = %d: no Z stabiliser\n(output exactly uniform)" % r["k"], (r["k"], 0.05), fontsize=7,
                        color=C["muted"], ha="center")
        elif r.get("model") is None:
            ax.annotate("k = %d: no check\nof weight ≤ 12" % r["k"], (r["k"], 0.05), fontsize=7, color=C["muted"],
                        ha="center")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(min(r["k"] for r in rows) - 1.5, max(r["k"] for r in rows) + 1.5)
    ax.set_xlabel("Floquet steps k (θ_h = π/2)", fontsize=9)
    ax.set_ylabel("mean sign-corrected plaquette", fontsize=9)
    ax.set_title(title or f"Clifford checks on {n} qubits: plaquette (cycle) Z-stabilisers", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.94))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chip(path: Path, cg) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    g = cg.graph()
    pos = nx.kamada_kawai_layout(g)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axis("off")
    col = ["#2a78d6", "#eb6834", "#1baf7a"]
    for c, edges in enumerate(cg.colours):
        nx.draw_networkx_edges(g, pos, edgelist=edges, edge_color=col[c], width=1.6, ax=ax)
    other = [q for q in g.nodes if q not in cg.cluster17 and q not in cg.path10]
    nx.draw_networkx_nodes(g, pos, nodelist=other, node_size=18, node_color="#d6d5cf", ax=ax)
    nx.draw_networkx_nodes(g, pos, nodelist=cg.cluster17, node_size=30, node_color="#e87ba4", ax=ax, label="weight-17 cluster")
    nx.draw_networkx_nodes(g, pos, nodelist=cg.path10, node_size=30, node_color="#4a3aa7", ax=ax, label="weight-10 path")
    nx.draw_networkx_nodes(g, pos, nodelist=[cg.bulk], node_size=80, node_color="#0b0b0b", ax=ax, label="bulk qubit b")
    ax.set_title(f"{cg.name}: {cg.n} qubits, {len(cg.edges)} couplers in 3 colour classes (blue/orange/aqua = CZ layers 1–3)",
                 fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
