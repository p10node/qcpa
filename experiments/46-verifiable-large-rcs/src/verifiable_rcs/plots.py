"""Figures for results/ (matplotlib, static PNG for the README).

Palette: the reference categorical order (blue, orange, aqua, yellow) by region size, fixed per size so a size keeps
its colour in every figure; text in neutral ink; recessive grid; one y-axis per panel.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SIZE_ORDER = ["n20", "n40", "n80", "chip"]


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _col(size):
    return SERIES[SIZE_ORDER.index(size)] if size in SIZE_ORDER else INK2


def _hw_A(hw, s):
    rows = sorted((r for r in hw["A"] if r["size"] == s), key=lambda r: r["cycles"])
    return rows


def fig_decay(res: dict, out: Path, suffix: str, hw: dict | None = None):
    M = res["metrics"]
    reh = (M.get("rehearsal") or {}).get("analysis") or {}
    if hw:                                         # the device replaces the rehearsal dots; the twin stays as prediction
        reh = {"B": reh.get("B") or {}}
    tw = M["predictions"]["clifford_twin"]
    calp = M["predictions"]["calibration_per_circuit"]
    meta = {r["label"]: r for r in M["job"]["circuits"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    sizes = [s for s in SIZE_ORDER if any(v["n"] and k.startswith(f"T_{s}_") for k, v in tw["per_circuit"].items())]
    for s in sizes:
        c = _col(s)
        pts = sorted((v["cycles"], v["p_success"], v["p_success_se"]) for k, v in tw["per_circuit"].items()
                     if k.startswith(f"T_{s}_") and k.endswith("_s0") and v["p_success"] > 2 * v["p_success_se"])
        if pts:                                    # twin points above 2 SE only (no noise-floor plateau)
            x, y, e = zip(*pts)
            ax.plot(x, y, color=c, lw=1.2, ls="--", alpha=0.8)
        cal = sorted((2 * int(k.split("_d")[1][:2]), v["F_proc"]) for k, v in calp.items() if k.startswith(f"A_{s}_"))
        if hw:                                     # the device's own calibration model of the circuits it ran
            cal = [(r["cycles"], r["F_cal_proc"]) for r in _hw_A(hw, s)]
        if cal:
            x, y = zip(*cal)
            ax.plot(x, y, color=c, lw=1.0, ls=":", alpha=0.9)
        if hw and _hw_A(hw, s):
            rows = _hw_A(hw, s)
            pos = [r for r in rows if r["k"] > 0]
            if pos:
                ax.errorbar([r["cycles"] for r in pos], [r["P"] for r in pos],
                            yerr=[[r["P"] - r["P_ci95"][0] for r in pos], [r["P_ci95"][1] - r["P"] for r in pos]],
                            fmt="s", ms=6, color=c, mec=INK, mew=0.8, capsize=2, label=f"{s} ibm_fez (n = {rows[0]['n']})")
            zero = [r for r in rows if r["k"] == 0]
            if zero:
                ax.plot([r["cycles"] for r in zero], [r["P_ci95"][1] for r in zero], "v", ms=6, color=c, mec=INK, mew=0.8)
            fit = (hw["A_fits"].get(s) or {}).get("fit")
            if fit:
                xx = np.linspace(min(r["cycles"] for r in rows), max(r["cycles"] for r in rows), 50)
                ax.plot(xx, fit["A"] * fit["f"] ** xx, color=c, lw=1.4)
        rp = sorted((v["cycles"], v["p_success"], v["p_success_se"], v["n"]) for k, v in (reh.get("A") or {}).items() if k.startswith(f"A_{s}_"))
        n = rp[0][3] if rp else next((v["n"] for k, v in tw["per_circuit"].items() if k.startswith(f"T_{s}_")), None)
        if hw:
            continue
        if rp:
            x, y, e, _ = zip(*rp)
            ax.errorbar(x, np.maximum(y, 1e-4), yerr=e, fmt="o", ms=5, color=c, mec="white", mew=1, capsize=2,
                        label=f"{s} (n = {n})")
        else:
            ax.plot([], [], "o", color=c, label=f"{s} (n = {n}), twin only")
    ax.set_yscale("log")
    ax.set_xlabel("mirror cycles 2d")
    ax.set_ylabel("success probability P(target) (A)")
    if hw:
        ax.set_title("A mirror: ibm_fez (squares, 95 % CI; ▼ = upper limit at 0 / 4 000; solid = fit),\n"
                     "fake:fez Clifford twin (dashed), ibm_fez calibration model F_proc (dotted)", fontsize=8, color=INK)
    else:
        ax.set_title("A mirror: rehearsal (dots), Clifford twin (dashed), calibration F_proc (dotted)", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax = axes[1]
    for s in SIZE_ORDER:
        rb = sorted((v["depth"], v["product_ratio"], v["product_ratio_se"], v["n"]) for k, v in (reh.get("B") or {}).items()
                    if k.startswith(f"B_{s}_") and v["product_ratio"] is not None)
        cb = []
        for k, v in calp.items():
            if k.startswith(f"B_{s}_") and "per_patch_F" in v:
                sizes = M["referees"][k].get("patch_sizes") or [99] * len(v["per_patch_F"])
                cb.append((int(k.split("_d")[1][:2]), math.prod(F for F, sz in zip(v["per_patch_F_proc"], sizes) if sz >= 8)))
        cb.sort()
        c = _col(s)
        if hw:
            hb = sorted((r["depth"], r["ratio"], r["ratio_se"], r["n"], r["F_cal_proc"]) for r in hw["B"]
                        if r["patch"] == "product" and r["label"].startswith(f"B_{s}_"))
            cb = [(d, F) for d, _, _, _, F in hb]
        if cb:
            x, y = zip(*cb)
            ax.plot(x, y, color=c, lw=1.0, ls=":")
        if rb:
            x, y, e, n = zip(*rb)
            ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=c, mec="white", mew=1, capsize=2, alpha=0.5 if hw else 1,
                        label=f"{s} rehearsal (n = {n[0]})" if hw else f"{s} (n = {n[0]})")
        if hw and hb:
            x, y, e, n, _ = zip(*hb)
            ax.errorbar(x, y, yerr=e, fmt="s", ms=6, color=c, mec=INK, mew=0.8, capsize=2, label=f"{s} ibm_fez (n = {n[0]})")
    ax.set_yscale("log")
    ax.set_xlabel("cycles d")
    ax.set_ylabel("Π_patches XEB/XEB_ideal (B)")
    ax.set_title("B patch XEB: ibm_fez (squares), fake:fez rehearsal (faded dots),\nibm_fez calibration F_proc (dotted); an upper bound on fidelity"
                 if hw else "B patch XEB: rehearsal (dots), calibration F_proc (dotted)", fontsize=8 if hw else 9, color=INK)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"decay{suffix}.png", dpi=150)
    plt.close(fig)


def fig_eps(res: dict, out: Path, suffix: str, hw: dict | None = None):
    M = res["metrics"]
    reh = (M.get("rehearsal") or {}).get("headline") or {}
    if hw:
        reh = {}
    tw = M["predictions"]["clifford_twin"]["headline"]
    e36 = M["predictions"]["exp36"]
    fig, ax = plt.subplots(figsize=(7.6, 5.6) if hw else (6.4, 3.8))
    series = [("A rehearsal (Haar mirror)", reh, "A_eps_lumped", "A_eps_lumped_se", SERIES[0], "o"),
              ("B rehearsal (patch XEB)", reh, "B_eps_lumped", "B_eps_lumped_se", SERIES[1], "s"),
              ("A Clifford twin, fake:fez" if hw else "A Clifford twin", tw, "A_eps_lumped", "A_eps_lumped_se", SERIES[2] if not hw else "#9a9994", "D")]
    for name, H, k, kse, c, mk in series:
        pts = [(r["n"], r[k], r.get(kse)) for r in H.get("rows", []) if r.get(k) is not None]
        if pts:
            x, y, e = zip(*pts)
            ax.errorbar(x, y, yerr=[v or 0 for v in e], fmt=mk + "-", ms=5, lw=1.2, color=c, mec="white", mew=1, capsize=2, label=name)
    cal = [(r["n"], r["Acalp_eps_lumped"]) for r in tw.get("rows", []) if r.get("Acalp_eps_lumped") is not None]
    if cal:
        x, y = zip(*cal)
        ax.plot(x, y, ":", color=INK2, lw=1.2, label="fake:fez calibration model, process e (A circuits)" if hw else
                "calibration model, process infidelity (A circuits)")
    if hw:
        pts = [(v["n"], v["eps"], v["eps_se"]) for v in hw["A_fits"].values() if v.get("eps") is not None]
        if pts:
            x, y, e = zip(*pts)
            ax.errorbar(x, y, yerr=e, fmt="s", ms=7, lw=0, elinewidth=1.4, color=SERIES[0], mec=INK, mew=0.8, capsize=3,
                        label="ibm_fez A, 3-depth fit (SE × √χ²)")
        for (d1, d2), mk, c, dx in (((4, 8), "^", SERIES[1], -1.6), ((8, 16), "v", SERIES[2], 1.6)):
            pp = [(v["n"] + dx, p, v["n"]) for v in hw["A_pairs"].values() for p in v["pairs"] if (p["d1"], p["d2"]) == (d1, d2)]
            fin = [(n, p) for n, p, _ in pp if p.get("eps") is not None]
            if fin:
                ax.errorbar([n for n, _ in fin], [p["eps"] for _, p in fin],
                            yerr=[[p["eps"] - p["eps_ci95"][0] for _, p in fin], [p["eps_ci95"][1] - p["eps"] for _, p in fin]],
                            fmt=mk, ms=5, lw=0, elinewidth=1, color=c, mec=INK, mew=0.5, capsize=2,
                            label=f"ibm_fez A, d = {d1} → {d2} only (95 % CI)")
            lb = [(n, p, n0) for n, p, n0 in pp if p.get("eps") is None and p["k1"] > 0]
            for n, p, n0 in lb:
                lo = p["eps_ci95"][0]
                ax.annotate("", xy=(n, lo + 3e-3), xytext=(n, lo), arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
                ax.plot([n], [lo], "_", ms=12, mew=2, color=c,
                        label=f"ibm_fez A n = {n0}, d = {d1} → {d2}: 95 % lower limit (0 / 4 000 at d = {d2})")
        pb = [(v["n"] + 3.2, v["eps"], v["eps_se"]) for v in hw["B_fits"].values() if v.get("eps") is not None]
        if pb:
            x, y, e = zip(*pb)
            ax.errorbar(x, y, yerr=e, fmt="D", ms=5, lw=0, elinewidth=1, color=INK2, mfc="white", mec=INK2, capsize=2,
                        label="ibm_fez B (patch XEB: biased low)")
        cl = sorted((v["n"], v["Acalp_eps_lumped"]) for v in hw["calibration"]["model_per_size"].values()
                    if v.get("Acalp_eps_lumped") is not None)
        if cl:
            x, y = zip(*cl)
            ax.plot(x, y, "-.", color=SERIES[0], lw=1.0, label="ibm_fez calibration model, process e (A circuits)")
    ax.axhline(e36["eps_lumped"], color=SERIES[3], lw=1.5, label=f"experiment 36, ibm_fez chain: {e36['eps_lumped']:.2e}")
    ax.set_xlabel("qubits n")
    ax.set_ylabel("error per CZ, 1q gates lumped in")
    ax.set_title("Per-cycle error normalised per CZ vs n: ibm_fez (2026-10-08) vs fake:fez twin" if hw else
                 "Per-cycle error normalised per CZ vs n (fake:fez Pauli twin)", fontsize=9, color=INK)
    if hw:
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    else:
        ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"eps_vs_n{suffix}.png", dpi=150)
    plt.close(fig)


def heavy_hex_layout(G: nx.Graph) -> dict:
    """Planar coordinates for an IBM-numbered heavy-hex graph read from its edges: rows = maximal runs of edges
    (q, q+1) with >= 6 qubits, stacked in index order; every other qubit (a bridge) sits between the rows of its
    neighbours. Falls back to Kamada-Kawai if the structure is not found."""
    rows, cur = [], []
    for q in sorted(G.nodes):
        if cur and G.has_edge(cur[-1], q) and q == cur[-1] + 1:
            cur.append(q)
        else:
            if len(cur) >= 6:
                rows.append(cur)
            cur = [q]
    if len(cur) >= 6:
        rows.append(cur)
    if len(rows) < 2:
        return nx.kamada_kawai_layout(G)
    pos = {}
    for r, row in enumerate(rows):
        for i, q in enumerate(row):
            pos[q] = (float(i), -2.0 * r)
    for q in G.nodes:
        if q not in pos:
            nb = [pos[w] for w in G.neighbors(q) if w in pos]
            pos[q] = (float(np.mean([p[0] for p in nb])), float(np.mean([p[1] for p in nb]))) if nb else (0.0, 1.0)
    return pos


def fig_qubit_map_device(hw: dict, out: Path, suffix: str, label: str = "A_n80_d04_s0"):
    """Per-qubit P(bit wrong) of the largest device mirror with signal, on the ibm_fez graph of the run."""
    src = hw["per_qubit_map"].get(label)
    if not src:
        return
    g = hw["device_graph"]
    G = nx.Graph()
    G.add_nodes_from(range(g["n_device"]))
    G.add_edges_from(map(tuple, g["edges"]))
    full = nx.Graph(G)
    full.add_edges_from(map(tuple, g["dropped_edges"]))
    pos = heavy_hex_layout(full)
    region, succ = src["qubits"], 1 - np.array(src["success"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GRID, width=1.0)
    if g["dropped_edges"]:
        nx.draw_networkx_edges(full, pos, edgelist=list(map(tuple, g["dropped_edges"])), ax=ax, edge_color="#e34948",
                               width=1.0, style="dashed")
    others = [q for q in G.nodes if q not in set(region)]
    nx.draw_networkx_nodes(G, pos, nodelist=others, ax=ax, node_color="#f2f1ed", edgecolors=GRID, node_size=40)
    small = set((hw["per_qubit_map"].get("A_n20_d04_s0") or {}).get("qubits") or [])
    sc = nx.draw_networkx_nodes(G, pos, nodelist=list(region), ax=ax, node_color=succ, cmap="Blues", vmin=0,
                                vmax=max(0.05, float(np.max(succ))), node_size=70,
                                edgecolors=[INK if q in small else INK2 for q in region],
                                linewidths=[1.4 if q in small else 0.4 for q in region])
    for q, e in zip(region, succ):
        if e > 0.12:
            ax.annotate(str(q), pos[q], textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6, color=INK)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035)
    cb.set_label("P(bit wrong)", color=INK)
    ax.set_title(f"ibm_fez, {label} ({len(region)} qubits, {src['cycles']} cycles): per-qubit P(bit wrong)\n"
                 "thick ring = n20 region (24 qubits), labels = P > 0.12, grey = outside the region, red dashed = dropped coupler",
                 fontsize=8, color=INK)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"qubit_map{suffix}.png", dpi=150)
    plt.close(fig)


def fig_qubit_map(res: dict, chip, out: Path, suffix: str, backend=None):
    M = res["metrics"]
    tw = M["predictions"]["clifford_twin"]["per_circuit"]
    reh = ((M.get("rehearsal") or {}).get("analysis") or {}).get("A") or {}
    src = None
    for s in reversed(SIZE_ORDER):
        for d in (4, 8):
            lab = f"A_{s}_d{d:02d}_s0"
            if lab in reh:
                src = ("rehearsal", lab, reh[lab])
                break
            if f"T_{s}_d{d:02d}_s0" in tw:
                src = ("Clifford twin", f"T_{s}_d{d:02d}_s0", tw[f"T_{s}_d{d:02d}_s0"])
                break
        if src:
            break
    if not src:
        return
    lab = src[1]
    G = nx.Graph()
    G.add_nodes_from(range(chip.n_device))
    G.add_edges_from(chip.colour.keys())
    full = nx.Graph(G)
    full.add_edges_from((a, b) for a, b, _ in chip.dropped_edges)
    pos = heavy_hex_layout(full)
    tag = lab.split("_")[1]
    region = chip.region(len(chip.patches)) if tag == "chip" else chip.region_for_size(int(tag[1:]))[0]
    succ = np.array(src[2]["per_qubit_success"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GRID, width=1.0)
    dropped = [(a, b) for a, b, _ in chip.dropped_edges]
    if dropped:
        nx.draw_networkx_edges(full, pos, edgelist=dropped, ax=ax, edge_color="#e34948", width=1.0, style="dashed")
    others = [q for q in G.nodes if q not in set(region)]
    nx.draw_networkx_nodes(G, pos, nodelist=others, ax=ax, node_color="#f2f1ed", edgecolors=GRID, node_size=40)
    sc = nx.draw_networkx_nodes(G, pos, nodelist=list(region), ax=ax, node_color=1 - succ, cmap="Blues", vmin=0,
                                vmax=max(0.05, float(np.max(1 - succ))), node_size=70, edgecolors=INK2, linewidths=0.4)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035)
    cb.set_label("P(bit wrong)", color=INK)
    ax.set_title(f"A per-qubit error map, {lab} ({src[0]}, {len(region)} qubits, {src[2]['cycles']} cycles); "
                 "grey = outside the region, red dashed = dropped coupler", fontsize=8, color=INK)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"qubit_map{suffix}.png", dpi=150)
    plt.close(fig)


def fig_c_marginals(res: dict, out: Path, suffix: str, hw: dict | None = None):
    M = res["metrics"]
    reh = ((M.get("rehearsal") or {}).get("analysis") or {}).get("C") or {}
    labs = [k for k in reh if "_k8_" in k]
    if not labs:
        return
    panels = [("rehearsal (fake:fez Pauli twin, 400 shots)", {k: {"z_exact": reh[k].get("z_exact"), "z_device": reh[k].get("z_device"),
                                                                 "lambda_det": reh[k]["metrics"]["lambda_det"], "n": reh[k]["n"]}
                                                              for k in labs})]
    if hw and hw.get("C_marginals"):
        panels.append(("ibm_fez (4 000 shots)", hw["C_marginals"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
    for ax, (name, P) in zip(axes[0], panels):
        for lab in sorted(P, key=lambda k: -SIZE_ORDER.index(k.split("_")[1]))[-3:]:
            r = P[lab]
            z = np.array(r.get("z_exact") or [])
            zd = np.array(r.get("z_device") or [])
            if not len(z):
                continue
            ax.plot(z, zd, "o", ms=4, alpha=0.7, color=_col(lab.split("_")[1]), mec="white", mew=0.5,
                    label=f"{lab}, n = {r['n']} (λ_det {r['lambda_det']:.2f})")
        ax.plot([-1, 1], [-1, 1], color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("exact ⟨Z_q⟩ (Pauli propagation)")
        ax.set_ylabel("measured ⟨Z_q⟩")
        ax.set_title(f"C Clifford core + 8 T: single-qubit marginals, {name}", fontsize=8, color=INK)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"c_marginals{suffix}.png", dpi=150)
    plt.close(fig)


def make_figures(res: dict, chip, out: Path, suffix: str = "", hw: dict | None = None):
    """hw = results/hardware_analysis.json (verifiable_rcs.hardware.summarise): device points are overlaid and the
    qubit map shows the device run instead of the twin."""
    for f in (fig_decay, fig_eps, fig_c_marginals):
        try:
            f(res, out, suffix, hw=hw)
        except Exception as e:
            print(f"[exp46] figure {f.__name__} failed: {e!r}")
    try:
        if hw:
            fig_qubit_map_device(hw, out, suffix)
        else:
            fig_qubit_map(res, chip, out, suffix)
    except Exception as e:
        print(f"[exp46] figure fig_qubit_map failed: {e!r}")
