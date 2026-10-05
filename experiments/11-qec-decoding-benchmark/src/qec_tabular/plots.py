"""Figures for the QEC-tabular-ML benchmark. All three required by the experiment contract:
(1) LER vs p (threshold-style, lines per decoder / markers per distance),
(2) learning curve (LER vs N_train for gradient boosting),
(3) decode-time-per-sample and train-time bar charts.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DECODER_ORDER = ["mwpm", "majority", "parity", "logreg", "knn", "mlp", "hgb", "hybrid_hgb"]
DECODER_LABEL = {
    "mwpm": "MWPM (PyMatching)",
    "majority": "Majority baseline",
    "parity": "Parity of detectors",
    "logreg": "Logistic Regression",
    "knn": "k-NN (k=5)",
    "mlp": "MLP (128,128)",
    "hgb": "Gradient Boosting (HGB)",
    "hybrid_hgb": "Hybrid: HGB + MWPM feature",
}
DECODER_COLOR = {
    "mwpm": "black",
    "majority": "0.6",
    "parity": "0.6",
    "logreg": "tab:blue",
    "knn": "tab:orange",
    "mlp": "tab:green",
    "hgb": "tab:red",
    "hybrid_hgb": "tab:purple",
}
D_MARKER = {3: "o", 5: "s"}
D_LINESTYLE = {3: "-", 5: "--"}


def plot_ler_vs_p(per_combo: dict, path) -> None:
    """LER vs p, one line per decoder, marker/linestyle per code distance (a decoder that
    exploits code structure shows d=5 *below* d=3 at low p — the surface-code threshold
    signature; a decoder with no structural prior does not)."""
    d_values = sorted({v["d"] for v in per_combo.values()})
    p_values = sorted({v["p"] for v in per_combo.values()})
    decoders = [name for name in DECODER_ORDER if any(name in v["decoders"] for v in per_combo.values())]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for name in decoders:
        for d in d_values:
            xs, ys, ylo, yhi = [], [], [], []
            for p in p_values:
                combo = per_combo.get(f"d={d},p={p}")
                if combo is None or name not in combo["decoders"]:
                    continue
                m = combo["decoders"][name]
                n_test = combo["n_test"]
                floor = 0.5 / n_test
                xs.append(p)
                ys.append(max(m["ler"], floor))
                ylo.append(max(m["ler_ci_lo"], floor))
                yhi.append(max(m["ler_ci_hi"], floor))
            if not xs:
                continue
            yerr = np.array([np.array(ys) - np.array(ylo), np.array(yhi) - np.array(ys)])
            yerr = np.clip(yerr, 0, None)
            ax.errorbar(
                xs, ys, yerr=yerr,
                marker=D_MARKER[d], linestyle=D_LINESTYLE[d], color=DECODER_COLOR[name],
                label=f"{DECODER_LABEL[name]}, d={d}", capsize=2, markersize=5, linewidth=1.3,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate (test set)")
    ax.set_title("Logical error rate vs. physical error rate")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(lc: dict, path) -> None:
    """LER vs N_train for gradient boosting at fixed (d, p)."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    n = np.array(lc["n_values"])
    ler = np.array(lc["ler"])
    lo = np.array(lc["ler_ci_lo"])
    hi = np.array(lc["ler_ci_hi"])
    ax.errorbar(n, ler, yerr=[ler - lo, hi - ler], marker="o", color="tab:red", capsize=3, linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("N_train")
    ax.set_ylabel("logical error rate (test set)")
    ax.set_title(f"HGB learning curve, d={lc['d']}, p={lc['p']}")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_time_per_sample(per_combo: dict, path) -> None:
    """Mean decode-time-per-sample and train-time across all (d, p) combos, per decoder."""
    decoders = [name for name in DECODER_ORDER if any(name in v["decoders"] for v in per_combo.values())]
    decode_us = []
    train_s = []
    for name in decoders:
        dt = [v["decoders"][name]["decode_time_per_sample_s"] for v in per_combo.values() if name in v["decoders"]]
        tt = [v["decoders"][name]["train_time_s"] for v in per_combo.values() if name in v["decoders"]]
        decode_us.append(1e6 * float(np.mean(dt)))
        train_s.append(float(np.mean(tt)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = [DECODER_COLOR[n] for n in decoders]
    labels = [DECODER_LABEL[n] for n in decoders]

    ax1.bar(range(len(decoders)), decode_us, color=colors)
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(decoders)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax1.set_ylabel("decode time per sample (µs)")
    ax1.set_title("Inference cost (mean over all d, p)")
    ax1.grid(alpha=0.3, axis="y", which="both")

    ax2.bar(range(len(decoders)), train_s, color=colors)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(decoders)))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("train / build time (s)")
    ax2.set_title("Training cost (mean over all d, p)")
    ax2.grid(alpha=0.3, axis="y", which="both")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
