"""MPO (tensor-train) compression of MLP weight matrices vs SVD / pruning / quantisation.

Quantum-inspired, classical only: no qubits, no circuits, no qcore backend.  See README.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from mpo_compress.common import parse_args, write_results
from mpo_compress.mlp import MLP, SMALL_DIMS, WIDE_DIMS, accuracy, load_data, train
from mpo_compress.compress import METHODS, compress_net, layer_report

CHI_CURVE_FULL = (2, 4, 8, 16, 32, 64)
CHI_ABLATE_FULL = (2, 4, 8, 16, 32)
CHI_QUICK = (4, 16)
FACTORED = ("mpo", "svd", "prune", "random_mpo")
HEAL_METHODS = ("mpo", "svd", "prune")


def ci95(vals):
    """Mean and half-width of a 95 % t-interval over seeds."""
    from scipy import stats
    a = np.asarray(vals, dtype=float)
    if a.size < 2:
        return float(a.mean()), 0.0
    h = float(stats.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))
    return float(a.mean()), h


def agg(rows, key):
    m, h = ci95([r[key] for r in rows])
    return {f"{key}_mean": m, f"{key}_ci95": h}


def main():
    args = parse_args("MPO weight compression", lambda p: (
        p.add_argument("--epochs", type=int, default=30),
        p.add_argument("--heal-epochs", type=int, default=5),
        p.add_argument("--seeds", type=int, default=0, help="override number of training seeds")))
    t0 = time.perf_counter()

    if args.quick:
        seeds, epochs, heal_ep = 2, 15, 3
        chi_curve, chi_abl = CHI_QUICK, CHI_QUICK
        models = {"small": SMALL_DIMS}
        main_model = "small"
    else:
        seeds, epochs, heal_ep = 5, args.epochs, args.heal_epochs
        chi_curve, chi_abl = CHI_CURVE_FULL, CHI_ABLATE_FULL
        models = {"small": SMALL_DIMS, "wide": WIDE_DIMS}
        main_model = "wide"
    if args.seeds:
        seeds = args.seeds
    seed_list = [args.seed + s for s in range(seeds)]

    per_seed = []
    for s in seed_list:
        rng = np.random.default_rng(1000 + s)
        Xtr, ytr, Xte, yte = load_data(seed=s)
        rec = {"seed": s, "baseline": {}, "curve": {}, "ablation": {}}
        nets = {}
        for name, dims in models.items():
            net = MLP(dims, seed=s)
            tt = time.perf_counter()
            train(net, Xtr, ytr, epochs=epochs, lr=1e-3, seed=s)
            acc = accuracy(net, Xte, yte)
            nets[name] = net
            rec["baseline"][name] = {"acc": acc, "train_s": time.perf_counter() - tt,
                                     "params": net.n_weight_params(), "flops": net.flops(1),
                                     "dims": list(dims)}
            print(f"[seed {s}] {name} MLP {dims} test acc {acc:.4f} "
                  f"({rec['baseline'][name]['train_s']:.1f}s)", flush=True)

        # ---- (1) method comparison at matched parameter budget, all weight layers --------
        net = nets[main_model]
        base_acc = rec["baseline"][main_model]["acc"]
        for meth in METHODS:
            chis = chi_curve if meth in FACTORED else (chi_curve[0],)
            rec["curve"][meth] = {}
            for chi in chis:
                c, rep = compress_net(net, meth, chi, rng=rng)
                tot = layer_report(c, rep)
                a0 = accuracy(c, Xte, yte)
                entry = {"acc": a0, "acc_drop": base_acc - a0, **tot,
                         "flops_ratio": tot["flops"] / tot["flops_dense"], "layers": rep}
                if meth in HEAL_METHODS:
                    th = time.perf_counter()
                    train(c, Xtr, ytr, epochs=heal_ep, lr=5e-4, seed=s)
                    entry["acc_healed"] = accuracy(c, Xte, yte)
                    entry["heal_s"] = time.perf_counter() - th
                else:
                    entry["acc_healed"] = a0
                    entry["heal_s"] = 0.0
                rec["curve"][meth][chi] = entry
                print(f"[seed {s}] {meth:10s} chi={chi:3d} ratio={tot['ratio']:.4f} "
                      f"acc={a0:.4f} healed={entry['acc_healed']:.4f} "
                      f"err={tot['max_rel_fro_err']:.3f}", flush=True)

        # ---- (2) per-layer ablation: MPO on one layer at a time -------------------------
        for name, net_m in nets.items():
            b = rec["baseline"][name]["acc"]
            rec["ablation"][name] = {}
            for li in range(len(net_m.layers)):
                rec["ablation"][name][li] = {}
                for chi in chi_abl:
                    c, rep = compress_net(net_m, "mpo", chi, layers=[li], rng=rng)
                    a = accuracy(c, Xte, yte)
                    r = rep[li]
                    rec["ablation"][name][li][chi] = {
                        "acc": a, "acc_drop": b - a, "layer_ratio": r["ratio"],
                        "model_ratio": layer_report(c, rep)["ratio"],
                        "rel_fro_err": r["rel_fro_err"], "params": r["params"],
                        "bond_dims": r["bond_dims"], "shape": r["shape"]}
                print(f"[seed {s}] ablate {name} L{li+1} " +
                      " ".join(f"chi{c_}:{rec['ablation'][name][li][c_]['acc']:.3f}" for c_ in chi_abl),
                      flush=True)
        per_seed.append(rec)

    # ---------------------------------------------------------------- aggregation -------
    metrics = {"n_seeds": len(seed_list), "main_model": main_model, "baseline": {}, "curve": {}, "ablation": {}}
    for name in models:
        rows = [r["baseline"][name] for r in per_seed]
        metrics["baseline"][name] = {**agg(rows, "acc"), "params": rows[0]["params"],
                                     "flops": rows[0]["flops"], "dims": rows[0]["dims"],
                                     "train_s_mean": float(np.mean([r["train_s"] for r in rows]))}
    for meth in METHODS:
        metrics["curve"][meth] = {}
        for chi in per_seed[0]["curve"][meth]:
            rows = [r["curve"][meth][chi] for r in per_seed]
            metrics["curve"][meth][str(chi)] = {
                **agg(rows, "acc"), **agg(rows, "acc_healed"), **agg(rows, "acc_drop"),
                "ratio": float(np.mean([r["ratio"] for r in rows])),
                "bit_ratio": float(np.mean([r["bit_ratio"] for r in rows])),
                "flops_ratio": float(np.mean([r["flops_ratio"] for r in rows])),
                "max_rel_fro_err": float(np.mean([r["max_rel_fro_err"] for r in rows])),
                "compress_s": float(np.mean([r["compress_s"] for r in rows])),
                "heal_s": float(np.mean([r["heal_s"] for r in rows])),
                "params": int(np.mean([r["params"] for r in rows])),
            }
    for name in models:
        metrics["ablation"][name] = {}
        for li in per_seed[0]["ablation"][name]:
            metrics["ablation"][name][str(li)] = {}
            for chi in per_seed[0]["ablation"][name][li]:
                rows = [r["ablation"][name][li][chi] for r in per_seed]
                metrics["ablation"][name][str(li)][str(chi)] = {
                    **agg(rows, "acc"), **agg(rows, "acc_drop"),
                    "layer_ratio": float(np.mean([r["layer_ratio"] for r in rows])),
                    "model_ratio": float(np.mean([r["model_ratio"] for r in rows])),
                    "rel_fro_err": float(np.mean([r["rel_fro_err"] for r in rows])),
                    "params": int(rows[0]["params"]), "shape": rows[0]["shape"],
                    "bond_dims": rows[0]["bond_dims"]}

    make_figures(args.out, metrics, models, main_model, chi_curve, chi_abl)

    write_results(args.out,
                  {"models": {k: list(v) for k, v in models.items()}, "main_model": main_model,
                   "seeds": seed_list, "epochs": epochs, "heal_epochs": heal_ep,
                   "chi_curve": list(chi_curve), "chi_ablate": list(chi_abl),
                   "dataset": "sklearn load_digits (1797 x 8x8, 10 classes), 75/25 stratified split",
                   "optimiser": "Adam lr=1e-3 (heal 5e-4), batch 64, wd 1e-4", "quick": args.quick},
                  metrics, backend="none (classical tensor network)", seed=args.seed, t0=t0,
                  extra={"per_seed": per_seed})


# --------------------------------------------------------------------------------------
def make_figures(out, metrics, models, main_model, chi_curve, chi_abl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(out).mkdir(parents=True, exist_ok=True)
    base = metrics["baseline"][main_model]["acc_mean"]

    style = {"mpo": ("o", "-", "tab:blue"), "svd": ("s", "--", "tab:orange"),
             "prune": ("^", "-.", "tab:green"), "random_mpo": ("x", ":", "tab:gray"),
             "int8": ("D", "", "tab:red"), "int4": ("v", "", "tab:purple")}

    # (1) accuracy vs compression ratio
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, key, ttl in ((axes[0], "acc_mean", "no fine-tuning"), (axes[1], "acc_healed_mean", "after healing")):
        for meth, (mk, ls, col) in style.items():
            d = metrics["curve"][meth]
            xs = [d[str(c)]["ratio"] for c in sorted(map(int, d))]
            ys = [d[str(c)][key] for c in sorted(map(int, d))]
            es = [d[str(c)][key.replace("_mean", "_ci95")] for c in sorted(map(int, d))]
            if len(xs) == 1:
                ax.errorbar(xs, ys, yerr=es, marker=mk, color=col, ls="none", ms=8, capsize=3, label=meth)
            else:
                ax.errorbar(xs, ys, yerr=es, marker=mk, ls=ls, color=col, capsize=3, label=meth)
        ax.axhline(base, color="k", ls="--", lw=1, label="uncompressed")
        ax.set_xscale("log")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("compression ratio  params_compressed / params_dense")
        ax.set_title(f"{main_model} MLP, all weight layers - {ttl}", fontsize=10)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/accuracy_vs_compression.png", dpi=150)
    plt.close(fig)

    # (2) per-layer ablation heatmap
    abl = metrics["ablation"][main_model]
    dims = metrics["baseline"][main_model]["dims"]
    lis = sorted(map(int, abl))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    M = np.array([[abl[str(li)][str(c)]["acc_drop_mean"] for c in chi_abl] for li in lis])
    im = ax.imshow(M, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=max(1e-6, float(M.max())))
    ax.set_xticks(range(len(chi_abl)), [str(c) for c in chi_abl])
    ax.set_yticks(range(len(lis)), [f"L{li+1}  {dims[li]}x{dims[li+1]}" for li in lis])
    ax.set_xlabel("bond dimension chi")
    ax.set_title(f"accuracy drop, MPO on one layer only ({main_model} MLP)", fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="test-accuracy drop")
    fig.tight_layout()
    fig.savefig(f"{out}/ablation_heatmap.png", dpi=150)
    plt.close(fig)

    # (3) healing: before vs after
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for meth in ("mpo", "svd", "prune"):
        d = metrics["curve"][meth]
        cs = sorted(map(int, d))
        mk, ls, col = style[meth]
        ax.errorbar(cs, [d[str(c)]["acc_mean"] for c in cs], yerr=[d[str(c)]["acc_ci95"] for c in cs],
                    marker=mk, ls=":", color=col, capsize=3, alpha=.55, label=f"{meth} before")
        ax.errorbar(cs, [d[str(c)]["acc_healed_mean"] for c in cs], yerr=[d[str(c)]["acc_healed_ci95"] for c in cs],
                    marker=mk, ls="-", color=col, capsize=3, label=f"{meth} healed")
    ax.axhline(base, color="k", ls="--", lw=1, label="uncompressed")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(chi_curve), [str(c) for c in chi_curve])
    ax.set_xlabel("bond dimension chi (all layers compressed)")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"effect of healing ({main_model} MLP)", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{out}/healing_vs_chi.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
