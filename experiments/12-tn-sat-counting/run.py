"""Tensor-network #SAT for software-product-line feature models. See README.

Counts valid products of feature models by contracting a clause/copy-tensor hypergraph
(quimb + cotengra), measures contraction width, FLOPs and wall-clock against a DPLL
model counter with component caching and against exhaustive enumeration, and computes
feature-inclusion probabilities as tensor-network marginals.
"""
from __future__ import annotations

import math
import platform
import resource
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tn_count.baselines import brute_force_count, dpll_count
from tn_count.common import parse_args, write_results
from tn_count.feature_models import TEXTBOOK_MODELS, random_feature_model
from tn_count.tn import DEFAULT_MAX_WIDTH, count, feature_probabilities, find_path

warnings.filterwarnings("ignore", message="Couldn't import `kahypar`")

BRUTE_MAX_VARS = 22          # 2**22 vectorised rows is the practical enumeration limit


def peak_rss_mb() -> float:
    """Peak resident set size of this process. ru_maxrss is bytes on macOS, KiB on Linux."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if platform.system() == "Darwin" else rss / 1e3


def analyse(name, family, fm, args, dpll_max_vars, max_width):
    """Run TN + classical baselines on one feature model and return one metrics row."""
    cnf = fm.to_cnf()
    path = find_path(cnf, args.opt_time, seed=args.seed)
    row = {
        "model": name, "family": family,
        "n_features": fm.n_features(), "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
        "n_ctc": fm.n_cross_tree_constraints(),
        "ctc_ratio": round(fm.n_cross_tree_constraints() / fm.n_features(), 4),
        "tn_width": path.width, "tn_log10_flops": path.log10_flops,
        "tn_path_method": path.method, "tn_path_s": round(path.search_s, 4),
        "tn_n_tensors": path.n_tensors, "tn_n_indices": path.n_indices,
        "tn_contract_s": None, "log10_count": None, "exact_count": None,
        "dpll_s": None, "dpll_log10_count": None, "dpll_unsat": None,
        "brute_s": None, "brute_count": None,
        "agreement": None, "skipped": False, "skip_reason": None,
    }
    # classical baselines first: they also cover instances the width guard rejects
    if cnf.n_vars <= dpll_max_vars:
        t0 = time.perf_counter()
        d = dpll_count(cnf, max_vars=dpll_max_vars).count
        row["dpll_s"] = round(time.perf_counter() - t0, 5)
        row["dpll_log10_count"] = math.log10(d) if d > 0 else None
        row["dpll_unsat"] = d == 0
    if cnf.n_vars <= BRUTE_MAX_VARS:
        t0 = time.perf_counter()
        b = brute_force_count(cnf, max_free_vars=BRUTE_MAX_VARS)
        row["brute_s"] = round(time.perf_counter() - t0, 5)
        row["brute_count"] = b

    # width guard: 2**width float64 entries must fit in memory, checked BEFORE contracting
    if path.width is not None and path.width > max_width:
        row["skipped"] = True
        row["skip_reason"] = f"estimated contraction width {path.width:g} > {max_width:g}"
        row["peak_rss_mb"] = round(peak_rss_mb(), 1)
        print(f"[skip] {name:26s} nf={row['n_features']:4d} nv={cnf.n_vars:4d} nc={row['n_clauses']:4d} "
              f"ctc={row['ctc_ratio']:.3f} {row['skip_reason']}  (DPLL: {row['dpll_s']}s)", flush=True)
        return row, cnf, path, None

    res = count(cnf, path)
    row["tn_contract_s"] = round(res.contract_s, 5)
    row["log10_count"] = None if res.is_unsat else res.log10_count
    row["exact_count"] = None if res.count_int is None else str(res.count_int)

    # agreement: exact match of log10(count) against every baseline that ran
    refs, unsat_refs = [], []
    if row["dpll_s"] is not None:
        (unsat_refs if row["dpll_unsat"] else refs).append(row["dpll_log10_count"])
    if row["brute_s"] is not None:
        (unsat_refs if row["brute_count"] == 0 else refs).append(math.log10(row["brute_count"]))
    if refs or unsat_refs:
        row["agreement"] = (all(abs(r - res.log10_count) < 1e-9 * max(1.0, abs(r)) for r in refs)
                            if not res.is_unsat else not refs) and (res.is_unsat or not unsat_refs)
    row["peak_rss_mb"] = round(peak_rss_mb(), 1)
    print(f"{name:32s} nf={row['n_features']:4d} nv={cnf.n_vars:4d} nc={row['n_clauses']:4d} "
          f"ctc={row['ctc_ratio']:.3f} w={path.width:g} log10flops={path.log10_flops:.2f} "
          f"path={row['tn_path_s']:.2f}s contract={row['tn_contract_s']:.4f}s "
          f"log10count={'UNSAT' if res.is_unsat else format(res.log10_count, '.4f')} agree={row['agreement']}", flush=True)
    return row, cnf, path, res


def fig_time_vs_features(rows, out: Path):
    """(a) wall-clock vs number of features for TN, DPLL and brute force. Only the
    size-scaling family and the textbook models are plotted (the CTC sweeps all sit at
    one model size and would pile up on a single abscissa)."""
    pts = [r for r in rows if r["family"] in ("textbook", "scaling")
           and not r["skipped"] and r["tn_contract_s"] is not None]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    def series(key_fn, label, marker, ls, color):
        by_n: dict[int, list[float]] = {}
        for r in pts:
            y = key_fn(r)
            if y is not None and y > 0:
                by_n.setdefault(r["n_features"], []).append(y)
        if not by_n:
            return
        ns = sorted(by_n)
        for n in ns:
            ax.plot([n] * len(by_n[n]), by_n[n], marker=marker, ls="none", ms=4, alpha=.45, color=color)
        ax.plot(ns, [sorted(by_n[n])[len(by_n[n]) // 2] for n in ns],
                marker=marker, ls=ls, ms=6, lw=1.3, color=color, label=label)

    series(lambda r: r["tn_path_s"] + r["tn_contract_s"], "TN total (path search + contraction)", "o", "-", "tab:blue")
    series(lambda r: r["tn_path_s"], "TN path search (cotengra, time-capped)", "^", "--", "tab:orange")
    series(lambda r: r["tn_contract_s"], "TN contraction only", "s", "-", "tab:green")
    series(lambda r: r["dpll_s"], "DPLL #SAT (component caching)", "d", "-.", "tab:red")
    series(lambda r: r["brute_s"], "brute force (2^n enumeration)", "v", ":", "tab:purple")
    ax.set_yscale("log")
    ax.set_xlabel("number of features")
    ax.set_ylabel("wall-clock (s)")
    ax.set_title("Exact #SAT on feature models: cost vs model size (median of 3 seeds)")
    ax.grid(alpha=.3); ax.legend(fontsize=7, loc="center right")
    fig.tight_layout(); fig.savefig(out / "time_vs_features.png", dpi=150); plt.close(fig)


def fig_width_flops_vs_ctc(rows, out: Path, n_features: int):
    """(b) contraction width and log10 FLOPs vs cross-tree-constraint ratio. One line per
    seed: the three seeds share nothing but the generator, and the tree backbone (not the
    CTC ratio) sets the base width, so only the within-seed trend is meaningful."""
    sweep = [r for r in rows if r["family"] == "ctc_sweep"]
    ratios = sorted({r["ctc_target"] for r in sweep})
    seeds = sorted({r["seed"] for r in sweep})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, key, ylab in ((axes[0], "tn_width", "contraction width  log2(max intermediate size)"),
                          (axes[1], "tn_log10_flops", "log10 contraction FLOPs")):
        for seed in seeds:
            ys = [next((r[key] for r in sweep if r["ctc_target"] == x and r["seed"] == seed), None) for x in ratios]
            ax.plot(ratios, ys, marker="o", ms=5, lw=1.1, alpha=.75, label=f"seed {seed}")
        means = [sum(r[key] for r in sweep if r["ctc_target"] == x) / max(1, sum(1 for r in sweep if r["ctc_target"] == x))
                 for x in ratios]
        ax.plot(ratios, means, "k--", lw=1.6, label="mean")
        ax.set_xlabel("cross-tree-constraint ratio  (#CTC / #features)")
        ax.set_ylabel(ylab); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.suptitle(f"Contraction hardness vs cross-tree coupling ({n_features} features, 3 seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "width_flops_vs_ctc.png", dpi=150); plt.close(fig)


def fig_width_vs_ctc_extended(rows, out: Path, n_features: int, max_width: float):
    """(d) how far the cross-tree-constraint ratio has to be pushed before contraction
    stops being cheap: width and log10 FLOPs over the full sweep, skipped points marked."""
    sweep = [r for r in rows if r["family"] in ("ctc_sweep", "ctc_extended") and r["tn_width"] is not None]
    if not sweep:
        return
    ratios = sorted({r["ctc_target"] for r in sweep})
    seeds = sorted({r["seed"] for r in sweep})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, key, ylab in ((axes[0], "tn_width", "contraction width  log2(max intermediate size)"),
                          (axes[1], "tn_log10_flops", "log10 contraction FLOPs")):
        for seed in seeds:
            xs = [x for x in ratios if any(r["ctc_target"] == x and r["seed"] == seed for r in sweep)]
            ys = [next(r[key] for r in sweep if r["ctc_target"] == x and r["seed"] == seed) for x in xs]
            ax.plot(xs, ys, marker="o", ms=4, lw=1.1, alpha=.75, label=f"seed {seed}")
        sk = [(r["ctc_target"], r[key]) for r in sweep if r["skipped"]]
        if sk:
            ax.plot([x for x, _ in sk], [y for _, y in sk], "X", ms=10, color="tab:red", ls="none",
                    label="skipped by width guard")
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xlabel("cross-tree-constraint ratio  (#CTC / #features)")
        ax.set_ylabel(ylab); ax.grid(alpha=.3); ax.legend(fontsize=7)
    axes[0].axhline(max_width, color="tab:red", ls=":", lw=1)
    axes[0].text(0.35, max_width + 0.8, f"width guard = {max_width:g}", fontsize=7, color="tab:red")
    fig.suptitle(f"Where the tensor network stops being cheap ({n_features} features, CTC ratio 0 to 3.2)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "width_flops_vs_ctc_extended.png", dpi=150); plt.close(fig)


def fig_feature_probabilities(probs: dict[str, float], out: Path, title: str):
    """(c) feature-inclusion probabilities of the mobile-phone model."""
    names = list(probs)
    vals = [probs[n] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(range(len(names)), vals, color=["tab:green" if v == 1.0 else "tab:blue" for v in vals])
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("P(feature in a random valid product)", fontsize=9)
    ax.set_ylim(0, 1.12); ax.grid(alpha=.3, axis="y")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="tab:green"), plt.Rectangle((0, 0), 1, 1, color="tab:blue")],
              labels=["core feature (in every product)", "variable feature"], fontsize=7, loc="upper right")
    ax.set_title(title, fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "feature_probabilities.png", dpi=150); plt.close(fig)


def main():
    args = parse_args("Tensor-network #SAT for feature models", lambda p: (
        p.add_argument("--max-width", type=float, default=DEFAULT_MAX_WIDTH,
                       help="refuse to contract above this log2 intermediate size"),
        p.add_argument("--dpll-max-vars", type=int, default=50,
                       help="skip the DPLL baseline above this many variables"),
        p.add_argument("--ctc-extended", type=str, default="0.4,0.8,1.6,3.2",
                       help="comma-separated extra cross-tree-constraint ratios probing the hard regime")))
    t0 = time.perf_counter()

    ctc_extended = [float(x) for x in args.ctc_extended.split(",") if x.strip()]
    if args.quick:
        sizes, seeds, ctc_seeds = [30], [0, 1], [0]
        ctc_extended = ctc_extended[-1:]
        args.opt_time = min(args.opt_time, 1.0)
    else:
        sizes, seeds, ctc_seeds = [20, 30, 50, 80, 120], [0, 1, 2], [0, 1, 2]
    scaling_ctc = 0.075                         # 7.5 %: the middle of the 5-10 % band
    ctc_ratios = [0.0, 0.05, 0.10, 0.20]
    ctc_n_features = 50

    rows = []
    # (1) textbook models
    mobile_probs = {}
    for name, factory in TEXTBOOK_MODELS.items():
        row, cnf, path, res = analyse(name, "textbook", factory(), args, args.dpll_max_vars, args.max_width)
        rows.append(row)
        if name == "mobile_phone" and res is not None:
            mobile_probs = feature_probabilities(cnf, path, res)
            row["feature_probabilities"] = {k: round(v, 6) for k, v in mobile_probs.items()}

    # (2) random feature models, scaling in the number of features
    for n in sizes:
        for seed in seeds:
            fm = random_feature_model(n, scaling_ctc, seed)
            row, *_ = analyse(f"random_n{n}_seed{seed}", "scaling", fm, args, args.dpll_max_vars, args.max_width)
            row["seed"] = seed
            rows.append(row)

    # (3) cross-tree-constraint sweep at fixed size
    for ratio in ctc_ratios:
        for seed in ctc_seeds:
            fm = random_feature_model(ctc_n_features, ratio, 100 + seed)
            row, *_ = analyse(f"ctc{ratio:g}_seed{seed}", "ctc_sweep", fm, args, args.dpll_max_vars, args.max_width)
            row["seed"], row["ctc_target"] = seed, ratio
            rows.append(row)

    # (4) extended sweep: push the cross-tree coupling until the contraction stops being free
    for ratio in ctc_extended:
        for seed in ctc_seeds:
            fm = random_feature_model(ctc_n_features, ratio, 100 + seed)
            row, *_ = analyse(f"ctcx{ratio:g}_seed{seed}", "ctc_extended", fm, args, args.dpll_max_vars, args.max_width)
            row["seed"], row["ctc_target"] = seed, ratio
            rows.append(row)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig_time_vs_features(rows, out)
    fig_width_flops_vs_ctc(rows, out, ctc_n_features)
    fig_width_vs_ctc_extended(rows, out, ctc_n_features, args.max_width)
    fig_feature_probabilities(mobile_probs, out, "Mobile-phone feature model: inclusion probability per feature")

    done = [r for r in rows if not r["skipped"]]
    checked = [r for r in done if r["agreement"] is not None]
    summary = {
        "n_models": len(rows),
        "n_skipped": sum(r["skipped"] for r in rows),
        "n_agreement_checked": len(checked),
        "n_agreement_ok": sum(bool(r["agreement"]) for r in checked),
        "max_tn_width": max((r["tn_width"] for r in done if r["tn_width"] is not None), default=None),
        "max_tn_log10_flops": max((r["tn_log10_flops"] for r in done if r["tn_log10_flops"] is not None), default=None),
        "total_tn_path_s": round(sum(r["tn_path_s"] for r in done), 2),
        "total_tn_contract_s": round(sum(r["tn_contract_s"] for r in done if r["tn_contract_s"]), 4),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "skipped_models": [{"model": r["model"], "tn_width": r["tn_width"], "reason": r["skip_reason"]}
                           for r in rows if r["skipped"]],
        "mobile_phone_feature_probabilities": {k: round(v, 6) for k, v in mobile_probs.items()},
    }
    write_results(args.out, {
        "sizes": sizes, "seeds": seeds, "scaling_ctc_ratio": scaling_ctc,
        "ctc_ratios": ctc_ratios, "ctc_extended_ratios": ctc_extended,
        "ctc_n_features": ctc_n_features, "ctc_seeds": ctc_seeds,
        "opt_time_budget_s": args.opt_time, "max_width": args.max_width,
        "dpll_max_vars": args.dpll_max_vars, "brute_max_vars": BRUTE_MAX_VARS,
        "quick": bool(args.quick),
    }, summary, args.seed, t0, extra={"instances": rows})
    print(f"agreement {summary['n_agreement_ok']}/{summary['n_agreement_checked']}, "
          f"skipped {summary['n_skipped']}, peak RSS {summary['peak_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
