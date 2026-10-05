"""Szegedy quantum-walk PageRank on real graphs. See README.md.

Everything here is a classical simulation of the walk (numpy / scipy.sparse); no circuit
is executed and no gate decomposition is performed.  A qcore backend is resolved only so
that the run record names the environment, per the experiment contract.
"""
from __future__ import annotations

import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import kendalltau

from qcore import get_backend

from qpagerank.classical import pagerank_power
from qpagerank.common import parse_args, write_results
from qpagerank.graphs import adjacency, graph_zoo, remove_edge_fraction
from qpagerank.metrics import compare, convergence, corr, loglog_slope, topk
from qpagerank.szegedy import (ALPHA, DENSE_MAX_N, DenseWalk, SparseWalk, dense_google_matrix,
                               explicit_walk_operator, n_dangling, run_walk, sparse_transition)

CHECKPOINTS = (10, 20, 50, 100, 200, 300, 500, 750, 1000)
STAB_MAX_N = 200          # rank-stability trials only below this size (10 walks each)
STAB_FRAC = 0.05
STAB_TRIALS = 10


def _agg(values, fn):
    """Aggregate, skipping undefined (None) entries."""
    v = [x for x in values if x is not None]
    return float(fn(v)) if v else None


def _fmt(x, spec=":+.3f"):
    return ("n/a" if x is None else format(x, spec.lstrip(":")))


def _walks(A, T, dense: bool):
    """Run the walk variants available for this graph size."""
    out = {}
    if dense:
        out["dense_a085"] = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, ALPHA, "uniform")),
                                     T, CHECKPOINTS)
        out["dense_a1"] = run_walk(DenseWalk.from_matrix(dense_google_matrix(A, 1.0, "selfloop")), T)
    out["sparse_a1"] = run_walk(SparseWalk.from_matrix(sparse_transition(A, "selfloop")), T, CHECKPOINTS)
    return out


def _stability(g, nodes, T, rng, dense: bool, pr_ref, iq_ref):
    """Kendall tau of each ranking against itself after 5 % random edge removal."""
    tc, tq = [], []
    for _ in range(STAB_TRIALS):
        h = remove_edge_fraction(g, STAB_FRAC, rng)
        Ah = adjacency(h, nodes)
        tc.append(corr(kendalltau, pr_ref, pagerank_power(Ah, ALPHA)["pr"]))
        if dense:
            q = run_walk(DenseWalk.from_matrix(dense_google_matrix(Ah, ALPHA, "uniform")), T)["mean"]
        else:
            q = run_walk(SparseWalk.from_matrix(sparse_transition(Ah, "selfloop")), T)["mean"]
        tq.append(corr(kendalltau, iq_ref, q))
    return {"trials": STAB_TRIALS, "edge_removal_frac": STAB_FRAC, "T": T,
            "kendall_classical_mean": _agg(tc, np.mean), "kendall_classical_std": _agg(tc, np.std),
            "kendall_quantum_mean": _agg(tq, np.mean), "kendall_quantum_std": _agg(tq, np.std),
            "kendall_classical": tc, "kendall_quantum": tq}


def analyse(name, g, kind, T, seed, verbose=True) -> dict:
    nodes = list(g.nodes())
    A = adjacency(g, nodes)
    N = len(nodes)
    dense = N <= DENSE_MAX_N
    row = {"graph": name, "kind": kind, "n": N, "edges": int(g.number_of_edges()),
           "directed": bool(g.is_directed()), "n_dangling": n_dangling(A), "T": T,
           "regime": "dense" if dense else "sparse"}

    cl = pagerank_power(A, ALPHA, "uniform")
    cl1 = pagerank_power(A, 1.0, "selfloop")          # lazy chain, same stationary law
    row["classical_time_s"] = cl["time_s"]
    row["classical_iters"] = cl["iters"]

    w = _walks(A, T, dense)
    if dense:
        primary, primary_alpha = w["dense_a085"], ALPHA
        ref_classical = cl["pr"]
        row["teleportation"] = {
            "kendall_q085_vs_q1": corr(kendalltau, w["dense_a085"]["mean"], w["dense_a1"]["mean"]),
            "l1_q085_vs_q1": float(np.abs(w["dense_a085"]["mean"] - w["dense_a1"]["mean"]).sum()),
            "top10_overlap_q085_vs_q1": len(set(topk(w["dense_a085"]["mean"], 10))
                                            & set(topk(w["dense_a1"]["mean"], 10))) / min(10, N),
            "sparse_vs_dense_a1_max_abs_diff": float(np.abs(w["sparse_a1"]["mean"] - w["dense_a1"]["mean"]).max()),
            "kendall_classical_a085_vs_a1": corr(kendalltau, cl["pr"], cl1["pr"]),
            "alpha1_vs_classical_alpha1": compare(cl1["pr"], w["dense_a1"]["mean"], k=10),
        }
    else:
        primary, primary_alpha = w["sparse_a1"], 1.0
        ref_classical = cl1["pr"]                      # like-for-like: alpha = 1 both sides
    iq, iq_std = primary["mean"], primary["std"]

    row["quantum_alpha"] = primary_alpha
    row["iq_sum"] = float(iq.sum())
    row["iq_std_mean"] = float(iq_std.mean())
    row["iq_std_max"] = float(iq_std.max())
    row["iq_std_over_mean_median"] = float(np.median(iq_std / np.maximum(iq, 1e-300)))
    row["vs_classical"] = compare(ref_classical, iq, k=10)
    row["vs_classical_a085"] = compare(cl["pr"], iq, k=10)
    row["convergence"] = convergence(primary["checkpoints"], iq)
    row["walk_time_s"] = {k: v["time_s"] for k, v in w.items()}
    row["steps_per_s"] = {k: v["steps_per_s"] for k, v in w.items()}
    row["top10_classical"] = [str(nodes[i]) for i in topk(ref_classical, 10)]
    row["top10_quantum"] = [str(nodes[i]) for i in topk(iq, 10)]
    if N <= 100:
        row["pagerank_classical"] = [float(v) for v in ref_classical]
        row["pagerank_quantum"] = [float(v) for v in iq]
        row["pagerank_quantum_std"] = [float(v) for v in iq_std]
        row["nodes"] = [str(v) for v in nodes]

    if N <= STAB_MAX_N:
        rng = np.random.default_rng(seed + 1000)
        row["stability"] = _stability(g, nodes, T, rng, dense, ref_classical, iq)

    if verbose:
        v = row["vs_classical"]
        print(f"{name:20s} N={N:>5d} E={row['edges']:>6d} {row['regime']:6s} "
              f"tau={_fmt(v['kendall'])} (vs a=.85 {_fmt(row['vs_classical_a085']['kendall'])}) "
              f"rho={_fmt(v['spearman'])} top10={v['top10_overlap']:.2f} "
              f"hub={v['hub_suppression']:.3f} gini {v['gini_classical']:.3f}->{v['gini_quantum']:.3f} "
              f"walk={max(row['walk_time_s'].values()):.2f}s", flush=True)
    return row


def figures(rows, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {r["graph"]: r for r in rows}

    # (1) classical vs quantum scatter, les_miserables
    r = by.get("les_miserables")
    if r and "pagerank_classical" in r:
        c = np.array(r["pagerank_classical"]); q = np.array(r["pagerank_quantum"])
        s = np.array(r["pagerank_quantum_std"]); nm = r["nodes"]
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.errorbar(c, q, yerr=s, fmt="o", ms=4, lw=0.6, alpha=.6, color="tab:blue",
                    ecolor="tab:blue", label="node ($\\pm$ time-std of $I_q$)")
        lim = [min(c.min(), q.min()) * .7, max(c.max(), q.max()) * 1.4]
        ax.plot(lim, lim, "k--", lw=1, label="$I_q = $ PR")
        shown = set(np.argsort(-c)[:6])
        for i in shown:
            ax.annotate(nm[i], (c[i], q[i]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        lifted = [i for i in np.argsort(-(q / c)) if i not in shown][:3]
        for j, i in enumerate(lifted):
            ax.annotate(nm[i], (c[i], q[i]), fontsize=7, color="tab:red",
                        xytext=(5, -11 - 8 * j), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("classical PageRank ($\\alpha=0.85$)")
        ax.set_ylabel("quantum PageRank $\\langle I_q\\rangle$")
        ax.set_title(f"les_miserables  N={r['n']}  T={r['T']}  "
                     f"$\\tau$={r['vs_classical']['kendall']:.3f}")
        ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(out / "scatter_les_mis.png", dpi=150); plt.close(fig)

    # (2) Kendall tau and hub share vs N (BA family)
    ba = sorted([r for r in rows if r["graph"].startswith("ba_")], key=lambda r: r["n"])
    if ba:
        def series(r, alpha):
            """(kendall, hub suppression) against the classical PageRank at the same alpha."""
            if alpha == 0.85:
                return r["vs_classical"] if r["regime"] == "dense" else None
            return (r["teleportation"]["alpha1_vs_classical_alpha1"] if r["regime"] == "dense"
                    else r["vs_classical"])

        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        ax2 = ax.twinx()
        for alpha, mk, ls in ((0.85, "o", "-"), (1.0, "s", "-")):
            pts = [(r["n"], series(r, alpha)) for r in ba]
            pts = [(n, v) for n, v in pts if v is not None]
            lab = "$\\alpha=0.85$ (dense)" if alpha == 0.85 else "$\\alpha=1$ (dense $\\leq$1500, sparse above)"
            ok = [(n, v) for n, v in pts if v["kendall"] is not None]
            ax.plot([n for n, _ in ok], [v["kendall"] for _, v in ok], mk + ls,
                    color="tab:blue", label=f"Kendall $\\tau$, {lab}")
            ax2.plot([n for n, _ in pts], [v["hub_suppression"] for _, v in pts], mk + "--",
                     color="tab:red", label=f"hub suppression, {lab}")
        ax.set_xscale("log"); ax.set_xlabel("N (Barabasi-Albert, m = 3)")
        ax.set_ylabel("Kendall $\\tau$ (classical vs quantum)", color="tab:blue")
        ax2.set_ylabel("top-1 share quantum / classical", color="tab:red")
        ax2.axhline(1.0, color="tab:red", lw=.8, alpha=.5)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.grid(alpha=.3); fig.tight_layout(rect=(0, 0.16, 1, 1))
        fig.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower center", ncol=2, frameon=False)
        fig.savefig(out / "kendall_hub_vs_n.png", dpi=150); plt.close(fig)

    # (3) wall-clock vs N with fitted slopes
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    fits = {}
    for key, colour, lab in (("dense_a085", "tab:blue", "dense walk  $O(N^2)$/step"),
                             ("sparse_a1", "tab:green", "sparse walk  $O(|E|)$/step")):
        pts = sorted([(r["n"], r["walk_time_s"][key]) for r in rows if key in r["walk_time_s"]])
        if not pts:
            continue
        ns = [p[0] for p in pts]; ts = [p[1] for p in pts]
        ax.plot(ns, ts, "o", color=colour, alpha=.5, label=f"{lab} (all graphs)")
        fam = sorted([(r["n"], r["walk_time_s"][key]) for r in rows
                      if key in r["walk_time_s"]
                      and (r["graph"].startswith("ba_")
                           or (key == "dense_a085" and r["n"] >= 100))])
        if len(fam) >= 2:
            fn = [p[0] for p in fam]; ft = [p[1] for p in fam]
            fit = loglog_slope(fn, ft); fits[key] = fit
            xs = np.array([min(fn), max(fn)], dtype=float)
            src = "N>=100" if key == "dense_a085" else "BA family"
            ax.plot(xs, np.exp(fit["intercept"]) * xs ** fit["exponent"], "-", color=colour,
                    label=f"fit ({src}): slope {fit['exponent']:.2f} ($R^2$={fit['r2']:.3f})")
            ax.plot(fn, ft, "o", color=colour, ms=7, mfc="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("N"); ax.set_ylabel("walk wall-clock (s) for T steps")
    ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(out / "time_vs_n.png", dpi=150); plt.close(fig)
    return fits


def main():
    args = parse_args("Szegedy quantum-walk PageRank",
                      lambda p: p.add_argument("--steps", type=int, default=None,
                                               help="walk steps T (default 200 quick / 1000 full)"))
    t0 = time.perf_counter()
    be = get_backend(args.backend)
    T = args.steps if args.steps else (200 if args.quick else 1000)
    zoo = graph_zoo(args.quick, seed=args.seed)
    print(f"backend={be.name} T={T} graphs={[n for n, _, _ in zoo]}", flush=True)

    rows = [analyse(name, g, kind, T, args.seed) for name, g, kind in zoo]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fits = figures(rows, out)

    # cross-graph validation summary (same quantities the unit tests assert)
    dense_rows = [r for r in rows if r["regime"] == "dense"]
    rc = np.random.default_rng(args.seed)
    Ac = (rc.random((5, 5)) < 0.5).astype(float)
    np.fill_diagonal(Ac, 0.0)
    Ac[2] = 0.0                                              # a dangling row, to exercise the fix
    Wc = explicit_walk_operator(dense_google_matrix(Ac, ALPHA))
    kg = nx.karate_club_graph()
    pr_nx = nx.pagerank(kg, alpha=ALPHA, weight=None, tol=1e-13, max_iter=500)
    pr_us = pagerank_power(adjacency(kg, list(kg.nodes())), ALPHA)["pr"]
    checks = {
        "walk_unitarity_err_n5": float(np.abs(Wc.T @ Wc - np.eye(25)).max()),
        "classical_pr_vs_networkx_max_abs_diff_karate":
            float(max(abs(pr_us[i] - pr_nx[n]) for i, n in enumerate(kg.nodes()))),
        "iq_sum_max_abs_dev_from_1": max(abs(r["iq_sum"] - 1.0) for r in rows),
        "sparse_vs_dense_a1_max_abs_diff": (max(r["teleportation"]["sparse_vs_dense_a1_max_abs_diff"]
                                                for r in dense_rows) if dense_rows else None),
        "ladder_iq_spread": next((float(np.ptp(r["pagerank_quantum"])) for r in rows
                                  if r["graph"].startswith("circular_ladder")), None),
    }
    summary = {
        "kendall_mean": _agg([r["vs_classical"]["kendall"] for r in rows], np.mean),
        "kendall_min": _agg([r["vs_classical"]["kendall"] for r in rows], np.min),
        "kendall_undefined_graphs": [r["graph"] for r in rows if r["vs_classical"]["kendall"] is None],
        "spearman_mean": _agg([r["vs_classical"]["spearman"] for r in rows], np.mean),
        "top10_overlap_mean": float(np.mean([r["vs_classical"]["top10_overlap"] for r in rows])),
        "hub_suppression_mean": float(np.mean([r["vs_classical"]["hub_suppression"] for r in rows])),
        "hub_suppression_min": float(np.min([r["vs_classical"]["hub_suppression"] for r in rows])),
        "gini_classical_mean": float(np.mean([r["vs_classical"]["gini_classical"] for r in rows])),
        "gini_quantum_mean": float(np.mean([r["vs_classical"]["gini_quantum"] for r in rows])),
        "ties_resolved_total_a085": int(sum(r["vs_classical_a085"]["ties_resolved_quantum"] for r in rows)),
        "tied_pairs_total_a085": int(sum(r["vs_classical_a085"]["tied_pairs_classical"] for r in rows)),
        "ties_resolved_total_likeforlike": int(sum(r["vs_classical"]["ties_resolved_quantum"] for r in rows)),
        "tied_pairs_total_likeforlike": int(sum(r["vs_classical"]["tied_pairs_classical"] for r in rows)),
        "teleportation_kendall_mean": _agg([r["teleportation"]["kendall_q085_vs_q1"]
                                            for r in dense_rows], np.mean),
        "teleportation_hub_a1_mean": _agg([r["teleportation"]["alpha1_vs_classical_alpha1"]["hub_suppression"]
                                           for r in dense_rows], np.mean),
    }
    metrics = {"graphs": {r["graph"]: r for r in rows}, "scaling": fits,
               "checks": checks, "summary": summary}
    write_results(args.out, {"T": T, "alpha": ALPHA, "dense_max_n": DENSE_MAX_N,
                             "quick": args.quick, "checkpoints": list(CHECKPOINTS),
                             "stability": {"max_n": STAB_MAX_N, "frac": STAB_FRAC,
                                           "trials": STAB_TRIALS},
                             "graphs": [n for n, _, _ in zoo],
                             "note": "classical simulation of the Szegedy walk; no circuit executed"},
                  metrics, be.name, args.seed, t0)


if __name__ == "__main__":
    main()
