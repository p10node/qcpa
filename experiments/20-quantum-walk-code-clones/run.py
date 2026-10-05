"""Continuous-time quantum-walk graph kernels for code-clone detection on ASTs. See README."""
from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from qcore import get_backend
from qwalk_clones import kernels as K
from qwalk_clones import metrics as M
from qwalk_clones import plotting
from qwalk_clones.common import parse_args, write_results
from qwalk_clones.data import CLONE_TYPES, build_corpus, build_pairs, family_split
from qwalk_clones.graphs import LabelVocab, ast_graph, to_data

KERNELS_FULL = ["bag", "wl", "sp", "rw", "ctqw_qjsd", "ctqw_qjsd_pm", "ctqw_qjsd_lab",
                "ctqw_amm", "ctqw_spec", "wl_faast", "ctqw_qjsd_faast"]
KERNELS_QUICK = ["bag", "wl", "ctqw_qjsd"]
SIZE_BASELINES = ["size_absdiff", "size_ratio"]


# --------------------------------------------------------------------------- kernel evaluation
def evaluate_pairs(pairs, reps_a, reps_f, names, scaler, pot):
    vals = {k: np.zeros(len(pairs)) for k in names + SIZE_BASELINES}
    times = {k: np.zeros(len(pairs)) for k in names}
    sizes = np.zeros(len(pairs))
    for i, p in enumerate(pairs):
        ra, rb = reps_a[p.a], reps_a[p.b]
        sizes[i] = ra.n + rb.n
        vals["size_absdiff"][i] = -abs(ra.n - rb.n)
        vals["size_ratio"][i] = min(ra.n, rb.n) / max(ra.n, rb.n)
        if "bag" in vals:
            t = time.perf_counter(); vals["bag"][i] = K.bag_kernel(ra, rb); times["bag"][i] = time.perf_counter() - t
        if "wl" in vals:
            t = time.perf_counter(); vals["wl"][i] = K.wl_kernel(ra, rb); times["wl"][i] = time.perf_counter() - t
        if "sp" in vals:
            t = time.perf_counter(); vals["sp"][i] = K.sp_kernel(ra, rb); times["sp"][i] = time.perf_counter() - t
        if "rw" in vals:
            t = time.perf_counter(); vals["rw"][i] = K.rw_kernel(ra, rb); times["rw"][i] = time.perf_counter() - t
        if "ctqw_qjsd" in vals:
            t = time.perf_counter()
            ks, kp = K.qjsd_kernels(ra, rb, None, "complete", "qjsd")
            dt = time.perf_counter() - t
            vals["ctqw_qjsd"][i] = ks
            times["ctqw_qjsd"][i] = dt
            if "ctqw_qjsd_pm" in vals:            # shares the one eigendecomposition
                vals["ctqw_qjsd_pm"][i] = kp
                times["ctqw_qjsd_pm"][i] = dt
        if "ctqw_qjsd_lab" in vals:
            t = time.perf_counter()
            vals["ctqw_qjsd_lab"][i] = K.qjsd_kernels(ra, rb, pot, "complete", "qjsd_lab")[0]
            times["ctqw_qjsd_lab"][i] = time.perf_counter() - t
        if "ctqw_amm" in vals:
            t = time.perf_counter(); vals["ctqw_amm"][i] = K.amm_kernel(ra, rb, scaler); times["ctqw_amm"][i] = time.perf_counter() - t
        if "ctqw_spec" in vals:
            t = time.perf_counter(); vals["ctqw_spec"][i] = K.spec_kernel(ra, rb); times["ctqw_spec"][i] = time.perf_counter() - t
        if reps_f is not None:
            fa, fb = reps_f[p.a], reps_f[p.b]
            if "wl_faast" in vals:
                t = time.perf_counter(); vals["wl_faast"][i] = K.wl_kernel(fa, fb); times["wl_faast"][i] = time.perf_counter() - t
            if "ctqw_qjsd_faast" in vals:
                t = time.perf_counter()
                vals["ctqw_qjsd_faast"][i] = K.qjsd_kernels(fa, fb, None, "complete", "qjsd")[0]
                times["ctqw_qjsd_faast"][i] = time.perf_counter() - t
    return vals, times, sizes


def synthetic_sweep(names, vocab, scaler, pot, seed, sizes=(20, 40, 80, 160, 320), reps_per_size=4):
    """Kernel cost per pair on random labelled trees, to cover the whole 20-320 node range.

    The corpus functions span 23-82 AST nodes; this sweep isolates the *cost* scaling of each
    kernel beyond that range on graphs with the same tree-like structure and label alphabet.
    """
    from qwalk_clones.graphs import GraphData

    rng = np.random.default_rng(seed + 7)
    n_lab = max(len(vocab), 2)
    out: dict[str, dict[str, list[float]]] = {n: {"size": [], "ms": []} for n in names}
    for n in sizes:
        datas = []
        for r in range(2 * reps_per_size):
            parent = np.array([rng.integers(0, max(i, 1)) for i in range(n)])
            A = np.zeros((n, n))
            edges = []
            for i in range(1, n):
                A[i, parent[i]] = A[parent[i], i] = 1.0
                edges.append((min(i, int(parent[i])), max(i, int(parent[i]))))
            labels = rng.integers(0, n_lab, size=n)
            datas.append(GraphData(f"syn{n}_{r}", n, A, labels, A.sum(1),
                                   np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)))
        need = {x for x in names if not x.endswith("_faast")}
        if "ctqw_qjsd_pm" in need:
            need.add("ctqw_qjsd")
        reps = K.build_reps(datas, vocab, need)
        fake_pairs = [type("P", (), {"a": datas[2 * i].fid, "b": datas[2 * i + 1].fid})()
                      for i in range(reps_per_size)]
        _, tm, _ = evaluate_pairs(fake_pairs, reps, reps if any(x.endswith("_faast") for x in names) else None,
                                  names, scaler, pot)
        for name in names:
            out[name]["size"].append(float(2 * n))
            out[name]["ms"].append(float(np.mean(tm[name]) * 1e3))
    return out


def gram(reps_a, reps_f, ids, name, scaler, pot):
    n = len(ids)
    G = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = reps_a[ids[i]], reps_a[ids[j]]
            if name == "bag":
                v = K.bag_kernel(ra, rb)
            elif name == "wl":
                v = K.wl_kernel(ra, rb)
            elif name == "sp":
                v = K.sp_kernel(ra, rb)
            elif name == "rw":
                v = K.rw_kernel(ra, rb)
            elif name == "ctqw_qjsd":
                v = K.qjsd_kernels(ra, rb, None, "complete", "qjsd")[0]
            elif name == "ctqw_qjsd_pm":
                v = K.qjsd_kernels(ra, rb, None, "complete", "qjsd")[1]
            elif name == "ctqw_qjsd_lab":
                v = K.qjsd_kernels(ra, rb, pot, "complete", "qjsd_lab")[0]
            elif name == "ctqw_amm":
                v = K.amm_kernel(ra, rb, scaler)
            elif name == "ctqw_spec":
                v = K.spec_kernel(ra, rb)
            elif name == "wl_faast":
                v = K.wl_kernel(reps_f[ids[i]], reps_f[ids[j]])
            elif name == "ctqw_qjsd_faast":
                v = K.qjsd_kernels(reps_f[ids[i]], reps_f[ids[j]], None, "complete", "qjsd")[0]
            else:  # pragma: no cover
                raise ValueError(name)
            G[i, j] = G[j, i] = v
    return G


# --------------------------------------------------------------------------- main
def main():
    args = parse_args(
        "CTQW graph kernels for AST code-clone detection",
        lambda p: (p.add_argument("--pairs", type=int, default=2000),
                   p.add_argument("--clones-per-type", type=int, default=6),
                   p.add_argument("--boot", type=int, default=1000),
                   p.add_argument("--diag-graphs", type=int, default=80)),
    )
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)   # recorded for provenance; no circuit is run
    quick = args.quick
    names = KERNELS_QUICK if quick else KERNELS_FULL
    n_pairs = 300 if quick else args.pairs
    clones_per_type = 3 if quick else args.clones_per_type
    n_boot = 200 if quick else args.boot
    n_diag = 40 if quick else args.diag_graphs
    use_faast = any(n.endswith("_faast") for n in names)

    print(f"[1/6] corpus (clones_per_type={clones_per_type})", flush=True)
    fns = build_corpus(args.seed, clones_per_type)
    by_id = {f.fid: f for f in fns}
    vocab = LabelVocab()
    datas_a = {f.fid: to_data(f.fid, ast_graph(f.source, "ast"), vocab) for f in fns}
    sizes_all = {k: v.n for k, v in datas_a.items()}
    pairs = build_pairs(fns, sizes_all, seed=args.seed, n_pairs=n_pairs)
    used = sorted({p.a for p in pairs} | {p.b for p in pairs})
    datas_f = {fid: to_data(fid, ast_graph(by_id[fid].source, "faast"), vocab) for fid in used} if use_faast else {}
    split = family_split(args.seed)
    n_nodes = np.array([sizes_all[f.fid] for f in fns])
    print(f"      {len(fns)} functions, {len(pairs)} pairs, AST nodes "
          f"min/median/max = {n_nodes.min()}/{int(np.median(n_nodes))}/{n_nodes.max()}, "
          f"{len(vocab)} node types", flush=True)

    print("[2/6] per-graph representations", flush=True)
    need = {n for n in names if not n.endswith("_faast")}
    if "ctqw_qjsd_pm" in need:
        need.add("ctqw_qjsd")
    reps_a = K.build_reps([datas_a[u] for u in used], vocab, need)
    reps_f = K.build_reps([datas_f[u] for u in used], vocab, {"wl", "ctqw_qjsd"}) if use_faast else None
    pot = K.label_potentials(vocab)
    scaler = None
    if "ctqw_amm" in need:
        train_ids = [u for u in used if split[by_id[u].family] == "train"]
        scaler = K.fit_amm_scaler([reps_a[u].amm for u in train_ids], seed=args.seed)

    print("[3/6] kernel values for every pair", flush=True)
    vals, times, sizes = evaluate_pairs(pairs, reps_a, reps_f, names, scaler, pot)
    score_names = names + SIZE_BASELINES

    # ---- SVM over the vector of kernel values ---------------------------------------
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X = np.column_stack([vals[k] for k in names])
    y = np.array([p.label for p in pairs])
    is_train = np.array([p.split == "train" for p in pairs])
    kind = np.array([p.kind for p in pairs])
    rand_neg = (kind != "neg_size_matched")          # positives + random negatives
    sm_neg = (y == 1) | (kind == "neg_size_matched")  # positives + size-matched negatives
    tr = is_train & rand_neg
    sc = StandardScaler().fit(X[tr])
    svm = SVC(kernel="rbf", C=1.0, gamma="scale").fit(sc.transform(X[tr]), y[tr])
    vals["svm_kernels"] = svm.decision_function(sc.transform(X))
    score_names = score_names + ["svm_kernels"]

    # ---- metrics ---------------------------------------------------------------------
    print("[4/6] metrics + bootstrap CIs", flush=True)
    results: dict[str, dict] = {}
    rows_csv = []
    for neg_name, mask in (("random", rand_neg), ("size_matched", sm_neg)):
        te = (~is_train) & mask
        trm = is_train & mask
        for name in score_names:
            s = vals[name]
            thr = M.best_threshold(y[trm], s[trm])
            a, alo, ahi = M.ci(y[te], s[te], M.auc, n_boot, args.seed)
            pa, plo, phi = M.ci(y[te], s[te], M.pr_auc, n_boot, args.seed)
            f1, flo, fhi = M.ci(y[te], s[te], lambda yy, ss: M.f1_at(yy, ss, thr), n_boot, args.seed)
            per_type = {}
            for ct in CLONE_TYPES:
                sel = te & ((kind == ct) | (y == 0))
                per_type[ct] = M.auc(y[sel], s[sel])
            entry = {"auc": a, "auc_lo": alo, "auc_hi": ahi, "pr_auc": pa, "pr_auc_lo": plo,
                     "pr_auc_hi": phi, "f1": f1, "f1_lo": flo, "f1_hi": fhi, "threshold": thr,
                     "auc_train": M.auc(y[trm], s[trm]), "per_clone_type": per_type,
                     "n_test_pairs": int(te.sum())}
            results.setdefault(neg_name, {})[name] = entry
            rows_csv.append({"negatives": neg_name, "kernel": name, **{k: v for k, v in entry.items()
                                                                       if k != "per_clone_type"},
                             **{f"auc_{ct}": per_type[ct] for ct in CLONE_TYPES}})
            print(f"  {neg_name:13s} {name:18s} AUC={a:.3f} [{alo:.3f},{ahi:.3f}]  PR={pa:.3f}  F1={f1:.3f}  "
                  f"T1/T2/T3={per_type['T1']:.3f}/{per_type['T2']:.3f}/{per_type['T3']:.3f}", flush=True)

    # ---- timing ------------------------------------------------------------------------
    edges = np.quantile(sizes, np.linspace(0, 1, 7))
    edges = np.unique(edges)
    timing = {}
    for name in names:
        ms, cs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (sizes >= lo) & (sizes <= hi)
            if sel.sum() >= 5:
                cs.append(float((lo + hi) / 2))
                ms.append(float(np.mean(times[name][sel]) * 1e3))
        timing[name] = {"size": cs, "ms": ms,
                        "mean_ms": float(np.mean(times[name]) * 1e3),
                        "total_s": float(np.sum(times[name]))}

    sweep = synthetic_sweep(names, vocab, scaler, pot, args.seed,
                            sizes=(20, 40, 80) if quick else (20, 40, 80, 160, 320),
                            reps_per_size=2 if quick else 4)

    # ---- Gram diagnostics ----------------------------------------------------------------
    print("[5/6] Gram diagnostics on held-out graphs", flush=True)
    test_pairs = [p for p in pairs if p.split == "test" and p.kind != "neg_size_matched"]
    seen, diag_ids = set(), []
    for p in test_pairs:                      # keep both endpoints so labelled pairs survive
        for fid in (p.a, p.b):
            if fid not in seen and len(diag_ids) < n_diag:
                seen.add(fid)
                diag_ids.append(fid)
    T = np.zeros((len(diag_ids), len(diag_ids)))
    pos = {f: i for i, f in enumerate(diag_ids)}
    n_lab = 0
    for p in test_pairs:
        if p.a in pos and p.b in pos:
            T[pos[p.a], pos[p.b]] = T[pos[p.b], pos[p.a]] = 1.0 if p.label == 1 else -1.0
            n_lab += 1
    diag = {}
    for name in names:
        G = gram(reps_a, reps_f, diag_ids, name, scaler, pot)
        eig = M.gram_spectrum(G)
        diag[name] = {"effective_dimension": M.effective_dimension(eig),
                      "alignment": M.target_alignment(G, T),
                      "top_eigs": [float(v) for v in eig[:8]]}
    print(f"      {len(diag_ids)} graphs, {n_lab} labelled pairs inside the block", flush=True)

    # ---- figures --------------------------------------------------------------------------
    print("[6/6] figures", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    te_rand = (~is_train) & rand_neg
    curves = {}
    for name in score_names:
        fpr, tpr = M.roc_points(y[te_rand], vals[name][te_rand])
        curves[name] = {"fpr": fpr, "tpr": tpr, "auc": results["random"][name]["auc"]}
    plotting.plot_roc(curves, out / "roc_curves.png")
    plotting.plot_auc_per_type({n: results["random"][n]["per_clone_type"] for n in score_names},
                               out / "auc_per_clone_type.png")
    plotting.plot_time_vs_size(timing, sweep, out / "time_vs_size.png")
    plotting.plot_diagnostics(diag, out / "kernel_diagnostics.png")

    with (out / "metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    size_stats = {
        "n_nodes_min": int(n_nodes.min()), "n_nodes_median": float(np.median(n_nodes)),
        "n_nodes_max": int(n_nodes.max()), "n_node_types": len(vocab),
        "mean_abs_size_diff_clone": float(np.mean(np.abs([reps_a[p.a].n - reps_a[p.b].n
                                                          for p in pairs if p.label == 1]))),
        "mean_abs_size_diff_neg_random": float(np.mean(np.abs([reps_a[p.a].n - reps_a[p.b].n
                                                               for p in pairs if p.kind == "neg"]))),
        "mean_abs_size_diff_neg_matched": float(np.mean(np.abs([reps_a[p.a].n - reps_a[p.b].n
                                                                for p in pairs if p.kind == "neg_size_matched"]))),
    }
    counts = defaultdict(int)
    for p in pairs:
        counts[f"{p.split}/{p.kind}"] += 1

    write_results(
        out,
        {"n_functions": len(fns), "families": len(set(f.family for f in fns)),
         "clones_per_type": clones_per_type, "n_pairs_target": n_pairs, "n_pairs": len(pairs),
         "pair_counts": dict(counts), "train_families": sorted(f for f, v in split.items() if v == "train"),
         "test_families": sorted(f for f, v in split.items() if v == "test"),
         "kernels": names, "wl_h": K.WL_H, "rw_lambda": K.RW_LAMBDA,
         "label_potential": K.LAB_POTENTIAL, "bridge": "complete",
         "amm_gamma": None if scaler is None else scaler.gamma,
         "n_boot": n_boot, "diag_graphs": len(diag_ids), "quick": quick},
        {"metrics": results, "timing": timing, "timing_sweep": sweep, "diagnostics": diag,
         "corpus": size_stats},
        be.name, args.seed, t0,
    )


if __name__ == "__main__":
    main()
