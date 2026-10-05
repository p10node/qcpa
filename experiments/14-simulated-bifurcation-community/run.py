"""Simulated bifurcation for modularity maximisation. See README.md."""
from __future__ import annotations
import time
import numpy as np
import networkx as nx

from qcore import get_backend

from sb_community.common import parse_args, write_results
from sb_community.graphs import real_graphs, planted_graphs, true_labels
from sb_community.modularity import (build_problem, coupling_matrix, modularity_of_spins,
                                      modularity_ising_hamiltonian, recursive_bisection,
                                      communities_to_labels)
from sb_community.solvers import (sb_maximize, spin_sa_maximize, sa_neal_maximize,
                                   spectral_bisection, brute_force_maximize, louvain,
                                   greedy_modularity, nmi)
from sb_community.qaoa_bisect import optimize as qaoa_optimize, transfer_init as qaoa_init, sample_stats as qaoa_sample_stats


SB_VARIANTS = ("aSB", "bSB", "dSB")


def bisection_suite(prob, seed, R, n_steps, dt, do_bruteforce, do_qaoa, be, qaoa_maxiter, qaoa_shots, sa_reads, sa_sweeps):
    """k=2 bisection: run every method once on the full graph, return per-method dict + timings."""
    J = coupling_matrix(prob.B, prob.m)
    n = prob.n
    out = {}

    for v in SB_VARIANTS:
        t0 = time.perf_counter()
        r = sb_maximize(J, v, R=R, n_steps=n_steps, dt=dt, seed=seed)
        out[v] = {"s": r["best_s"], "Q": modularity_of_spins(prob.B, prob.m, r["best_s"]),
                   "time_s": time.perf_counter() - t0, "R": R, "all_obj": r["all_obj"].tolist()}

    t0 = time.perf_counter()
    r = spectral_bisection(J)
    out["spectral"] = {"s": r["best_s"], "Q": modularity_of_spins(prob.B, prob.m, r["best_s"]),
                        "time_s": time.perf_counter() - t0}

    t0 = time.perf_counter()
    r = spin_sa_maximize(J, num_reads=sa_reads, sweeps=sa_sweeps, seed=seed)
    out["sa_numpy"] = {"s": r["best_s"], "Q": modularity_of_spins(prob.B, prob.m, r["best_s"]),
                        "time_s": time.perf_counter() - t0}

    t0 = time.perf_counter()
    r = sa_neal_maximize(J, num_reads=100, seed=seed)
    out["sa_neal"] = {"s": r["best_s"], "Q": modularity_of_spins(prob.B, prob.m, r["best_s"]),
                       "time_s": time.perf_counter() - t0}

    if do_bruteforce and n <= 20:
        t0 = time.perf_counter()
        r = brute_force_maximize(J)
        out["brute_force"] = {"s": r["best_s"], "Q": modularity_of_spins(prob.B, prob.m, r["best_s"]),
                               "time_s": time.perf_counter() - t0}

    best_Q = max(v["Q"] for v in out.values())
    for v in SB_VARIANTS:
        obj = np.array(out[v]["all_obj"])
        best_obj = obj.max()
        out[v]["success_prob_own_best"] = float(np.mean(obj >= best_obj - 1e-9))
        del out[v]["all_obj"]
    out["best_Q_k2"] = best_Q

    if do_qaoa and n <= 18:
        H = modularity_ising_hamiltonian(prob.B, prob.m)
        emin, emax = float(H.diagonal().min()), float(H.diagonal().max())
        qaoa = {}
        for p in (1, 2) if do_qaoa == "full" else (1,):
            x0 = qaoa_init(p)
            x_opt, E_opt, nfev = qaoa_optimize(be, H, p, x0, maxiter=qaoa_maxiter)
            st = qaoa_sample_stats(be, H, x_opt, p, shots=qaoa_shots)
            ratio = (emax - E_opt) / (emax - emin) if emax != emin else 1.0
            # best-of-shots: bitstring with lowest H energy among the 2000 samples -> its modularity
            best_bits = min(st["counts"], key=lambda b: H.energy_of_bitstring(b))
            s_best = np.array([1.0 if b == "0" else -1.0 for b in best_bits])
            qaoa[f"p{p}"] = {"expectation_ratio": ratio, "expval": E_opt, "nfev": nfev,
                              "best_of_shots_Q": modularity_of_spins(prob.B, prob.m, s_best),
                              "approx_ratio_vs_sb": modularity_of_spins(prob.B, prob.m, s_best) / best_Q if best_Q else None}
        out["qaoa"] = qaoa
    return out


def recursive_suite(prob, seed, R, n_steps, dt, variants):
    out = {}
    for v in variants:
        def fn(J, v=v):
            return sb_maximize(J, v, R=R, n_steps=n_steps, dt=dt, seed=seed)["best_s"]
        t0 = time.perf_counter()
        comms = recursive_bisection(prob, fn)
        out[v] = {"communities": comms, "k": len(comms),
                   "Q": nx.community.modularity(prob.graph, comms, weight="weight"),
                   "time_s": time.perf_counter() - t0}

    def spec_fn(J):
        return spectral_bisection(J)["best_s"]
    t0 = time.perf_counter()
    comms = recursive_bisection(prob, spec_fn)
    out["spectral"] = {"communities": comms, "k": len(comms),
                        "Q": nx.community.modularity(prob.graph, comms, weight="weight"),
                        "time_s": time.perf_counter() - t0}

    def sa_fn(J):
        return sa_neal_maximize(J, num_reads=50, seed=seed)["best_s"]
    t0 = time.perf_counter()
    comms = recursive_bisection(prob, sa_fn)
    out["sa_neal"] = {"communities": comms, "k": len(comms),
                       "Q": nx.community.modularity(prob.graph, comms, weight="weight"),
                       "time_s": time.perf_counter() - t0}

    t0 = time.perf_counter()
    comms = louvain(prob.graph, seed=seed)
    out["louvain"] = {"communities": comms, "k": len(comms),
                       "Q": nx.community.modularity(prob.graph, comms, weight="weight"),
                       "time_s": time.perf_counter() - t0}

    t0 = time.perf_counter()
    comms = greedy_modularity(prob.graph)
    out["greedy"] = {"communities": comms, "k": len(comms),
                      "Q": nx.community.modularity(prob.graph, comms, weight="weight"),
                      "time_s": time.perf_counter() - t0}
    return out


def strip_communities(rec: dict) -> dict:
    """Drop raw community node-lists from the JSON payload (keep k, Q, time only) - node ids of
    real graphs are not JSON-friendly (e.g. tuples for les_miserables) and can be large for n=400."""
    return {m: {k: v for k, v in d.items() if k != "communities"} for m, d in rec.items()}


def main():
    args = parse_args("Simulated bifurcation for modularity maximisation", lambda p: (
        p.add_argument("--steps", type=int, default=None),
        p.add_argument("--R", type=int, default=None),
    ))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)

    if args.quick:
        n_steps = args.steps or 500
        R = args.R or 16
        sa_reads, sa_sweeps = 3, 300
        planted_n, planted_l, planted_mu = [50], [2], [0.3]
        real = [g for g in real_graphs() if g[0] in ("karate", "florentine_families")]
        do_qaoa = "p1_only"
        qaoa_maxiter = 40
        nmi_mu_sweep = [0.3]
    else:
        n_steps = args.steps or 3000
        R = args.R or 32
        sa_reads, sa_sweeps = 8, 1000
        planted_n, planted_l, planted_mu = [50, 100, 200, 400], [2, 4], [0.1, 0.3, 0.5]
        real = real_graphs()
        do_qaoa = "full"
        qaoa_maxiter = 150
        nmi_mu_sweep = [0.1, 0.3, 0.5]

    qaoa_shots = 2000
    results = {"real_graphs": {}, "synthetic": [], "nmi_vs_mu": [], "timing_vs_n": []}

    # ---------------------------------------------------------------- real graphs
    for name, g in real:
        prob = build_problem(g)
        n = prob.n
        print(f"[real] {name} (n={n}, m={prob.m:.0f})", flush=True)
        bis = bisection_suite(prob, args.seed, R, n_steps, 0.25, do_bruteforce=True,
                               do_qaoa=do_qaoa, be=be, qaoa_maxiter=qaoa_maxiter, qaoa_shots=qaoa_shots,
                               sa_reads=sa_reads, sa_sweeps=sa_sweeps)
        rec = recursive_suite(prob, args.seed, R, n_steps, 0.25, SB_VARIANTS)
        results["real_graphs"][name] = {
            "n": n, "m": prob.m,
            "bisection_k2": {k: {kk: vv for kk, vv in v.items() if kk != "s"}
                             for k, v in bis.items() if isinstance(v, dict) and k != "qaoa"},
            "best_Q_k2": bis["best_Q_k2"],
            "qaoa": bis.get("qaoa"),
            "recursive": strip_communities(rec),
        }
        for k, v in bis.items():
            if isinstance(v, dict) and "Q" in v:
                print(f"    k=2  {k:12s} Q={v['Q']:.4f}  t={v.get('time_s', 0):.3f}s", flush=True)
        for k, v in rec.items():
            print(f"    k={v['k']:<3d} {k:12s} Q={v['Q']:.4f}  t={v['time_s']:.3f}s", flush=True)

    # ---------------------------------------------------------------- synthetic: main sweep
    variants_main = SB_VARIANTS if not args.quick else ("dSB",)
    for name, g in planted_graphs(planted_n, planted_l, planted_mu, seed=args.seed):
        prob = build_problem(g)
        labels_true = true_labels(g)
        print(f"[synthetic] {name} (n={prob.n}, l={g.graph['l']}, mu={g.graph['mu']})", flush=True)
        rec = recursive_suite(prob, args.seed, R, n_steps, 0.25, variants_main)
        row = {"name": name, "n": prob.n, "l": g.graph["l"], "mu": g.graph["mu"], "methods": {}}
        for method, d in rec.items():
            labels_pred = communities_to_labels(prob.nodelist, d["communities"])
            row["methods"][method] = {"k": d["k"], "Q": d["Q"], "time_s": d["time_s"],
                                       "nmi": nmi(labels_true, labels_pred)}
            print(f"    {method:10s} k={d['k']:<3d} Q={d['Q']:.4f} NMI={row['methods'][method]['nmi']:.3f} "
                  f"t={d['time_s']:.3f}s", flush=True)
        results["synthetic"].append(row)

    # ---------------------------------------------------------------- NMI vs mu (fixed n, l=2): SB variants vs Louvain
    for mu in nmi_mu_sweep:
        g = [gg for nm, gg in planted_graphs([100 if not args.quick else 50], [2], [mu], seed=args.seed)][0]
        prob = build_problem(g)
        labels_true = true_labels(g)
        row = {"mu": mu, "n": prob.n, "methods": {}}
        for v in SB_VARIANTS:
            def fn(J, v=v):
                return sb_maximize(J, v, R=R, n_steps=n_steps, dt=0.25, seed=args.seed)["best_s"]
            comms = recursive_bisection(prob, fn)
            labels_pred = communities_to_labels(prob.nodelist, comms)
            row["methods"][v] = {"nmi": nmi(labels_true, labels_pred),
                                  "Q": nx.community.modularity(g, comms, weight="weight"), "k": len(comms)}
        comms = louvain(g, seed=args.seed)
        labels_pred = communities_to_labels(prob.nodelist, comms)
        row["methods"]["louvain"] = {"nmi": nmi(labels_true, labels_pred),
                                      "Q": nx.community.modularity(g, comms, weight="weight"), "k": len(comms)}
        results["nmi_vs_mu"].append(row)
        print(f"[nmi_vs_mu] mu={mu} " + " ".join(f"{k}:{v['nmi']:.3f}" for k, v in row["methods"].items()), flush=True)

    # ---------------------------------------------------------------- time vs n (fixed steps, single bisection call)
    timing_n_values = [50, 100, 200] if args.quick else [50, 100, 200, 400]
    for n in timing_n_values:
        g = [gg for nm, gg in planted_graphs([n], [2], [0.3], seed=args.seed)][0]
        prob = build_problem(g)
        J = coupling_matrix(prob.B, prob.m)
        row = {"n": prob.n}
        t0s = time.perf_counter(); sb_maximize(J, "dSB", R=R, n_steps=n_steps, dt=0.25, seed=args.seed); row["dSB_s"] = time.perf_counter() - t0s
        t0s = time.perf_counter(); sa_neal_maximize(J, num_reads=100, seed=args.seed); row["sa_neal_s"] = time.perf_counter() - t0s
        t0s = time.perf_counter(); louvain(g, seed=args.seed); row["louvain_s"] = time.perf_counter() - t0s
        results["timing_vs_n"].append(row)
        print(f"[timing] n={n} dSB={row['dSB_s']:.3f}s sa_neal={row['sa_neal_s']:.3f}s louvain={row['louvain_s']:.4f}s", flush=True)

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    Path(args.out).mkdir(parents=True, exist_ok=True)

    # fig 1: Q per method for each real graph
    fig, ax = plt.subplots(figsize=(8, 4.5))
    graph_names = list(results["real_graphs"])
    methods1 = list(SB_VARIANTS) + ["spectral", "sa_numpy", "sa_neal"]
    method_labels_k2 = {m: m for m in methods1}
    width = 0.8 / (len(methods1) + 2)
    x = np.arange(len(graph_names))
    for i, m in enumerate(methods1):
        ys = [results["real_graphs"][g]["bisection_k2"][m]["Q"] for g in graph_names]
        ax.bar(x + i * width, ys, width, label=f"{m} (k=2)")
    rec_methods = ["louvain", "greedy"] + [v for v in SB_VARIANTS]
    for j, m in enumerate(["louvain", "greedy"]):
        ys = [results["real_graphs"][g]["recursive"][m]["Q"] for g in graph_names]
        ax.bar(x + (len(methods1) + j) * width, ys, width, label=f"{m} (recursive)", hatch="//")
    ax.set_xticks(x + width * (len(methods1) + 1) / 2)
    ax.set_xticklabels(graph_names)
    ax.set_ylabel("modularity Q")
    ax.set_title("Modularity by method, real graphs")
    ax.legend(fontsize=6, ncol=3)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{args.out}/q_per_method_real_graphs.png", dpi=150)
    plt.close(fig)

    # fig 2: NMI vs mu, SB variants vs Louvain
    fig, ax = plt.subplots(figsize=(6, 4.2))
    mus = [row["mu"] for row in results["nmi_vs_mu"]]
    for m in list(SB_VARIANTS) + ["louvain"]:
        ys = [row["methods"][m]["nmi"] for row in results["nmi_vs_mu"]]
        ax.plot(mus, ys, marker="o", label=m)
    ax.set_xlabel("mixing parameter mu"); ax.set_ylabel("NMI vs planted truth")
    ax.set_title(f"NMI vs mu (n={results['nmi_vs_mu'][0]['n'] if results['nmi_vs_mu'] else '?'}, l=2)")
    ax.set_ylim(-0.02, 1.02); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(f"{args.out}/nmi_vs_mu.png", dpi=150)
    plt.close(fig)

    # fig 3: time vs n, log-log
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ns = [row["n"] for row in results["timing_vs_n"]]
    for key, label in (("dSB_s", "dSB"), ("sa_neal_s", "SA (dwave-neal)"), ("louvain_s", "Louvain")):
        ys = [row[key] for row in results["timing_vs_n"]]
        ax.plot(ns, ys, marker="o", label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n (nodes)"); ax.set_ylabel("wall-clock time (s)")
    ax.set_title(f"Time vs n (dSB: {n_steps} steps, R={R})")
    ax.legend(); ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{args.out}/time_vs_n.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- scale: implicit-coupling dSB at 10^3-10^5 nodes
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from sb_community.solvers import sb_maximize_implicit
    from sb_community.graphs import planted_partition
    results["scale"] = []
    scale_ns = [1000] if args.quick else [1000, 10000, 100000]
    for n_big in scale_ns:
        g = planted_partition(n_big, 2, 0.3, seed=args.seed); nodes = list(g.nodes)
        A = nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, format="csr").astype(float)
        k = np.asarray(A.sum(axis=1)).ravel(); m = k.sum() / 2.0; nn = A.shape[0]
        def matvec(X):                                  # X (R, n) -> X J^T with J = B / 2m, B = A - k k^T / 2m
            AX = (A @ X.T).T; return (AX - np.outer(X @ k, k) / (2 * m)) / (2 * m)
        def Q_of(s):
            s = np.asarray(s, float); Bs = A @ s - k * (k @ s) / (2 * m); return float(s @ Bs) / (4 * m)
        # c0 from the RMS of J: ||J||_F^2 = (||A||_F^2 - 2 (k^T A k)/2m + (k^T k)^2/(2m)^2) / (2m)^2 with zero diagonal ignored
        frob2 = (A.multiply(A).sum() - 2 * (k @ (A @ k)) / (2 * m) + (k @ k) ** 2 / (2 * m) ** 2) / (2 * m) ** 2
        c0 = 0.5 / (np.sqrt(nn) * np.sqrt(frob2 / nn ** 2))
        truth = np.array([g.nodes[v]["block"] for v in nodes])
        row = {"n": nn, "m": int(m), "mu": 0.3}
        t1 = time.perf_counter(); S = sb_maximize_implicit(matvec, nn, "dSB", R=8, n_steps=1000 if not args.quick else 300, seed=args.seed, c0=c0); t_sb = time.perf_counter() - t1
        qs = [Q_of(s) for s in S]; best = int(np.argmax(qs)); s_best = S[best]
        row["dsb"] = {"Q": float(qs[best]), "Q_mean": float(np.mean(qs)), "time_s": t_sb, "R": 8, "nmi": float(nmi(truth, (s_best > 0).astype(int)))}
        # spectral bisection: leading eigenvector of B (implicit) via LinearOperator
        from scipy.sparse.linalg import LinearOperator
        Bop = LinearOperator((nn, nn), matvec=lambda v: A @ v - k * (k @ v) / (2 * m), dtype=float)
        t1 = time.perf_counter(); w, V = eigsh(Bop, k=1, which="LA", tol=1e-6); s_spec = np.sign(V[:, 0]); s_spec[s_spec == 0] = 1; t_spec = time.perf_counter() - t1
        row["spectral"] = {"Q": Q_of(s_spec), "time_s": t_spec, "nmi": float(nmi(truth, (s_spec > 0).astype(int)))}
        t1 = time.perf_counter(); comms = louvain(g, seed=args.seed); t_lv = time.perf_counter() - t1
        lab = {v: i for i, c in enumerate(comms) for v in c}
        row["louvain"] = {"Q": float(nx.community.modularity(g, comms)), "n_communities": len(comms), "time_s": t_lv, "nmi": float(nmi(truth, [lab[v] for v in nodes]))}
        row["planted"] = {"Q": Q_of(np.where(truth == 0, 1.0, -1.0))}
        results["scale"].append(row)
        print(f"SCALE n={nn} m={int(m)} dSB Q={row['dsb']['Q']:.4f} (mean {row['dsb']['Q_mean']:.4f}, {t_sb:.1f}s, NMI {row['dsb']['nmi']:.2f}) spectral Q={row['spectral']['Q']:.4f} ({t_spec:.1f}s) louvain Q={row['louvain']['Q']:.4f} ({row['louvain']['n_communities']} comms, {t_lv:.1f}s, NMI {row['louvain']['nmi']:.2f}) planted Q={row['planted']['Q']:.4f}", flush=True)

    write_results(args.out,
                  {"n_steps": n_steps, "R": R, "sa_reads": sa_reads, "sa_sweeps": sa_sweeps,
                   "planted_n": planted_n, "planted_l": planted_l, "planted_mu": planted_mu,
                   "quick": args.quick},
                  {"real_graphs": results["real_graphs"], "synthetic": results["synthetic"],
                   "nmi_vs_mu": results["nmi_vs_mu"], "timing_vs_n": results["timing_vs_n"], "scale": results["scale"]},
                  be.name, args.seed, t0)


if __name__ == "__main__":
    main()
