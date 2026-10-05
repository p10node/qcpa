"""OCC commit ordering: FIFO / writers-last / greedy-FVS / exact vs QUBO encodings (linear-ordering proxy,
feedback-vertex-set exact) by SA and QAOA, plus a strict-2PL comparator and iterative re-validation rounds. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from occq.common import parse_args, write_results
from occq.model import make_batch, aborts, violations
from occq.solvers import fifo, writers_last, greedy_fvs, exact, rounds_until_all_commit, two_phase_locking
from occq.qubo_model import build_qubo, decode_linear, decode_fvs, audit_linear
from occq.qaoa import optimize, transfer_init, sample_stats

WORKLOADS = {"hot": (50, 0.99, 0.3), "warm": (200, 0.99, 0.3), "cool": (1000, 0.6, 0.3), "write-heavy": (200, 0.99, 0.6)}


def main():
    args = parse_args("OCC commit order QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2), p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter(); be = get_backend(args.backend, seed=args.seed); rng = np.random.default_rng(args.seed)
    if args.quick:
        sizes, big, seeds, wl, qubo_max_n, qaoa_seeds, pmax, maxiter = [6, 8], [], 2, ["hot", "cool"], 8, 1, 1, 40
    else:
        sizes, big, seeds, wl, qubo_max_n, qaoa_seeds, pmax, maxiter = [6, 8, 12, 16], [24, 32], 5, list(WORKLOADS), 12, 2, args.pmax, 60
    qaoa_cfg = {"pmax": pmax, "maxiter": maxiter, "shots": args.shots}
    rows = []
    for w in wl:
        K, th, wf = WORKLOADS[w]
        for n in sizes + big:
            for s in range(seeds):
                b = make_batch(n, K, th, rng, write_frac=wf, name=f"{w}-n{n}-s{s}")
                row = {"workload": w, "n": n, "seed": s, "stats": b.stats(), "policies": {}}
                has_exact = n <= 16
                if has_exact:
                    oe, ie = exact(b); opt = aborts(b, oe)[0]; row["exact"] = {"aborts": opt, "time_s": ie["time_s"], "subsets": ie["checked"]}
                else:
                    opt = None
                for label, fn in (("fifo", fifo), ("writers_last", writers_last), ("greedy_fvs", greedy_fvs)):
                    t1 = time.perf_counter(); o = fn(b); dt = time.perf_counter() - t1; a = aborts(b, o)[0]
                    row["policies"][label] = {"aborts": a, "abort_rate": a / n, "excess": (a - opt) if opt is not None else None, "time_s": dt, "violations": violations(b.graph(), o)}
                tp = two_phase_locking(b, rng); row["two_pl"] = tp
                row["rounds"] = {label: rounds_until_all_commit(b, fn) for label, fn in (("fifo", fifo), ("greedy_fvs", greedy_fvs))}
                if has_exact:
                    row["rounds"]["exact"] = rounds_until_all_commit(b, lambda sb: exact(sb)[0])
                if n <= qubo_max_n:
                    row["qubo"] = {}
                    for enc in ("linear", "fvs"):
                        q, meta = build_qubo(b, enc)
                        t1 = time.perf_counter(); e, x = q.solve_sa(num_reads=100, seed=args.seed); t_sa = time.perf_counter() - t1
                        if enc == "linear":
                            o, ok = decode_linear(x, n); extra = {"violations": violations(b.graph(), o)}
                        else:
                            o, kept, ok = decode_fvs(x, b); extra = {"kept": len(kept), "energy_is_optimal": bool(opt is not None and abs(e + (n - opt)) < 1e-9)}
                        a = aborts(b, o)[0]
                        row["qubo"][enc] = {"n_vars": meta["n_vars"], "energy": float(e), "valid": ok, "aborts": a, "excess": (a - opt) if opt is not None else None, "time_s": t_sa, **extra}
                    if n <= 8:
                        row["audit"] = audit_linear(b, None, opt)
                rows.append(row)
                pol = row["policies"]; qs = ""
                if "qubo" in row:
                    qs = " | SA lin=" + f"{row['qubo']['linear']['aborts']}{'' if row['qubo']['linear']['valid'] else '!'} fvs={row['qubo']['fvs']['aborts']}{'' if row['qubo']['fvs']['valid'] else '!'}"
                au = f" | audit rho={row['audit']['spearman_violations_vs_aborts']:.2f} proxy_opt={row['audit']['proxy_argmin_is_optimal']}" if "audit" in row else ""
                print(f"{w:11s} n={n:2d} s={s} edges={row['stats']['n_edges']:3d} | opt={opt} fifo={pol['fifo']['aborts']} wl={pol['writers_last']['aborts']} gfvs={pol['greedy_fvs']['aborts']} | 2PL ab={tp['aborts']} waits={tp['waits']} mk={tp['makespan']} | rounds fifo={row['rounds']['fifo']['rounds']}/{row['rounds']['fifo']['executions']} gfvs={row['rounds']['greedy_fvs']['rounds']}/{row['rounds']['greedy_fvs']['executions']}{qs}{au}", flush=True)
    # ---------------------------------------------------------------- QAOA on n = 4 (16 qubits), both encodings
    qaoa_rows = []
    for w in wl:
        K, th, wf = WORKLOADS[w]
        for s in range(qaoa_seeds):
            b = make_batch(4, K, th, rng, write_frac=wf, name=f"{w}-n4-s{s}")
            oe, _ = exact(b); opt = aborts(b, oe)[0]; og = greedy_fvs(b)
            if b.graph().number_of_edges() == 0:
                continue
            r = {"workload": w, "seed": s, "opt": opt, "n_edges": b.graph().number_of_edges(), "configs": {}}
            for enc in ("linear", "fvs"):
                q, meta = build_qubo(b, enc); H = q.to_hamiltonian()
                warm = np.full(16, 0.1)
                for p, v in enumerate(og):
                    if enc == "linear" or v in set(og[:4 - opt]):
                        warm[v * 4 + p] = 0.9
                for pp in range(1, pmax + 1):
                    for label, wv in (("uniform", None), ("warm", warm)):
                        t1 = time.perf_counter()
                        ang, e_opt, nfev, _ = optimize(be, H, pp, transfer_init(pp), warm=wv, maxiter=maxiter)
                        st = sample_stats(be, H, ang, pp, warm=wv, shots=args.shots); counts = st["counts"]
                        valid = 0; opt_hits = 0
                        for bits, cnt in counts.items():
                            x = np.array([int(c) for c in bits])
                            o, ok = decode_linear(x, 4) if enc == "linear" else decode_fvs(x, b)[0::2]
                            if ok:
                                valid += cnt
                                if aborts(b, o)[0] == opt:
                                    opt_hits += cnt
                        best_bits = min(counts, key=lambda bb: H.energy_of_bitstring(bb)); x = np.array([int(c) for c in best_bits])
                        o, ok = decode_linear(x, 4) if enc == "linear" else decode_fvs(x, b)[0::2]
                        r["configs"][f"{enc}_p{pp}_{label}"] = {"p_valid": valid / args.shots, "p_optimal": opt_hits / args.shots, "best_valid": bool(ok), "aborts": aborts(b, o)[0],
                                                                "excess": aborts(b, o)[0] - opt, "nfev": nfev, "time_s": time.perf_counter() - t1}
            qaoa_rows.append(r)
            print(f"QAOA {w:11s} s={s} opt={opt} edges={r['n_edges']} " + " ".join(f"{k}={v['excess']}/{v['p_valid']:.2f}" for k, v in r["configs"].items()), flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {}
    for w in wl:
        for n in sizes + big:
            rs = [r for r in rows if r["workload"] == w and r["n"] == n]
            a = {"n_batches": len(rs), "edges_mean": float(np.mean([r["stats"]["n_edges"] for r in rs])), "density_mean": float(np.mean([r["stats"]["density"] for r in rs]))}
            if "exact" in rs[0]:
                a["exact"] = {"abort_rate_mean": float(np.mean([r["exact"]["aborts"] / n for r in rs])), "time_mean_s": float(np.mean([r["exact"]["time_s"] for r in rs])), "time_max_s": float(max(r["exact"]["time_s"] for r in rs))}
            for pol in ("fifo", "writers_last", "greedy_fvs"):
                vals = [r["policies"][pol]["abort_rate"] for r in rs]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
                a[pol] = {"abort_rate_mean": mean, "ci_lo": lo, "ci_hi": hi, "time_mean_s": float(np.mean([r["policies"][pol]["time_s"] for r in rs]))}
                if "exact" in rs[0]:
                    a[pol]["excess_mean"] = float(np.mean([r["policies"][pol]["excess"] for r in rs])); a[pol]["optimal_frac"] = float(np.mean([r["policies"][pol]["excess"] == 0 for r in rs]))
            a["two_pl"] = {k: float(np.mean([r["two_pl"][k] for r in rs])) for k in ("aborts", "waits", "makespan")}
            a["two_pl"]["abort_rate_mean"] = a["two_pl"]["aborts"] / n
            a["rounds"] = {pol: {"rounds_mean": float(np.mean([r["rounds"][pol]["rounds"] for r in rs])), "executions_per_txn": float(np.mean([r["rounds"][pol]["executions"] / n for r in rs]))}
                           for pol in rs[0]["rounds"]}
            if "qubo" in rs[0]:
                a["qubo"] = {}
                for enc in ("linear", "fvs"):
                    qs = [r["qubo"][enc] for r in rs]
                    a["qubo"][enc] = {"n_vars": qs[0]["n_vars"], "valid_frac": float(np.mean([x["valid"] for x in qs])), "abort_rate_mean": float(np.mean([x["aborts"] / n for x in qs])),
                                      "excess_mean": float(np.mean([x["excess"] for x in qs])) if qs[0]["excess"] is not None else None,
                                      "optimal_frac": float(np.mean([x["excess"] == 0 for x in qs])) if qs[0]["excess"] is not None else None, "time_mean_s": float(np.mean([x["time_s"] for x in qs]))}
                    if enc == "fvs":
                        a["qubo"][enc]["energy_optimal_frac"] = float(np.mean([x["energy_is_optimal"] for x in qs]))
            au = [r["audit"] for r in rs if r.get("audit")]
            if au:
                a["audit"] = {"n": len(au), "spearman_mean": float(np.mean([x["spearman_violations_vs_aborts"] for x in au])), "spearman_min": float(min(x["spearman_violations_vs_aborts"] for x in au)),
                              "proxy_argmin_optimal_frac": float(np.mean([x["proxy_argmin_is_optimal"] for x in au])), "proxy_argmin_excess_mean": float(np.mean([x["proxy_argmin_aborts"] - x["min_aborts"] for x in au])),
                              "frac_orders_optimal_mean": float(np.mean([x["frac_orders_optimal"] for x in au]))}
            agg[f"{w}_n{n}"] = a
    if qaoa_rows:
        agg["qaoa_n4"] = {"n": len(qaoa_rows), "opt_mean": float(np.mean([r["opt"] for r in qaoa_rows]))}
        for key in qaoa_rows[0]["configs"]:
            agg["qaoa_n4"][key] = {"p_valid_mean": float(np.mean([r["configs"][key]["p_valid"] for r in qaoa_rows])), "p_optimal_mean": float(np.mean([r["configs"][key]["p_optimal"] for r in qaoa_rows])),
                                   "excess_mean": float(np.mean([r["configs"][key]["excess"] for r in qaoa_rows])), "optimal_frac": float(np.mean([r["configs"][key]["excess"] == 0 for r in qaoa_rows]))}
    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(wl), figsize=(4 * len(wl), 3.6), squeeze=False)
    for ax, w in zip(axes[0], wl):
        ns = sizes + big
        for pol, st in (("fifo", "k:x"), ("writers_last", "k--v"), ("greedy_fvs", "g-o")):
            ax.plot(ns, [agg[f"{w}_n{n}"][pol]["abort_rate_mean"] for n in ns], st, label=pol)
        ax.plot(sizes, [agg[f"{w}_n{n}"]["exact"]["abort_rate_mean"] for n in sizes], "r-s", label="exact (min FVS)")
        ax.plot(ns, [agg[f"{w}_n{n}"]["two_pl"]["abort_rate_mean"] for n in ns], "b-.d", label="2PL deadlock aborts")
        ax.set_title(w); ax.set_xlabel("batch size n"); ax.set_ylabel("abort rate"); ax.grid(alpha=.3); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "abort_rate_vs_n.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ns = sizes
    for w, c in zip(wl, plt.cm.tab10.colors):
        ax.plot(ns, [agg[f"{w}_n{n}"]["rounds"]["fifo"]["executions_per_txn"] for n in ns], ":", color=c)
        ax.plot(ns, [agg[f"{w}_n{n}"]["rounds"]["exact"]["executions_per_txn"] for n in ns], "-", color=c, label=f"{w} (dotted: FIFO, solid: exact)")
    ax.set_xlabel("batch size n"); ax.set_ylabel("executions per transaction until commit"); ax.grid(alpha=.3); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "iterative_rounds.png", dpi=150); plt.close(fig)
    au = [r["audit"]["spearman_violations_vs_aborts"] for r in rows if r.get("audit")]
    if au:
        fig, ax = plt.subplots(figsize=(5, 3.4)); ax.hist(au, bins=12); ax.set_xlabel("Spearman(proxy violations, true aborts) over all n! orders"); ax.set_ylabel("batches"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "proxy_correlation.png", dpi=150); plt.close(fig)
    write_results(args.out, {"workloads": {w: WORKLOADS[w] for w in wl}, "sizes": sizes, "big": big, "seeds": seeds, "qubo_max_n": qubo_max_n, "qaoa": qaoa_cfg, "sa_reads": 100},
                  agg, be.name, args.seed, t0, extra={"batches": rows, "qaoa": qaoa_rows})


if __name__ == "__main__":
    main()
