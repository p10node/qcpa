"""Wi-Fi channel/bandwidth assignment: first-fit, DSATUR-style greedy, local search, exact ILP vs one-hot QUBO by SA
and QAOA (2.4 GHz, 18 qubits), on synthetic office floors. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from wifiq.common import parse_args, write_results
from wifiq.model import floor_instance, enumerate_optimum
from wifiq.solvers import first_fit, dsatur_greedy, local_search, exact_ilp, random_assign
from wifiq.qubo_model import build_qubo, decode, audit
from wifiq.qaoa import optimize, transfer_init, sample_stats


def ratio(opt, val):
    return 1.0 if val <= 1e-12 and opt <= 1e-12 else (opt / val if val > 0 else 0.0)


def main():
    args = parse_args("Wi-Fi channel assignment QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2), p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter(); be = get_backend(args.backend, seed=args.seed); rng = np.random.default_rng(args.seed)
    if args.quick:
        sizes, seeds, S_by_n, ls_iters, milp_limit, pmax, maxiter, n24 = [6, 10, 20], 2, {6: 8, 10: 8, 20: 8}, 1000, 20.0, 1, 40, 2
    else:
        sizes, seeds, S_by_n, ls_iters, milp_limit, pmax, maxiter, n24 = [6, 10, 20, 40, 80], 5, {6: 8, 10: 8, 20: 8, 40: 12, 80: 12}, 3000, 60.0, args.pmax, 60, 5
    rows = []
    for n in sizes:
        for s in range(seeds):
            inst = floor_instance(n, rng, S=S_by_n[n], name=f"5ghz-n{n}-s{s}")
            row = {"name": inst.name, "n": n, "seed": s, "stats": inst.stats(), "methods": {}}
            ex, iex = exact_ilp(inst, time_limit=milp_limit) if n <= 40 else (None, None)
            ref = inst.interference(ex) if ex is not None else None
            row["exact"] = {"objective": ref, "time_s": iex["time_s"], "optimal": iex["optimal"], "n_binary": iex["n_binary"], "n_y": iex["n_y"]} if ex is not None else None
            en = enumerate_optimum(inst) if n <= 6 else None
            if en is not None:
                row["enumeration"] = {"objective": en[0], "matches_ilp": abs(en[0] - ref) < 1e-9}
            rnd = random_assign(inst, rng); row["methods"]["random"] = {"objective": inst.interference(rnd), "time_s": 0.0}
            ff, iff = first_fit(inst); row["methods"]["first_fit"] = {"objective": inst.interference(ff), "time_s": iff["time_s"]}
            ds, ids = dsatur_greedy(inst); row["methods"]["dsatur"] = {"objective": inst.interference(ds), "time_s": ids["time_s"]}
            ls, ils = local_search(inst, ds, rng, iters=ls_iters); row["methods"]["local_search"] = {"objective": inst.interference(ls), "time_s": ids["time_s"] + ils["time_s"]}
            q, var, meta = build_qubo(inst)
            t1 = time.perf_counter(); e, x = q.solve_sa(num_reads=100, seed=args.seed); tsa = time.perf_counter() - t1
            asg, ok = decode(x, var, inst)
            row["methods"]["sa_qubo"] = {"objective": inst.interference(asg), "time_s": tsa, "raw_valid": ok, "energy": float(e), "n_vars": meta["n_vars"], "n_quadratic": meta["n_quadratic"]}
            best = ref if ref is not None else min(v["objective"] for v in row["methods"].values())
            row["reference"] = "ilp" if ref is not None else "best_method"
            for v in row["methods"].values():
                v["ratio"] = ratio(best, v["objective"])
            if en is not None:
                row["audit"] = audit(inst, q, var, en[0])
            rows.append(row)
            m = row["methods"]
            print(f"n={n:2d} s={s} S={inst.S} edges={row['stats']['n_edges']:3d} opts={meta['n_vars']:3d} | ref={best:7.2f} ({row['reference']}{'' if row['exact'] is None else f', {iex["time_s"]:.1f}s, opt={iex["optimal"]}'}) "
                  f"rand={m['random']['ratio']:.2f} ff={m['first_fit']['ratio']:.2f} dsatur={m['dsatur']['ratio']:.3f} ls={m['local_search']['ratio']:.3f} SA={m['sa_qubo']['ratio']:.3f}{'' if m['sa_qubo']['raw_valid'] else '!'} ({tsa:.2f}s)"
                  + (f" | audit opt={row['audit']['global_argmin_is_optimal']}" if row.get("audit") else ""), flush=True)
    # ---------------------------------------------------------------- 2.4 GHz: 3 channels, 6 APs, 18 qubits, QAOA
    q24 = []
    for s in range(n24):
        inst = floor_instance(6, rng, band="2.4ghz", name=f"2.4ghz-n6-s{s}")
        opt, ass = enumerate_optimum(inst)
        if opt <= 1e-12 and s > 0:
            # trivially colourable floors are uninformative; densify by shrinking the floor
            inst = floor_instance(6, rng, band="2.4ghz", W=30.0, H=20.0, name=f"2.4ghz-n6-s{s}"); opt, ass = enumerate_optimum(inst)
        ds, _ = dsatur_greedy(inst); q, var, meta = build_qubo(inst); H = q.to_hamiltonian()
        warm = np.full(q.n, 0.1)
        for k, (i, a) in enumerate(var):
            if ds[i] == a:
                warm[k] = 0.9
        r = {"name": inst.name, "opt": opt, "dsatur": inst.interference(ds), "n_edges": inst.stats()["n_edges"], "audit": audit(inst, q, var, opt), "configs": {}}
        e, x = q.solve_sa(num_reads=100, seed=args.seed); asg, ok = decode(x, var, inst); r["sa"] = {"objective": inst.interference(asg), "valid": ok, "ratio": ratio(opt, inst.interference(asg))}
        for p in range(1, pmax + 1):
            for label, wv in (("uniform", None), ("warm", warm)):
                t1 = time.perf_counter()
                ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=maxiter)
                st = sample_stats(be, H, ang, p, warm=wv, shots=args.shots); counts = st["counts"]
                valid = 0; opt_hits = 0
                for bits, cnt in counts.items():
                    xb = np.array([int(c) for c in bits]); a2, ok2 = decode(xb, var, inst)
                    if ok2:
                        valid += cnt
                        if abs(inst.interference(a2) - opt) < 1e-9:
                            opt_hits += cnt
                best_bits = min(counts, key=lambda bb: H.energy_of_bitstring(bb)); a2, ok2 = decode(np.array([int(c) for c in best_bits]), var, inst)
                r["configs"][f"p{p}_{label}"] = {"p_valid": valid / args.shots, "p_optimal": opt_hits / args.shots, "best_valid": ok2, "objective": inst.interference(a2), "ratio": ratio(opt, inst.interference(a2)), "nfev": nfev, "time_s": time.perf_counter() - t1}
        q24.append(r)
        print(f"2.4GHz {inst.name} edges={r['n_edges']} opt={opt:.2f} dsatur={r['dsatur']:.2f} SA={r['sa']['ratio']:.2f} audit_opt={r['audit']['global_argmin_is_optimal']} " + " ".join(f"{k}={v['ratio']:.2f}/{v['p_valid']:.2f}/{v['p_optimal']:.2f}" for k, v in r["configs"].items()), flush=True)
    # ---------------------------------------------------------------- aggregate
    agg = {}
    for n in sizes:
        rs = [r for r in rows if r["n"] == n]
        a = {"n_instances": len(rs), "S": S_by_n[n], "edges_mean": float(np.mean([r["stats"]["n_edges"] for r in rs])), "mean_degree": float(np.mean([r["stats"]["mean_degree"] for r in rs])),
             "n_vars_mean": float(np.mean([r["methods"]["sa_qubo"]["n_vars"] for r in rs])), "reference": rs[0]["reference"]}
        if rs[0]["exact"]:
            a["exact"] = {"time_mean_s": float(np.mean([r["exact"]["time_s"] for r in rs])), "time_max_s": float(max(r["exact"]["time_s"] for r in rs)), "optimal_frac": float(np.mean([r["exact"]["optimal"] for r in rs])),
                          "objective_mean": float(np.mean([r["exact"]["objective"] for r in rs]))}
        for m in ("random", "first_fit", "dsatur", "local_search", "sa_qubo"):
            vals = [r["methods"][m]["ratio"] for r in rs]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
            a[m] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([v > 1 - 1e-9 for v in vals])), "time_mean_s": float(np.mean([r["methods"][m]["time_s"] for r in rs]))}
        a["sa_qubo"]["raw_valid_frac"] = float(np.mean([r["methods"]["sa_qubo"]["raw_valid"] for r in rs]))
        au = [r["audit"] for r in rs if r.get("audit")]
        if au:
            a["audit"] = {"n": len(au), "global_argmin_optimal_frac": float(np.mean([x["global_argmin_is_optimal"] for x in au]))}
        agg[f"n{n}"] = a
    if q24:
        agg["ghz24"] = {"n": len(q24), "opt_mean": float(np.mean([r["opt"] for r in q24])), "dsatur_ratio_mean": float(np.mean([ratio(r["opt"], r["dsatur"]) for r in q24])),
                        "sa_ratio_mean": float(np.mean([r["sa"]["ratio"] for r in q24])), "audit_optimal_frac": float(np.mean([r["audit"]["global_argmin_is_optimal"] for r in q24]))}
        for key in q24[0]["configs"]:
            agg["ghz24"][key] = {"ratio_mean": float(np.mean([r["configs"][key]["ratio"] for r in q24])), "p_valid_mean": float(np.mean([r["configs"][key]["p_valid"] for r in q24])),
                                 "p_optimal_mean": float(np.mean([r["configs"][key]["p_optimal"] for r in q24])), "optimal_frac": float(np.mean([r["configs"][key]["ratio"] > 1 - 1e-9 for r in q24]))}
    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, st in (("first_fit", "k:x"), ("dsatur", "k--v"), ("local_search", "g-o"), ("sa_qubo", "b-s")):
        ax.plot(sizes, [agg[f"n{n}"][m]["ratio_mean"] for n in sizes], st, label=m)
    ax.set_xlabel("access points n"); ax.set_ylabel("OPT / interference (ILP reference up to n = 40)"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "ratio_vs_n.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, st in (("dsatur", "k--v"), ("local_search", "g-o"), ("sa_qubo", "b-s")):
        ax.plot(sizes, [agg[f"n{n}"][m]["time_mean_s"] for n in sizes], st, label=m)
    if any("exact" in agg[f"n{n}"] for n in sizes):
        ax.plot([n for n in sizes if "exact" in agg[f"n{n}"]], [agg[f"n{n}"]["exact"]["time_mean_s"] for n in sizes if "exact" in agg[f"n{n}"]], "r-d", label="exact ILP")
    ax.set_yscale("log"); ax.set_xlabel("access points n"); ax.set_ylabel("time [s]"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "time_vs_n.png", dpi=150); plt.close(fig)
    inst = floor_instance(20, np.random.default_rng(args.seed), S=8); ds, _ = dsatur_greedy(inst)
    fig, ax = plt.subplots(figsize=(6, 4))
    cols = plt.cm.tab10.colors
    for i in range(inst.n):
        ax.scatter(inst.pos[i, 0], inst.pos[i, 1], s=40 * inst.widths[i], color=cols[int(ds[i]) % 10])
    for i in range(inst.n):
        for j in range(i + 1, inst.n):
            if inst.G[i, j] > 0:
                ax.plot(inst.pos[[i, j], 0], inst.pos[[i, j], 1], "-", color="gray", lw=2 * inst.G[i, j], alpha=.4)
    ax.set_title("20 APs, 60 × 40 m: DSATUR blocks (colour = start slot, size = width)"); ax.set_xlabel("m"); ax.set_ylabel("m")
    fig.tight_layout(); fig.savefig(out / "floor_example.png", dpi=150); plt.close(fig)
    write_results(args.out, {"sizes": sizes, "seeds": seeds, "S_by_n": S_by_n, "floor_m": [60, 40], "range_m": 25, "pathloss": {"d0": 10, "alpha": 3}, "width_probs": [0.3, 0.4, 0.3],
                             "ls_iters": ls_iters, "sa_reads": 100, "milp_time_limit_s": milp_limit, "qaoa": {"pmax": pmax, "maxiter": maxiter, "shots": args.shots}, "n_24ghz": n24},
                  agg, be.name, args.seed, t0, extra={"instances": rows, "ghz24": q24})


if __name__ == "__main__":
    main()
