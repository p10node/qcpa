"""LLVM phase ordering as a permutation QUBO: exhaustive tables over k! pass orders (real `opt` runs), quadratic
surrogates (precedence / position) and their QUBO minimisers vs random search, GA, hill climbing and the default
O2 order under equal evaluation budgets; QAOA on the k = 4 sub-problem. See README."""
from __future__ import annotations
import itertools
import math
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from phaseq.common import parse_args, write_results
from phaseq.llvm import compile_all, Evaluator, llvm_available
from phaseq.surrogate import fit, argmin_surrogate, r2, spearman, predict
from phaseq.qubo_model import build_qubo, decode, perm_to_x
from phaseq.search import random_search, genetic, hill_climb
from phaseq.qaoa import optimize, transfer_init, sample_stats

IC = "instcombine<no-verify-fixpoint>"
PASSES_FULL = (IC, "gvn", "simplifycfg", "loop(loop-rotate)", "loop-mssa(licm)", "early-cse")
DEFAULT_ORDER_FULL = ("early-cse", "simplifycfg", IC, "loop(loop-rotate)", "loop-mssa(licm)", "gvn")   # relative order in LLVM's O2 function pipeline
PASSES_QUICK = (IC, "gvn", "simplifycfg", "loop(loop-rotate)", "loop-mssa(licm)")
DEFAULT_ORDER_QUICK = ("simplifycfg", IC, "loop(loop-rotate)", "loop-mssa(licm)", "gvn")
PASSES_QAOA = (IC, "gvn", "simplifycfg", "loop-mssa(licm)")
DEFAULT_ORDER_QAOA = ("simplifycfg", IC, "loop-mssa(licm)", "gvn")


def ratio(opt, val):
    return opt / val if val > 0 else 1.0


def table_for(ev: Evaluator, prog: str, passes: tuple) -> dict[tuple, int]:
    k = len(passes)
    return {p: ev.cost(prog, tuple(passes[i] for i in p)) for p in itertools.permutations(range(k))}


def surrogate_block(table: dict, k: int, model: str, train_perms: list, opt: float) -> dict:
    train = {p: table[p] for p in train_perms}
    th = fit(train, k, model)
    pm = argmin_surrogate(th, k, model)
    out = {"model": model, "n_train": len(train), "argmin_cost": table[pm], "ratio": ratio(opt, table[pm]),
           "r2_train": r2(th, train, k, model), "r2_all": r2(th, table, k, model), "spearman_all": spearman(th, table, k, model),
           "best_seen_ratio": ratio(opt, min(train.values()))}
    return out, th


def main():
    args = parse_args("LLVM phase ordering QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2), p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    names = compile_all()
    ev = Evaluator(use_cache=True)
    if args.quick:
        passes, default = PASSES_QUICK, DEFAULT_ORDER_QUICK; names = names[:4]; budgets = [20, 60]; seeds = 2; pmax, maxiter = 1, 40
    else:
        passes, default = PASSES_FULL, DEFAULT_ORDER_FULL; budgets = [20, 60, 120, 360]; seeds = 3; pmax, maxiter = args.pmax, 60
    k = len(passes); default_perm = tuple(passes.index(p) for p in default)
    qaoa_cfg = {"pmax": pmax, "maxiter": maxiter, "shots": args.shots}
    rows = []
    for prog in names:
        tt = time.perf_counter(); calls0 = ev.calls
        table = table_for(ev, prog, passes); t_table = time.perf_counter() - tt
        vals = np.array(list(table.values()), float); opt = float(vals.min())
        row = {"program": prog, "k": k, "n_orders": len(table), "O0": ev.baseline(prog), "O2_full_pipeline": ev.o2(prog), "opt": opt, "worst": float(vals.max()),
               "mean": float(vals.mean()), "spread": float(vals.max() / opt), "n_optimal_orders": int((vals == opt).sum()),
               "frac_optimal_orders": float((vals == opt).mean()), "default": {"cost": table[default_perm], "ratio": ratio(opt, table[default_perm])},
               "table_time_s": t_table, "opt_calls": ev.calls - calls0, "budgets": {}, "surrogate_full": {}, "qubo": {}}
        cost = lambda p: table[p]
        # full-table surrogates: the best a quadratic model can do (proxy audit)
        for model in ("precedence", "position"):
            sb, th = surrogate_block(table, k, model, list(table), opt); row["surrogate_full"][model] = sb
            if model == "precedence":
                q, meta = build_qubo(th, k, model)
                t1 = time.perf_counter(); e, x = q.solve_sa(num_reads=100, seed=args.seed); t_sa = time.perf_counter() - t1
                perm, ok = decode(x, k)
                # SA over the exact surrogate: does the one-hot QUBO reproduce the surrogate argmin?
                row["qubo"] = {"n_vars": meta["n_vars"], "A": meta["A"], "n_quadratic": meta["n_quadratic"], "sa_energy": float(e), "sa_valid": ok,
                               "sa_perm_cost": table[perm], "sa_ratio": ratio(opt, table[perm]), "sa_surrogate_argmin_cost": sb["argmin_cost"], "time_s": t_sa}
        # budgeted comparison
        for B in budgets:
            B = min(B, len(table))
            rb = {"random": [], "ga": [], "hill": [], "precedence": [], "position": []}
            for s in range(seeds):
                r = np.random.default_rng(1000 * args.seed + 17 * s + B)
                p, v, n = random_search(cost, k, B, r); rb["random"].append(ratio(opt, v))
                p, v, n = genetic(cost, k, B, r, init=default_perm); rb["ga"].append(ratio(opt, v))
                p, v, n = hill_climb(cost, k, default_perm, B); rb["hill"].append(ratio(opt, v))
                perms = list({tuple(int(v) for v in r.permutation(k)) for _ in range(3 * B)})[:B - 1] + [default_perm]
                for model in ("precedence", "position"):
                    sbk, _ = surrogate_block(table, k, model, perms, opt); rb[model].append(sbk)
            row["budgets"][str(B)] = {"random": {"ratio_mean": float(np.mean(rb["random"]))}, "ga": {"ratio_mean": float(np.mean(rb["ga"]))},
                                      "hill": {"ratio_mean": float(np.mean(rb["hill"]))},
                                      **{m: {"ratio_mean": float(np.mean([x["ratio"] for x in rb[m]])), "r2_all_mean": float(np.mean([x["r2_all"] for x in rb[m]])),
                                             "spearman_mean": float(np.mean([x["spearman_all"] for x in rb[m]])), "best_seen_ratio_mean": float(np.mean([x["best_seen_ratio"] for x in rb[m]]))}
                                         for m in ("precedence", "position")}}
        # QAOA on the k = 4 sub-problem (16 qubits)
        t4 = table_for(ev, prog, PASSES_QAOA); k4 = 4; opt4 = min(t4.values())
        d4 = tuple(PASSES_QAOA.index(p) for p in DEFAULT_ORDER_QAOA)
        sb4, th4 = surrogate_block(t4, k4, "precedence", list(t4), opt4)
        q4, meta4 = build_qubo(th4, k4, "precedence"); H = q4.to_hamiltonian()
        warm = np.where(perm_to_x(d4, k4) == 1, 0.9, 0.1)
        row["qaoa"] = {"k": k4, "n_vars": meta4["n_vars"], "opt": opt4, "n_optimal_orders": int(sum(1 for v in t4.values() if v == opt4)), "default_ratio": ratio(opt4, t4[d4]),
                       "surrogate_r2": sb4["r2_all"], "surrogate_argmin_ratio": sb4["ratio"], "configs": {}}
        for p in range(1, pmax + 1):
            for label, wv in (("uniform", None), ("warm", warm)):
                t1 = time.perf_counter()
                ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=maxiter)
                st = sample_stats(be, H, ang, p, warm=wv, shots=args.shots); counts = st["counts"]
                valid = 0; opt_hits = 0
                for b, cnt in counts.items():
                    perm, ok = decode(np.array([int(ch) for ch in b]), k4)
                    if ok:
                        valid += cnt
                        if t4[perm] == opt4:
                            opt_hits += cnt
                best_bits = min(counts, key=lambda b: H.energy_of_bitstring(b)); perm, ok = decode(np.array([int(ch) for ch in best_bits]), k4)
                row["qaoa"]["configs"][f"p{p}_{label}"] = {"p_valid": valid / args.shots, "p_optimal": opt_hits / args.shots, "best_sample_valid": ok,
                                                           "ratio": ratio(opt4, t4[perm]), "nfev": nfev, "time_s": time.perf_counter() - t1}
        rows.append(row)
        b = row["budgets"][str(budgets[0])]
        print(f"{prog:13s} O0={row['O0']:3d} opt={opt:4.0f} worst={row['worst']:4.0f} spread={row['spread']:.2f} n_opt={row['n_optimal_orders']:3d}/{len(table)} default={row['default']['ratio']:.3f} | "
              f"full-surrogate prec R2={row['surrogate_full']['precedence']['r2_all']:.2f} argmin={row['surrogate_full']['precedence']['ratio']:.3f} pos R2={row['surrogate_full']['position']['r2_all']:.2f} argmin={row['surrogate_full']['position']['ratio']:.3f} | "
              f"SA-QUBO valid={row['qubo']['sa_valid']} {row['qubo']['sa_ratio']:.3f} | B={budgets[0]}: rand={b['random']['ratio_mean']:.3f} ga={b['ga']['ratio_mean']:.3f} hill={b['hill']['ratio_mean']:.3f} prec={b['precedence']['ratio_mean']:.3f} pos={b['position']['ratio_mean']:.3f} | "
              f"qaoa k=4: " + ",".join(f"{kk}={v['ratio']:.2f}/{v['p_valid']:.2f}" for kk, v in row["qaoa"]["configs"].items()) + f" ({t_table:.0f}s table, {row['opt_calls']} opt calls)", flush=True)
    ev.save()

    # ---------------------------------------------------------------- cross-program: is there a universal order?
    tables = {r["program"]: table_for(ev, r["program"], passes) for r in rows}
    opts = {p: min(t.values()) for p, t in tables.items()}
    perms = list(next(iter(tables.values())))
    def mean_ratio(perm, progs):
        return float(np.mean([ratio(opts[p], tables[p][perm]) for p in progs]))
    consensus = max(perms, key=lambda pm: mean_ratio(pm, list(tables)))
    loo = []
    for p in tables:
        others = [q for q in tables if q != p]
        c = max(perms, key=lambda pm: mean_ratio(pm, others))
        loo.append(ratio(opts[p], tables[p][c]))
    cross = {"consensus_order": [passes[i] for i in consensus], "consensus_mean_ratio": mean_ratio(consensus, list(tables)),
             "consensus_optimal_frac": float(np.mean([tables[p][consensus] == opts[p] for p in tables])),
             "leave_one_out_ratio_mean": float(np.mean(loo)), "leave_one_out_optimal_frac": float(np.mean([abs(v - 1) < 1e-9 for v in loo])),
             "default_mean_ratio": mean_ratio(default_perm, list(tables)), "default_optimal_frac": float(np.mean([tables[p][default_perm] == opts[p] for p in tables]))}
    print("CROSS", cross, flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {"n_programs": len(rows), "k": k, "n_orders": math.factorial(k),
           "spread_mean": float(np.mean([r["spread"] for r in rows])), "spread_max": float(max(r["spread"] for r in rows)),
           "frac_optimal_orders_mean": float(np.mean([r["frac_optimal_orders"] for r in rows])),
           "default_ratio_mean": float(np.mean([r["default"]["ratio"] for r in rows])), "default_optimal_frac": float(np.mean([r["default"]["ratio"] > 1 - 1e-9 for r in rows])),
           "O2_vs_opt_mean": float(np.mean([r["O2_full_pipeline"] / r["opt"] for r in rows])),
           "table_time_mean_s": float(np.mean([r["table_time_s"] for r in rows])), "opt_calls_total": int(sum(r["opt_calls"] for r in rows))}
    for model in ("precedence", "position"):
        vals = [r["surrogate_full"][model]["ratio"] for r in rows]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
        agg[f"surrogate_full_{model}"] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([v > 1 - 1e-9 for v in vals])),
                                          "r2_mean": float(np.mean([r["surrogate_full"][model]["r2_all"] for r in rows])), "r2_min": float(min(r["surrogate_full"][model]["r2_all"] for r in rows)),
                                          "spearman_mean": float(np.mean([r["surrogate_full"][model]["spearman_all"] for r in rows]))}
    agg["qubo_sa"] = {"valid_frac": float(np.mean([r["qubo"]["sa_valid"] for r in rows])), "ratio_mean": float(np.mean([r["qubo"]["sa_ratio"] for r in rows])),
                      "matches_surrogate_argmin_frac": float(np.mean([r["qubo"]["sa_perm_cost"] == r["qubo"]["sa_surrogate_argmin_cost"] for r in rows])),
                      "n_vars": k * k, "time_mean_s": float(np.mean([r["qubo"]["time_s"] for r in rows]))}
    agg["budgets"] = {}
    for B in rows[0]["budgets"]:
        agg["budgets"][B] = {m: {"ratio_mean": float(np.mean([r["budgets"][B][m]["ratio_mean"] for r in rows])), "optimal_frac": float(np.mean([r["budgets"][B][m]["ratio_mean"] > 1 - 1e-9 for r in rows]))}
                             for m in ("random", "ga", "hill", "precedence", "position")}
        for m in ("precedence", "position"):
            agg["budgets"][B][m]["r2_all_mean"] = float(np.mean([r["budgets"][B][m]["r2_all_mean"] for r in rows]))
            agg["budgets"][B][m]["best_seen_ratio_mean"] = float(np.mean([r["budgets"][B][m]["best_seen_ratio_mean"] for r in rows]))
    qa = [r["qaoa"] for r in rows]
    agg["qaoa"] = {"k": 4, "n_vars": 16, "default_ratio_mean": float(np.mean([x["default_ratio"] for x in qa])), "surrogate_r2_mean": float(np.mean([x["surrogate_r2"] for x in qa])),
                   "surrogate_argmin_ratio_mean": float(np.mean([x["surrogate_argmin_ratio"] for x in qa])), "frac_optimal_orders_mean": float(np.mean([x["n_optimal_orders"] / 24 for x in qa]))}
    for key in qa[0]["configs"]:
        agg["qaoa"][key] = {"ratio_mean": float(np.mean([x["configs"][key]["ratio"] for x in qa])), "p_valid_mean": float(np.mean([x["configs"][key]["p_valid"] for x in qa])),
                            "p_optimal_mean": float(np.mean([x["configs"][key]["p_optimal"] for x in qa])), "optimal_frac": float(np.mean([x["configs"][key]["ratio"] > 1 - 1e-9 for x in qa]))}
    agg["cross_program"] = cross

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    Bs = [int(b) for b in agg["budgets"]]
    for m, st in (("random", "k:x"), ("ga", "k--v"), ("hill", "k-.d"), ("precedence", "b-o"), ("position", "c-s")):
        ax.plot(Bs, [agg["budgets"][str(B)][m]["ratio_mean"] for B in Bs], st, label=m if m not in ("precedence", "position") else f"{m} surrogate argmin")
    ax.axhline(agg["default_ratio_mean"], color="r", ls=":", label="default O2 order")
    ax.set_xscale("log"); ax.set_xlabel("evaluation budget (opt runs)"); ax.set_ylabel("OPT / cost (mean over programs)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "ratio_vs_budget.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = np.arange(len(rows))
    ax.bar(xs - 0.2, [r["spread"] for r in rows], 0.4, label="worst / best order")
    ax.bar(xs + 0.2, [1 / r["default"]["ratio"] for r in rows], 0.4, label="default / best")
    ax.set_xticks(xs); ax.set_xticklabels([r["program"] for r in rows], rotation=45, fontsize=7); ax.set_ylabel("instruction-count ratio"); ax.axhline(1, color="k", lw=.5); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "order_sensitivity.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for r, c in zip(rows, plt.cm.tab20.colors):
        t = table_for(ev, r["program"], passes); v = np.sort(np.array(list(t.values()), float) / r["opt"])
        ax.plot(np.linspace(0, 1, len(v)), v, color=c, lw=1, label=r["program"])
    ax.set_xlabel("fraction of orders"); ax.set_ylabel("cost / OPT"); ax.grid(alpha=.3); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(out / "cost_distribution.png", dpi=150); plt.close(fig)
    write_results(args.out, {"passes": list(passes), "default_order": list(default), "k": k, "budgets": budgets, "seeds_per_budget": seeds, "qaoa": qaoa_cfg,
                             "qaoa_passes": list(PASSES_QAOA), "sa_reads": 100, "prefix": list(ev.prefix), "llvm_available": llvm_available(), "programs": names},
                  agg, be.name, args.seed, t0, extra={"programs": rows})


if __name__ == "__main__":
    main()
