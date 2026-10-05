"""Cold-start seed-item selection: greedy / popularity / local search / exact max-coverage ILP vs the second-order
inclusion-exclusion QUBO solved by SA, SB and QAOA; surrogate audit; extreme-value estimation of the QUBO optimum from
sampler restarts. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from coldq.common import parse_args, write_results
from coldq.model import make_instance
from coldq.solvers import greedy, popularity, random_set, exact_ilp, local_search, enumerate_optimum, sb_minimize, evt_estimate
from coldq.qubo_model import build_qubo, decode, raw_set, audit
from coldq.qaoa import optimize, transfer_init, sample_stats


def main():
    args = parse_args("Cold-start item-set QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2), p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter(); be = get_backend(args.backend, seed=args.seed); rng = np.random.default_rng(args.seed)
    if args.quick:
        configs, seeds, U, ls_iters, evt_R, pmax, maxiter = [(16, 4), (40, 5)], 1, 1000, 200, 100, 1, 40
    else:
        configs, seeds, U, ls_iters, evt_R, pmax, maxiter = [(16, 4), (40, 5), (100, 10), (200, 10)], 3, 2000, 500, 500, args.pmax, 60
    rows = []
    for I, k in configs:
        for s in range(seeds):
            inst = make_instance(U, I, k, rng, name=f"I{I}_k{k}_s{s}")
            row = {"name": inst.name, "I": I, "k": k, "seed": s, "stats": inst.stats(), "methods": {}}
            ex, ie = exact_ilp(inst); opt = inst.coverage(ex); row["exact"] = {"coverage": opt, "time_s": ie["time_s"], "optimal": ie["optimal"], "diversity": inst.diversity(ex)}
            en = enumerate_optimum(inst) if I <= 16 else None
            if en:
                row["enumeration"] = {"coverage": en[0], "matches_ilp": abs(en[0] - opt) < 1e-9}
            for label, fn in (("greedy", lambda: greedy(inst)), ("popularity", lambda: popularity(inst)), ("random", lambda: (random_set(inst, rng), {"time_s": 0.0}))):
                S, info = fn(); row["methods"][label] = {"coverage": inst.coverage(S), "ratio": inst.coverage(S) / opt, "diversity": inst.diversity(S), "time_s": info["time_s"]}
            S, info = local_search(inst, greedy(inst)[0], rng, iters=ls_iters); row["methods"]["local_search"] = {"coverage": inst.coverage(S), "ratio": inst.coverage(S) / opt, "diversity": inst.diversity(S), "time_s": info["time_s"] + row["methods"]["greedy"]["time_s"]}
            q, meta = build_qubo(inst); row["qubo"] = {"n_vars": meta["n_vars"], "A": meta["A"]}
            # SA
            t1 = time.perf_counter(); e, x = q.solve_sa(num_reads=100, seed=args.seed); t_sa = time.perf_counter() - t1
            raw = raw_set(x); S, ok = decode(x, inst)
            row["methods"]["sa_qubo"] = {"coverage": inst.coverage(S), "ratio": inst.coverage(S) / opt, "diversity": inst.diversity(S), "time_s": t_sa, "raw_valid": ok,
                                         "raw_ratio": inst.coverage(raw) / opt if ok else None, "energy": float(e)}
            # SB (also the EVT sample)
            r = sb_minimize(q.Q, q.offset, R=evt_R, n_steps=1000, seed=args.seed)
            raw = raw_set(r["x"]); S, ok = decode(r["x"], inst)
            valid = [i for i in range(evt_R) if len(raw_set(r["all_x"][i])) == inst.k]
            row["methods"]["sb_qubo"] = {"coverage": inst.coverage(S), "ratio": inst.coverage(S) / opt, "diversity": inst.diversity(S), "time_s": r["time_s"], "raw_valid": ok,
                                         "raw_ratio": inst.coverage(raw) / opt if ok else None, "energy": r["energy"], "frac_trajectories_valid": len(valid) / evt_R,
                                         "frac_trajectories_optimal_coverage": float(np.mean([abs(inst.coverage(raw_set(r["all_x"][i])) - opt) < 1e-9 for i in valid])) if valid else 0.0}
            # EVT on the sampler's own objective (QUBO energy of valid trajectories) against the exact QUBO minimum where available
            energies = r["all_energy"][valid] if valid else r["all_energy"]
            ev = evt_estimate(energies)
            ref_energy = None
            if I <= 22:
                ref_energy = float(q.to_hamiltonian().diagonal().min())
            else:
                e2, _ = q.solve_sa(num_reads=1000, seed=args.seed + 1); ref_energy = float(min(e2, r["energy"], e))
            ev.update({"reference_energy": ref_energy, "reference_kind": "exact" if I <= 22 else "best of 1000 SA reads",
                       "sample_min_gap": ev["sample_min"] - ref_energy, "dannenbring_gap": ev["dannenbring"] - ref_energy, "weibull_gap": ev["weibull_loc"] - ref_energy,
                       "range": float(np.ptp(energies))})
            row["evt"] = ev
            row["audit"] = audit(inst, q, opt, rng=rng)
            # QAOA at 16 qubits
            if I == 16:
                H = q.to_hamiltonian(); g = greedy(inst)[0]; warm = np.full(I, 0.1); warm[g] = 0.9
                row["qaoa"] = {}
                for p in range(1, pmax + 1):
                    for label, wv in (("uniform", None), ("warm", warm)):
                        t1 = time.perf_counter()
                        ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=maxiter)
                        st = sample_stats(be, H, ang, p, warm=wv, shots=args.shots); counts = st["counts"]
                        valid_c = 0; opt_hits = 0
                        for bits, cnt in counts.items():
                            Sb = [i for i, c in enumerate(bits) if c == "1"]
                            if len(Sb) == k:
                                valid_c += cnt
                                if abs(inst.coverage(Sb) - opt) < 1e-9:
                                    opt_hits += cnt
                        best_bits = min(counts, key=lambda bb: H.energy_of_bitstring(bb)); Sb, okb = decode(np.array([int(c) for c in best_bits]), inst)
                        row["qaoa"][f"p{p}_{label}"] = {"p_valid": valid_c / args.shots, "p_optimal": opt_hits / args.shots, "best_valid": okb, "ratio": inst.coverage(Sb) / opt, "nfev": nfev, "time_s": time.perf_counter() - t1}
            rows.append(row)
            m = row["methods"]; a = row["audit"]
            print(f"I={I:3d} k={k:2d} s={s} dens={row['stats']['density']:.3f} | opt={opt:.3f} ({ie['time_s']:.2f}s) greedy={m['greedy']['ratio']:.3f} pop={m['popularity']['ratio']:.3f} ls={m['local_search']['ratio']:.3f} rand={m['random']['ratio']:.2f} | "
                  f"SA raw={m['sa_qubo']['raw_ratio']} rep={m['sa_qubo']['ratio']:.3f} SB raw={m['sb_qubo']['raw_ratio']} rep={m['sb_qubo']['ratio']:.3f} valid_traj={m['sb_qubo']['frac_trajectories_valid']:.2f} | "
                  f"audit rho={a['spearman']:.2f} nb_rho={a['spearman_neighbourhood']:.2f} sur_argmax={a['surrogate_argmax_ratio']:.3f} | EVT gap sample={ev['sample_min_gap']:.3f} dann={ev['dannenbring_gap']:.3f} weib={ev['weibull_gap']:.3f} p_hit={ev['p_hit_sample_min']:.2f}"
                  + (" | qaoa " + " ".join(f"{kk}={v['ratio']:.2f}/{v['p_valid']:.2f}/{v['p_optimal']:.2f}" for kk, v in row["qaoa"].items()) if "qaoa" in row else ""), flush=True)
    # ---------------------------------------------------------------- aggregate
    agg = {}
    for I, k in configs:
        rs = [r for r in rows if r["I"] == I]
        a = {"n": len(rs), "k": k, "opt_mean": float(np.mean([r["exact"]["coverage"] for r in rs])), "exact_time_mean_s": float(np.mean([r["exact"]["time_s"] for r in rs])), "density_mean": float(np.mean([r["stats"]["density"] for r in rs]))}
        for mth in ("greedy", "popularity", "random", "local_search", "sa_qubo", "sb_qubo"):
            vals = [r["methods"][mth]["ratio"] for r in rs]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
            a[mth] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([v > 1 - 1e-9 for v in vals])), "diversity_mean": float(np.mean([r["methods"][mth]["diversity"] for r in rs])), "time_mean_s": float(np.mean([r["methods"][mth]["time_s"] for r in rs]))}
            if mth.endswith("qubo"):
                a[mth]["raw_valid_frac"] = float(np.mean([r["methods"][mth]["raw_valid"] for r in rs]))
                rv = [r["methods"][mth]["raw_ratio"] for r in rs if r["methods"][mth]["raw_ratio"] is not None]; a[mth]["raw_ratio_mean"] = float(np.mean(rv)) if rv else None
        a["sb_qubo"]["frac_trajectories_valid_mean"] = float(np.mean([r["methods"]["sb_qubo"]["frac_trajectories_valid"] for r in rs]))
        a["sb_qubo"]["frac_trajectories_optimal_mean"] = float(np.mean([r["methods"]["sb_qubo"]["frac_trajectories_optimal_coverage"] for r in rs]))
        a["exact_diversity_mean"] = float(np.mean([r["exact"]["diversity"] for r in rs]))
        a["audit"] = {key: float(np.mean([r["audit"][key] for r in rs])) for key in ("spearman", "spearman_neighbourhood", "surrogate_argmax_ratio", "neighbourhood_argmax_ratio", "surrogate_argmax_is_optimal", "frac_subsets_optimal")}
        if "global_argmin_is_optimal" in rs[0]["audit"]:
            a["audit"]["global_argmin_cardinality_ok_frac"] = float(np.mean([r["audit"]["global_argmin_cardinality_ok"] for r in rs])); a["audit"]["global_argmin_optimal_frac"] = float(np.mean([r["audit"]["global_argmin_is_optimal"] for r in rs]))
        a["evt"] = {key: float(np.mean([r["evt"][key] for r in rs])) for key in ("sample_min_gap", "dannenbring_gap", "weibull_gap", "p_hit_sample_min", "range")}
        a["evt"]["samples_for_99pct_median"] = float(np.median([r["evt"]["samples_for_99pct"] for r in rs if np.isfinite(r["evt"]["samples_for_99pct"])])) if any(np.isfinite(r["evt"]["samples_for_99pct"]) for r in rs) else None
        a["evt"]["reference_kind"] = rs[0]["evt"]["reference_kind"]
        if "qaoa" in rs[0]:
            a["qaoa"] = {key: {kk: float(np.mean([r["qaoa"][key][kk] for r in rs])) for kk in ("p_valid", "p_optimal", "ratio")} for key in rs[0]["qaoa"]}
        agg[f"I{I}_k{k}"] = a
    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    keys = list(agg); xs = np.arange(len(keys)); meths = ("popularity", "greedy", "local_search", "sa_qubo", "sb_qubo", "random")
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, mth in enumerate(meths):
        ax.bar(xs + (j - 2.5) * 0.13, [agg[k][mth]["ratio_mean"] for k in keys], 0.13, label=mth)
    ax.set_xticks(xs); ax.set_xticklabels(keys); ax.set_ylabel("coverage / OPT"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(out / "coverage_ratio.png", dpi=150); plt.close(fig)
    r0 = rows[-1]; inst = make_instance(U, r0["I"], r0["k"], np.random.default_rng(args.seed), name="fig")
    a_, o_ = inst.audiences(); rng2 = np.random.default_rng(1)
    subs = [tuple(rng2.choice(inst.I, inst.k, replace=False)) for _ in range(1500)]
    g = greedy(inst)[0]; nb = []
    for _ in range(500):
        T = list(g); i = int(rng2.integers(len(T))); j = int(rng2.integers(inst.I))
        if j not in T:
            T[i] = j; nb.append(tuple(T))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter([inst.surrogate(S) for S in subs], [inst.coverage(S) for S in subs], s=6, alpha=.4, label="random k-subsets")
    ax.scatter([inst.surrogate(S) for S in nb], [inst.coverage(S) for S in nb], s=6, alpha=.6, color="C3", label="1-swap neighbours of greedy")
    ax.set_xlabel("surrogate (2nd-order inclusion–exclusion)"); ax.set_ylabel("true coverage"); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_title(f"I = {inst.I}, k = {inst.k}")
    fig.tight_layout(); fig.savefig(out / "surrogate_vs_coverage.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, c in zip(keys, plt.cm.tab10.colors):
        r = [x for x in rows if f"I{x['I']}_k{x['k']}" == key][0]
        ax.bar([f"{key}\nsample min", f"{key}\nDannenbring", f"{key}\nWeibull loc"], [r["evt"]["sample_min_gap"], r["evt"]["dannenbring_gap"], r["evt"]["weibull_gap"]], color=c)
    ax.axhline(0, color="k", lw=.5); ax.set_ylabel("estimate − reference QUBO minimum"); ax.tick_params(axis="x", labelsize=6); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(out / "evt_estimates.png", dpi=150); plt.close(fig)
    write_results(args.out, {"configs": configs, "seeds": seeds, "U": U, "ls_iters": ls_iters, "sa_reads": 100, "sb": {"R": evt_R, "steps": 1000}, "qaoa": {"pmax": pmax, "maxiter": maxiter, "shots": args.shots},
                             "generator": {"C": 8, "zipf": 1.0, "density": 0.05}},
                  agg, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
