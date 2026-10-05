"""Join ordering as a QUBO: QAOA / SA vs DP / GA / greedy, with cardinality-estimation noise. See README."""
from __future__ import annotations
import math
import time
import numpy as np
from scipy.stats import spearmanr

from qcore import get_backend
from qcore.stats import bootstrap_ci
from join_qubo.common import parse_args, write_results
from join_qubo.data import synthetic_query, job_like_query, c_out, all_orders_cost
from join_qubo.classical import dp_left_deep, brute_force, greedy, genetic
from join_qubo.qubo_model import build_qubo, order_to_x, x_to_order, repair
from join_qubo.qaoa import optimize, transfer_init, sample_stats, energy_fn


def ratio(q_true, order, opt_cost):
    return opt_cost / c_out(q_true, order)


VARIANTS = ("adjacency", "prefix_log")
METHODS = ("dp", "greedy", "ga", "sa_adjacency", "sa_prefix_log")


def solve_classical(q, seed):
    """All classical methods on query q (which may be the noisy view). Returns orders + both QUBOs."""
    out = {"times": {}}
    t0 = time.perf_counter(); _, out["dp"] = dp_left_deep(q); out["times"]["dp"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out["greedy"] = greedy(q); out["times"]["greedy"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out["ga"] = genetic(q, seed=seed); out["times"]["ga"] = time.perf_counter() - t0
    qubos = {}
    for v in VARIANTS:
        qubo = build_qubo(q, v); qubos[v] = qubo
        t0 = time.perf_counter(); e_sa, x_sa = qubo.solve_sa(num_reads=200, seed=seed); out["times"][f"sa_{v}"] = time.perf_counter() - t0
        dec = x_to_order(x_sa, q.n)
        out[f"sa_{v}_feasible"] = dec is not None
        out[f"sa_{v}"] = dec if dec is not None else repair(x_sa, q.n, np.random.default_rng(seed))
    return out, qubos


def control_seed(name: str) -> int:
    """Stable per-instance stream for the controls, so instances do not share one set of random draws
    (a permutation is a 24 / 65 536 event: one shared draw would make every instance see the same outcome)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def uniform_sampling_control(q, qubo, shots, seed):
    """Equal-budget control for the QAOA arm: `shots` bit-vectors drawn uniformly at random and pushed through
    the same pipeline (lowest-energy sample, decode or Hungarian repair). P(feasible) is n!/2^(n^2) exactly."""
    n = q.n; rng = np.random.default_rng([seed, control_seed(q.name)]); t0 = time.perf_counter()
    X = rng.integers(0, 2, size=(shots, qubo.n))
    energies = np.array([qubo.energy(x) for x in X])
    feas = float(np.mean([x_to_order(x, n) is not None for x in X]))
    xb = X[int(np.argmin(energies))]; dec = x_to_order(xb, n)
    order = dec if dec is not None else repair(xb, n, rng)
    return {"expectation_energy": float(energies.mean()), "nfev": 0, "p_feasible": feas,
            "p_feasible_exact": math.factorial(n) / 2 ** qubo.n, "best_sample_feasible": dec is not None,
            "order": order, "time_s": time.perf_counter() - t0}


def random_permutation_search(q, shots, seed, opt_cost):
    """The same sample budget spent directly in the feasible space: best C_out of min(shots, n!) random permutations."""
    n = q.n; rng = np.random.default_rng([seed, control_seed(q.name)]); k = min(shots, math.factorial(n))
    best = min(c_out(q, [int(v) for v in rng.permutation(n)]) for _ in range(k))
    return {"k": k, "cost_ratio": opt_cost / best}


def qaoa_arm(be, q, qubo, pmax, maxiter, shots, seed, warm_order):
    H = qubo.to_hamiltonian()
    n = q.n
    e_min_perm = None
    res = {}
    warm = np.where(order_to_x(warm_order, n) == 1, 0.9, 0.1).astype(float)
    for p in range(1, pmax + 1):
        for label, w in (("uniform", None), ("warm", warm)):
            t0 = time.perf_counter()
            x0 = transfer_init(p)
            ang, e_opt, nfev, _ = optimize(be, H, p, x0, warm=w, maxiter=maxiter)
            st = sample_stats(be, H, ang, p, warm=w, shots=shots)
            counts = st["counts"]
            feas = sum(c for b, c in counts.items() if x_to_order([int(ch) for ch in b], n) is not None) / shots
            best_bits = min(counts, key=lambda b: H.energy_of_bitstring(b))
            xb = np.array([int(ch) for ch in best_bits])
            dec = x_to_order(xb, n)
            order = dec if dec is not None else repair(xb, n, np.random.default_rng(seed))
            res[f"p{p}_{label}"] = {"expectation_energy": e_opt, "nfev": nfev, "p_feasible": feas,
                                    "best_sample_feasible": dec is not None, "order": order,
                                    "time_s": time.perf_counter() - t0}
    return res


def main():
    args = parse_args("Join ordering QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2),
                                                    p.add_argument("--shots", type=int, default=2000),
                                                    p.add_argument("--qaoa-max-n", type=int, default=4)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        n_values, kinds, seeds, sigmas, pmax, maxiter = [4], ["chain", "star"], [0, 1], [0.0, 1.0], 1, 40
    else:
        n_values, kinds, seeds, sigmas, pmax, maxiter = [4, 5, 6], ["chain", "star", "cycle"], list(range(5)), [0.0, 0.5, 1.0], args.pmax, 80
    queries = [synthetic_query(n, k, s) for n in n_values for k in kinds for s in seeds] + [job_like_query()]
    rows = []
    scatter = None
    for q in queries:
        n = q.n
        rng = np.random.default_rng(args.seed + 17)
        opt_cost, opt_order = dp_left_deep(q)
        bf_cost, _ = brute_force(q)
        assert abs(bf_cost - opt_cost) < 1e-6 * max(1.0, opt_cost), (q.name, bf_cost, opt_cost)
        cl, qubos = solve_classical(q, args.seed)
        # approximation quality of each QUBO on the feasible subspace (all n! permutations)
        perms = all_orders_cost(q)
        keys = list(perms)
        c_perm = np.array([perms[k] for k in keys])
        approx = {"n_perms": len(keys)}
        for v, qubo in qubos.items():
            e_perm = np.array([qubo.energy(order_to_x(k, n)) for k in keys])
            qubo_argmin = keys[int(np.argmin(e_perm))]
            approx[v] = {"spearman_energy_vs_logcost": float(spearmanr(e_perm, np.log(c_perm)).correlation),
                         "qubo_argmin_is_optimal": bool(abs(perms[qubo_argmin] - opt_cost) < 1e-6 * opt_cost),
                         "qubo_argmin_cost_ratio": opt_cost / perms[qubo_argmin]}
            if n == 4:
                E = qubo.to_hamiltonian().diagonal()
                k = int(np.argmin(E)); bits = format(k, f"0{n * n}b")
                approx[v]["qubo_global_min_feasible"] = x_to_order([int(c) for c in bits], n) is not None
            if scatter is None and q.kind == "chain" and n == 5 and v == "prefix_log":
                e_adj = np.array([qubos["adjacency"].energy(order_to_x(k, n)) for k in keys])
                scatter = {"name": q.name, "energy_prefix_log": e_perm.tolist(), "energy_adjacency": e_adj.tolist(), "cost": c_perm.tolist()}
        row = {"query": q.name, "n": n, "kind": q.kind, "opt_cost": opt_cost, "opt_order": opt_order,
               "approx": approx, "times": cl["times"],
               "sa_feasible": {v: cl[f"sa_{v}_feasible"] for v in VARIANTS},
               "ratio": {m: ratio(q, cl[m], opt_cost) for m in METHODS},
               "orders": {m: cl[m] for m in METHODS}, "qaoa": None, "noise": {}}
        if n <= args.qaoa_max_n:
            qa = {}
            for v, qubo in qubos.items():
                for k, val in qaoa_arm(be, q, qubo, pmax, maxiter, args.shots, args.seed, cl["greedy"]).items():
                    val["cost_ratio"] = ratio(q, val["order"], opt_cost)
                    qa[f"{v}_{k}"] = val
                u = uniform_sampling_control(q, qubo, args.shots, args.seed)
                u["cost_ratio"] = ratio(q, u["order"], opt_cost); qa[f"{v}_random_bits"] = u
            row["qaoa"] = qa
        row["random_perm"] = random_permutation_search(q, args.shots, args.seed, opt_cost)
        # cardinality-estimation noise: optimise on the noisy view, evaluate on the truth
        for sigma in sigmas:
            qn = q.with_noise(sigma, rng)
            cln, qubosn = solve_classical(qn, args.seed)
            reg = {m: ratio(q, cln[m], opt_cost) for m in METHODS}
            if n <= args.qaoa_max_n and sigma > 0:
                qa = qaoa_arm(be, qn, qubosn["prefix_log"], 1, maxiter, args.shots, args.seed, cln["greedy"])
                reg["qaoa_prefix_log_p1_warm"] = ratio(q, qa["p1_warm"]["order"], opt_cost)
                reg["qaoa_prefix_log_p1_uniform"] = ratio(q, qa["p1_uniform"]["order"], opt_cost)
            elif n <= args.qaoa_max_n and row["qaoa"] is not None:
                reg["qaoa_prefix_log_p1_warm"] = row["qaoa"]["prefix_log_p1_warm"]["cost_ratio"]
                reg["qaoa_prefix_log_p1_uniform"] = row["qaoa"]["prefix_log_p1_uniform"]["cost_ratio"]
            row["noise"][str(sigma)] = reg
        rows.append(row)
        qa_txt = "" if row["qaoa"] is None else " " + " ".join(f"{k}={v['cost_ratio']:.3f}(pf={v['p_feasible']:.3f})" for k, v in row["qaoa"].items())
        print(f"{q.name:16s} n={n} greedy={row['ratio']['greedy']:.3f} ga={row['ratio']['ga']:.3f} sa_adj={row['ratio']['sa_adjacency']:.3f} sa_pre={row['ratio']['sa_prefix_log']:.3f}"
              f" rho_adj={approx['adjacency']['spearman_energy_vs_logcost']:.2f} rho_pre={approx['prefix_log']['spearman_energy_vs_logcost']:.2f}"
              f" argmin_opt_pre={approx['prefix_log']['qubo_argmin_is_optimal']}{qa_txt}", flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {}
    for n in n_values:
        rs = [r for r in rows if r["n"] == n and r["kind"] != "job"]
        a = {}
        for m in ("greedy", "ga", "sa_adjacency", "sa_prefix_log"):
            mean, lo, hi = bootstrap_ci([r["ratio"][m] for r in rs], seed=args.seed); a[m] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        for v in VARIANTS:
            a[f"sa_{v}_feasible_frac"] = float(np.mean([r["sa_feasible"][v] for r in rs]))
            a[f"{v}_spearman_mean"] = float(np.mean([r["approx"][v]["spearman_energy_vs_logcost"] for r in rs]))
            a[f"{v}_qubo_argmin_optimal_frac"] = float(np.mean([r["approx"][v]["qubo_argmin_is_optimal"] for r in rs]))
            a[f"{v}_qubo_argmin_cost_ratio_mean"] = float(np.mean([r["approx"][v]["qubo_argmin_cost_ratio"] for r in rs]))
            if n == 4:
                a[f"{v}_qubo_global_min_feasible_frac"] = float(np.mean([r["approx"][v]["qubo_global_min_feasible"] for r in rs]))
        if rs and rs[0]["qaoa"] is not None:
            for k in rs[0]["qaoa"]:
                mean, lo, hi = bootstrap_ci([r["qaoa"][k]["cost_ratio"] for r in rs], seed=args.seed)
                a[f"qaoa_{k}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi,
                                  "p_feasible_mean": float(np.mean([r["qaoa"][k]["p_feasible"] for r in rs])),
                                  "best_sample_feasible_frac": float(np.mean([r["qaoa"][k]["best_sample_feasible"] for r in rs])),
                                  "time_mean_s": float(np.mean([r["qaoa"][k]["time_s"] for r in rs]))}
        a["times_mean"] = {k: float(np.mean([r["times"][k] for r in rs])) for k in rs[0]["times"]}
        mean, lo, hi = bootstrap_ci([r["random_perm"]["cost_ratio"] for r in rs], seed=args.seed)
        a["random_perm"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "k": rs[0]["random_perm"]["k"]}
        agg[n] = a
    noise_agg = {}
    for sigma in sigmas:
        rs = [r for r in rows if r["kind"] != "job"]
        methods = sorted({m for r in rs for m in r["noise"][str(sigma)]})
        noise_agg[str(sigma)] = {}
        for m in methods:
            vals = [r["noise"][str(sigma)][m] for r in rs if m in r["noise"][str(sigma)]]
            mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
            noise_agg[str(sigma)][m] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": len(vals)}
    job = next(r for r in rows if r["kind"] == "job")

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, st in (("greedy", "k--v"), ("ga", "k:d"), ("sa_adjacency", "c-s"), ("sa_prefix_log", "b-s")):
        ax.errorbar(n_values, [agg[n][m]["mean"] for n in n_values],
                    yerr=[[agg[n][m]["mean"] - agg[n][m]["ci_lo"] for n in n_values], [agg[n][m]["ci_hi"] - agg[n][m]["mean"] for n in n_values]],
                    fmt=st, capsize=3, label={"greedy": "greedy", "ga": "GEQO-style GA", "sa_adjacency": "SA, adjacency QUBO (+repair)", "sa_prefix_log": "SA, prefix-log QUBO (+repair)"}[m])
    for k, st in (("prefix_log_p1_uniform", "r-o"), ("prefix_log_p1_warm", "r--^"), (f"prefix_log_p{pmax}_warm", "m--^"), ("adjacency_p1_warm", "g--^")):
        ns = [n for n in n_values if f"qaoa_{k}" in agg[n]]
        if ns:
            ax.plot(ns, [agg[n][f"qaoa_{k}"]["mean"] for n in ns], st, label=f"QAOA {k.replace('_', ' ')} (+repair)")
    ax.set_xlabel("n relations"); ax.set_ylabel("C_out ratio  DP / method"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "cost_ratio_vs_n.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in sorted({m for s in noise_agg.values() for m in s}):
        xs = [float(s) for s in noise_agg if m in noise_agg[s]]
        ax.plot(xs, [noise_agg[str(s) if str(s) in noise_agg else s][m]["mean"] for s in [str(x) if str(x) in noise_agg else x for x in xs]], marker="o", label=m)
    ax.set_xlabel("cardinality-estimation noise sigma (log-normal)"); ax.set_ylabel("true C_out ratio of plan chosen on noisy estimates")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "regret_vs_noise.png", dpi=150); plt.close(fig)

    if scatter:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.scatter(scatter["energy_adjacency"], scatter["cost"], s=12, alpha=.6, label="adjacency proxy")
        ax2 = ax.twiny(); ax2.scatter(scatter["energy_prefix_log"], scatter["cost"], s=12, alpha=.6, color="C1", label="prefix-log")
        ax.set_yscale("log"); ax.set_xlabel("QUBO energy, adjacency proxy (blue)"); ax2.set_xlabel("QUBO energy, prefix-log (orange)"); ax.set_ylabel("true C_out"); ax.set_title(scatter["name"], y=1.12)
        ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out / "qubo_vs_cout_scatter.png", dpi=150); plt.close(fig)

    write_results(args.out, {"n_values": n_values, "kinds": kinds, "seeds": seeds, "sigmas": sigmas, "pmax": pmax, "maxiter": maxiter,
                             "shots": args.shots, "qaoa_max_n": args.qaoa_max_n, "sa_reads": 200, "ga": {"pop": 50, "gens": 30}},
                  {"per_n": agg, "noise": noise_agg, "job_like": job}, be.name, args.seed, t0, extra={"instances": rows, "scatter": scatter})


if __name__ == "__main__":
    main()
