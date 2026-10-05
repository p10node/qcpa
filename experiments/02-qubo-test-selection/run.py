"""Flakiness-aware regression test selection as a QUBO: QAOA vs SA vs greedy. See README."""
from __future__ import annotations

import time
import numpy as np

from qcore import get_backend
from qcore.stats import bootstrap_ci

from tcs_qubo.common import parse_args, write_results
from tcs_qubo.data import generate_instance, defects4j_style_instance, coverage_matrix
from tcs_qubo.model import build_qubo, default_lam_c, DEFAULT_LAM_F, DEFAULT_MU, LAM_C_SAFETY
from tcs_qubo.baselines import greedy_select, local_search_repair, exact_solve, real_objective, coverage_repair, true_optimum
from tcs_qubo.qaoa import optimize, transfer_init, sample_stats
from tcs_qubo.metrics import (coverage_fraction, is_feasible, n_flaky_selected,
                               p_feasible_from_counts, obj_ratio, bitstring_to_x)


def control_seed(name: str) -> int:
    """Stable per-instance stream for the uniform control (so instances do not share the same random draws)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def uniform_control(instance, qubo, H, e_exact, shots, rng, real_block):
    """Equal-budget control for the QAOA arm: `shots` bitstrings drawn uniformly at random and pushed through the
    same pipeline as the QAOA samples (lowest QUBO energy, feasibility, coverage repair, 1-flip local search).
    Exact quantities from the full 2^n diagonal: P(feasible), P(QUBO-optimal), and the expected best-of-`shots`
    energy ratio E[min of S i.i.d. draws] = sum_v v ((1 - F(v^-))^S - (1 - F(v))^S)."""
    n = qubo.n; E = H.diagonal(); N = E.size
    A = coverage_matrix(instance).astype(np.int64)                     # (R, N)
    feasible = np.zeros(N, dtype=bool); shift = n - 1 - np.arange(n)
    for start in range(0, N, 1 << 16):
        ks = np.arange(start, min(N, start + (1 << 16)))
        bits = (ks[:, None] >> shift) & 1                              # same bit order as format(k, f"0{n}b")
        feasible[start:start + len(ks)] = np.all(bits @ A.T >= 1, axis=1)
    vals, counts = np.unique(E, return_counts=True)
    F = np.cumsum(counts / N); F_prev = np.concatenate([[0.0], F[:-1]])
    e_best_expected = float(np.sum(vals * ((1 - F_prev) ** shots - (1 - F) ** shots)))
    idx = rng.integers(0, N, size=shots); e_s = E[idx]; k = int(idx[np.argmin(e_s)])
    x_best = np.array([int(c) for c in format(k, f"0{n}b")])
    x_rep = local_search_repair(qubo, x_best); e_rep = float(qubo.energy(x_rep))
    return {"p_feasible": float(feasible[idx].mean()), "p_feasible_exact": float(feasible.mean()),
            "n_feasible_bitstrings": int(feasible.sum()), "p_optimal_exact": float(np.mean(E <= e_exact + 1e-9)),
            "best_of_shots_energy": float(e_s.min()), "best_of_shots_ratio": obj_ratio(e_exact, float(e_s.min())),
            "expected_best_of_shots_ratio": obj_ratio(e_exact, e_best_expected),
            "mean_sampled_ratio": obj_ratio(e_exact, float(e_s.mean())),
            "repair": {"energy": e_rep, "ratio": obj_ratio(e_exact, e_rep), "feasible": is_feasible(instance, x_rep),
                       "coverage": coverage_fraction(instance, x_rep)},
            "real_best_of_shots": real_block(x_best), "real_after_1flip": real_block(x_rep)}


def solve_instance(instance, be, lam_f, mu, pmax, maxiter, shots, sa_reads, seed):
    lam_c = default_lam_c(instance, lam_f)
    qubo = build_qubo(instance, lam_c=lam_c, lam_f=lam_f, mu=mu)

    t0 = time.perf_counter()
    e_exact, x_exact = exact_solve(qubo)
    t_exact = time.perf_counter() - t0

    t0 = time.perf_counter()
    opt_real, x_opt_real = true_optimum(instance, lam_f)     # exact minimum of the REAL objective (feasible)
    t_opt_real = time.perf_counter() - t0

    def real_block(x):
        """Real-objective view of a selection: as-is, and after coverage repair + pruning."""
        xr, added = coverage_repair(instance, x, lam_f)
        obj_r = real_objective(instance, xr, lam_f)
        return {"x": "".join(map(str, np.asarray(x, dtype=int))),
                "real_obj": real_objective(instance, x, lam_f),
                "feasible": is_feasible(instance, x),
                "repaired_x": "".join(map(str, xr)), "repaired_added": int(added),
                "repaired_real_obj": obj_r, "repaired_real_ratio": float(opt_real / obj_r) if obj_r > 0 else 1.0,
                "repaired_n_flaky_selected": n_flaky_selected(instance, xr), "repaired_n_selected": int(xr.sum())}

    t0 = time.perf_counter()
    e_sa, x_sa = qubo.solve_sa(num_reads=sa_reads, seed=seed)
    t_sa = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_greedy = greedy_select(instance, lam_f)
    e_greedy = qubo.energy(x_greedy)
    t_greedy = time.perf_counter() - t0

    row = {
        "instance": instance.name, "n": instance.n_tests, "n_requirements": instance.n_requirements,
        "n_flaky_true": instance.n_flaky, "seed": seed, "lam_c": lam_c, "lam_f": lam_f, "mu": mu,
        "true_opt": {"real_obj": opt_real, "x": "".join(map(str, x_opt_real)), "n_selected": int(x_opt_real.sum()),
                     "n_flaky_selected": n_flaky_selected(instance, x_opt_real), "time_s": t_opt_real,
                     "qubo_energy": qubo.energy(x_opt_real)},
        "exact": {"energy": e_exact, "coverage": coverage_fraction(instance, x_exact),
                  "feasible": is_feasible(instance, x_exact), "n_selected": int(x_exact.sum()),
                  "n_flaky_selected": n_flaky_selected(instance, x_exact), "time_s": t_exact,
                  "real": real_block(x_exact)},
        "sa": {"energy": e_sa, "ratio": obj_ratio(e_exact, e_sa), "coverage": coverage_fraction(instance, x_sa),
               "feasible": is_feasible(instance, x_sa), "n_selected": int(np.sum(x_sa)),
               "n_flaky_selected": n_flaky_selected(instance, x_sa), "time_s": t_sa, "real": real_block(x_sa)},
        "greedy": {"energy": e_greedy, "ratio": obj_ratio(e_exact, e_greedy), "coverage": coverage_fraction(instance, x_greedy),
                   "feasible": is_feasible(instance, x_greedy), "n_selected": int(x_greedy.sum()),
                   "n_flaky_selected": n_flaky_selected(instance, x_greedy), "time_s": t_greedy, "real": real_block(x_greedy)},
        "qaoa": {},
    }

    H = qubo.to_hamiltonian()
    row["uniform"] = uniform_control(instance, qubo, H, e_exact, shots, np.random.default_rng([seed, control_seed(instance.name)]), real_block)
    for p in range(1, pmax + 1):
        x0 = transfer_init(p)
        t0 = time.perf_counter()
        angles, e_opt, nfev, _ = optimize(be, H, p, x0, maxiter=maxiter)
        st = sample_stats(be, H, angles, p, shots=shots)
        t_qaoa = time.perf_counter() - t0

        best_bits = min(st["counts"], key=lambda b: H.energy_of_bitstring(b))
        x_best = bitstring_to_x(best_bits)
        x_repaired = local_search_repair(qubo, x_best)
        e_repaired = qubo.energy(x_repaired)

        row["qaoa"][p] = {
            "expectation_ratio": obj_ratio(e_exact, e_opt),
            "best_of_shots_energy": st["best_sampled_energy"],
            "best_of_shots_ratio": obj_ratio(e_exact, st["best_sampled_energy"]),
            "p_feasible": p_feasible_from_counts(instance, st["counts"]),
            "nfev": nfev, "time_s": t_qaoa,
            "repair": {"energy": e_repaired, "ratio": obj_ratio(e_exact, e_repaired),
                       "feasible": is_feasible(instance, x_repaired),
                       "coverage": coverage_fraction(instance, x_repaired),
                       "n_flaky_selected": n_flaky_selected(instance, x_repaired)},
            "real_best_of_shots": real_block(x_best),
            "real_after_1flip": real_block(x_repaired),
        }
        u = row["uniform"]
        row["qaoa"][p]["p_feasible_over_uniform"] = row["qaoa"][p]["p_feasible"] / u["p_feasible_exact"] if u["p_feasible_exact"] > 0 else None
    return row, qubo, x_sa


def make_figures(out_dir, n_values, pmax, agg, flaky_agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(n_values, [agg[n]["sa"]["ratio_mean"] for n in n_values], "k:", marker="d", label="Simulated annealing")
    ax.plot(n_values, [agg[n]["greedy"]["ratio_mean"] for n in n_values], "k--", marker="v", label="Greedy (coverage/cost)")
    for p in range(1, pmax + 1):
        ax.plot(n_values, [agg[n][f"p{p}_expectation_ratio"]["mean"] for n in n_values],
                marker="o", label=f"QAOA p={p} (exact expectation)")
        ax.plot(n_values, [agg[n][f"p{p}_repair_ratio"]["mean"] for n in n_values],
                marker="s", ls="-.", label=f"QAOA p={p} + 1-flip repair")
    ax.set_xlabel("N (tests)"); ax.set_ylabel("objective ratio OPT/ALG (1.0 = optimal)")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(f"{out_dir}/objective_ratio_vs_n.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(n_values, [agg[n]["exact_real_ratio"]["mean"] for n in n_values], "r-", marker="x", label="QUBO exact optimum (+ coverage repair)")
    ax.plot(n_values, [agg[n]["sa_real_ratio"]["mean"] for n in n_values], "k:", marker="d", label="SA on QUBO (+ repair)")
    ax.plot(n_values, [agg[n]["greedy_real_ratio"]["mean"] for n in n_values], "k--", marker="v", label="Greedy set cover")
    for p in range(1, pmax + 1):
        ax.plot(n_values, [agg[n][f"p{p}_real_after_1flip_real_ratio"]["mean"] for n in n_values], marker="s", ls="-.", label=f"QAOA p={p} + 1-flip + repair")
    ax.set_xlabel("N (tests)"); ax.set_ylabel("real-objective ratio  OPT_true / cost(method)")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(f"{out_dir}/real_objective_ratio_vs_n.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(n_values)); w = 0.35

    def means_errs(key):
        m = [flaky_agg[n][key]["mean"] for n in n_values]
        lo = [m[i] - flaky_agg[n][key]["ci_lo"] for i, n in enumerate(n_values)]
        hi = [flaky_agg[n][key]["ci_hi"] - m[i] for i, n in enumerate(n_values)]
        return m, [lo, hi]

    w = 0.2
    for k, (key, lbl) in enumerate([("trueopt_frac_flaky_lam_f0", "tight suites: true optimum, lam_f = 0"),
                                    ("trueopt_frac_flaky_lam_f_default", f"tight suites: true optimum, lam_f = {DEFAULT_LAM_F}"),
                                    ("red_trueopt_frac_flaky_lam_f0", "redundant suites: true optimum, lam_f = 0"),
                                    ("red_trueopt_frac_flaky_lam_f_default", f"redundant suites: true optimum, lam_f = {DEFAULT_LAM_F}")]):
        mk, ek = means_errs(key)
        ax.bar(x + (k - 1.5) * w, mk, w, yerr=np.abs(ek), capsize=2, label=lbl)
    m0 = [flaky_agg[n]["trueopt_frac_flaky_lam_f0"]["mean"] for n in n_values]
    m1 = [flaky_agg[n]["frac_flaky_selected_lam_f0"]["mean"] for n in n_values]
    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("N (tests)"); ax.set_ylabel("fraction of known-flaky tests selected")
    ax.set_ylim(0, max(1.0, max(m0 + m1) * 1.2)); ax.legend(); ax.grid(alpha=.3, axis="y"); fig.tight_layout()
    fig.savefig(f"{out_dir}/flakiness_ablation.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args("Flakiness-aware QUBO test selection", lambda p: (
        p.add_argument("--pmax", type=int, default=3),
        p.add_argument("--shots", type=int, default=2000),
        p.add_argument("--sa-reads", type=int, default=300),
        p.add_argument("--n-seeds", type=int, default=5),
    ))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        n_values, seeds, pmax, maxiter, sa_reads = [8, 12], list(range(2)), min(args.pmax, 2), 60, 100
    else:
        n_values, seeds = [8, 12, 16, 20], list(range(args.n_seeds))
        pmax, maxiter, sa_reads = args.pmax, 100, args.sa_reads

    lam_f, mu = DEFAULT_LAM_F, DEFAULT_MU
    rows, flaky_ablation = [], []

    for n in n_values:
        for seed in seeds:
            inst_seed = args.seed * 10_000 + n * 100 + seed
            instance = generate_instance(n, seed=inst_seed)
            row, qubo, x_sa_default = solve_instance(instance, be, lam_f, mu, pmax, maxiter, args.shots, sa_reads, args.seed)
            rows.append(row)
            print(f"n={n} seed={seed} exact={row['exact']['energy']:.3f} sa_ratio={row['sa']['ratio']:.3f} "
                  f"greedy_ratio={row['greedy']['ratio']:.3f} qaoa_p{pmax}_ratio={row['qaoa'][pmax]['expectation_ratio']:.3f} "
                  f"qaoa_p{pmax}_pfeas={row['qaoa'][pmax]['p_feasible']:.3f} uniform_pfeas={row['uniform']['p_feasible_exact']:.4f} "
                  f"uniform_best={row['uniform']['best_of_shots_ratio']:.3f} uniform_real={row['uniform']['real_best_of_shots']['repaired_real_ratio']:.3f}", flush=True)

            # flakiness ablation: same instance, lam_f=0 vs lam_f=default, both solved via SA (cheap -> bounded runtime)
            lam_c0 = default_lam_c(instance, lam_f=0.0)
            qubo0 = build_qubo(instance, lam_c=lam_c0, lam_f=0.0, mu=mu)
            _, x_sa_lam0 = qubo0.solve_sa(num_reads=sa_reads, seed=args.seed)
            denom = max(1, instance.n_flaky)
            # the definitional test: exact optimum of the REAL objective with and without the flakiness weight
            _, x_true0 = true_optimum(instance, 0.0)
            _, x_true1 = true_optimum(instance, lam_f)
            x_g0, x_g1 = greedy_select(instance, 0.0), greedy_select(instance, lam_f)
            # expected number of spurious failures of the selected suite = sum of flakiness probabilities
            def exp_spurious(x):
                return float(sum(t.flakiness for t, xi in zip(instance.tests, x) if xi))
            # second family: REDUNDANT suites (every requirement covered ~5x) where trade-offs exist
            inst_red = generate_instance(n, seed=inst_seed + 1, r_ratio=0.8, min_cov=3, max_cov=6)
            denom_r = max(1, inst_red.n_flaky)
            _, xr0 = true_optimum(inst_red, 0.0)
            _, xr1 = true_optimum(inst_red, lam_f)
            xg0, xg1 = greedy_select(inst_red, 0.0), greedy_select(inst_red, lam_f)
            def exp_spurious_r(x):
                return float(sum(t.flakiness for t, xi in zip(inst_red.tests, x) if xi))
            flaky_ablation.append({
                "n": n, "seed": seed, "n_flaky_true": instance.n_flaky,
                "red_n_flaky_true": inst_red.n_flaky, "red_mean_cover_multiplicity": float(coverage_matrix(inst_red).sum(axis=1).mean()),
                "tight_mean_cover_multiplicity": float(coverage_matrix(instance).sum(axis=1).mean()),
                "red_trueopt_frac_flaky_lam_f0": n_flaky_selected(inst_red, xr0) / denom_r,
                "red_trueopt_frac_flaky_lam_f_default": n_flaky_selected(inst_red, xr1) / denom_r,
                "red_trueopt_exp_spurious_lam_f0": exp_spurious_r(xr0),
                "red_trueopt_exp_spurious_lam_f_default": exp_spurious_r(xr1),
                "red_trueopt_cost_lam_f0": real_objective(inst_red, xr0, 0.0),
                "red_trueopt_cost_lam_f_default": real_objective(inst_red, xr1, 0.0),
                "red_greedy_frac_flaky_lam_f0": n_flaky_selected(inst_red, xg0) / denom_r,
                "red_greedy_frac_flaky_lam_f_default": n_flaky_selected(inst_red, xg1) / denom_r,
                "red_greedy_exp_spurious_lam_f0": exp_spurious_r(xg0),
                "red_greedy_exp_spurious_lam_f_default": exp_spurious_r(xg1),
                "frac_flaky_selected_lam_f0": n_flaky_selected(instance, x_sa_lam0) / denom,
                "frac_flaky_selected_lam_f_default": n_flaky_selected(instance, x_sa_default) / denom,
                "trueopt_frac_flaky_lam_f0": n_flaky_selected(instance, x_true0) / denom,
                "trueopt_frac_flaky_lam_f_default": n_flaky_selected(instance, x_true1) / denom,
                "trueopt_exp_spurious_lam_f0": exp_spurious(x_true0),
                "trueopt_exp_spurious_lam_f_default": exp_spurious(x_true1),
                "trueopt_cost_lam_f0": real_objective(instance, x_true0, 0.0),
                "trueopt_cost_lam_f_default": real_objective(instance, x_true1, 0.0),
                "greedy_frac_flaky_lam_f0": n_flaky_selected(instance, x_g0) / denom,
                "greedy_frac_flaky_lam_f_default": n_flaky_selected(instance, x_g1) / denom,
                "greedy_exp_spurious_lam_f0": exp_spurious(x_g0),
                "greedy_exp_spurious_lam_f_default": exp_spurious(x_g1),
            })

    d4j = defects4j_style_instance()
    d4j_row, _, _ = solve_instance(d4j, be, lam_f, mu, pmax, maxiter, args.shots, sa_reads, args.seed)
    print(f"defects4j-style: exact={d4j_row['exact']['energy']:.3f} sa_ratio={d4j_row['sa']['ratio']:.3f} "
          f"greedy_ratio={d4j_row['greedy']['ratio']:.3f}", flush=True)

    agg = {}
    for n in n_values:
        rs = [r for r in rows if r["n"] == n]
        a = {}
        for method in ("sa", "greedy"):
            mean, lo, hi = bootstrap_ci([r[method]["ratio"] for r in rs], seed=args.seed)
            a[method] = {"ratio_mean": mean, "ratio_ci_lo": lo, "ratio_ci_hi": hi}
        for method in ("exact", "sa", "greedy"):
            mean, lo, hi = bootstrap_ci([r[method]["real"]["repaired_real_ratio"] for r in rs], seed=args.seed)
            a[f"{method}_real_ratio"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
            a[f"{method}_feasible_frac"] = float(np.mean([r[method]["real"]["feasible"] for r in rs]))
            a[f"{method}_repair_added_mean"] = float(np.mean([r[method]["real"]["repaired_added"] for r in rs]))
        a["qubo_opt_vs_true_opt_energy_gap"] = float(np.mean([r["true_opt"]["qubo_energy"] - r["exact"]["energy"] for r in rs]))
        for key in ("p_feasible", "best_of_shots_ratio", "expected_best_of_shots_ratio", "mean_sampled_ratio"):
            mean, lo, hi = bootstrap_ci([r["uniform"][key] for r in rs], seed=args.seed)
            a[f"uniform_{key}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        a["uniform_p_feasible_exact"] = float(np.mean([r["uniform"]["p_feasible_exact"] for r in rs]))
        a["uniform_p_optimal_exact"] = float(np.mean([r["uniform"]["p_optimal_exact"] for r in rs]))
        mean, lo, hi = bootstrap_ci([r["uniform"]["repair"]["ratio"] for r in rs], seed=args.seed)
        a["uniform_repair_ratio"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        for key in ("real_best_of_shots", "real_after_1flip"):
            mean, lo, hi = bootstrap_ci([r["uniform"][key]["repaired_real_ratio"] for r in rs], seed=args.seed)
            a[f"uniform_{key}_real_ratio"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
            a[f"uniform_{key}_feasible_frac"] = float(np.mean([r["uniform"][key]["feasible"] for r in rs]))
        for p in range(1, pmax + 1):
            for key in ("expectation_ratio", "best_of_shots_ratio", "p_feasible"):
                mean, lo, hi = bootstrap_ci([r["qaoa"][p][key] for r in rs], seed=args.seed)
                a[f"p{p}_{key}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
            mean, lo, hi = bootstrap_ci([r["qaoa"][p]["repair"]["ratio"] for r in rs], seed=args.seed)
            a[f"p{p}_repair_ratio"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
            a[f"p{p}_p_feasible_over_uniform_mean"] = float(np.mean([r["qaoa"][p]["p_feasible_over_uniform"] for r in rs if r["qaoa"][p]["p_feasible_over_uniform"] is not None]))
            for key in ("real_best_of_shots", "real_after_1flip"):
                mean, lo, hi = bootstrap_ci([r["qaoa"][p][key]["repaired_real_ratio"] for r in rs], seed=args.seed)
                a[f"p{p}_{key}_real_ratio"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
                a[f"p{p}_{key}_feasible_frac"] = float(np.mean([r["qaoa"][p][key]["feasible"] for r in rs]))
        agg[n] = a

    flaky_agg = {}
    for n in n_values:
        fs = [f for f in flaky_ablation if f["n"] == n]
        flaky_agg[n] = {}
        for key in [k for k in fs[0] if k not in ("n", "seed", "n_flaky_true")]:
            mean, lo, hi = bootstrap_ci([f[key] for f in fs], seed=args.seed)
            flaky_agg[n][key] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}

    make_figures(args.out, n_values, pmax, agg, flaky_agg)

    metrics = {"per_n": agg, "flakiness_ablation": flaky_agg, "defects4j_style": d4j_row}
    write_results(args.out,
                  {"n_values": n_values, "n_seeds": len(seeds), "pmax": pmax, "maxiter": maxiter,
                   "shots": args.shots, "sa_reads": sa_reads, "lam_f": lam_f, "mu": mu,
                   "lam_c_safety": LAM_C_SAFETY},
                  metrics, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
