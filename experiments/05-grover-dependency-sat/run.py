"""Grover search over PubGrub-style dependency-resolution SAT instances. See README."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np

from qcore import get_backend
from grover_deps.common import parse_args, write_results
from grover_deps.cnf import CNF
from grover_deps.classical import brute_force, dpll_numpy, pysat_solve
from grover_deps.deps import realistic_example, sized_instance
from grover_deps.grover import (bbht_expected_oracle_calls, bbht_unknown_m, grover_angle,
                                optimal_iterations, sample_measurement, success_probability,
                                theory_success_prob)
from grover_deps.oracle import qubit_budget
from grover_deps.resource import extrapolate_200_vars, per_iteration_gate_report

QUBIT_CAP = 24                 # total simulated qubits we are willing to allocate
BBHT_CIRCUIT_MAX_QUBITS = 20   # above this, BBHT is only estimated analytically (cost)


def sweep_seeds_for(total_qubits: int) -> int:
    """How many seeds per size get the *full* exact P(k) sweep k = 0..k_opt+2.

    A k-iteration statevector run costs k x (gates per iteration) x 2^N amplitude updates, so a
    full sweep costs ~K(K+1)/2 iterations against K for a single point. Above 20 qubits that is
    minutes per instance, so the sweep is run on the leading seeds only and the remaining seeds
    report the single point P(k_opt). Deterministic, recorded in results.json["config"]."""
    if total_qubits <= 20:
        return 5
    if total_qubits <= 22:
        return 3
    return 2


def clause_type_counts(cnf: CNF) -> dict:
    out = {"at_least_one": 0, "at_most_one": 0, "dependency": 0, "conflict": 0, "other": 0}
    for d in cnf.clause_descriptions:
        if d.startswith("install >=1"):
            out["at_least_one"] += 1
        elif d.startswith("not both"):
            out["at_most_one"] += 1
        elif "conflicts with" in d:
            out["conflict"] += 1
        elif "->" in d:
            out["dependency"] += 1
        else:
            out["other"] += 1
    if not cnf.clause_descriptions:
        out["other"] = cnf.n_clauses
    return out


def measure_instance(be, name: str, cnf: CNF, seed: int, full_sweep: bool, shots: int) -> dict:
    """All metrics for one instance. Returns a row for results.json."""
    layout = qubit_budget(cnf)
    res = per_iteration_gate_report(cnf)
    row = {
        "name": name, "seed": seed, "n_vars": cnf.n_vars, "n_clauses": cnf.n_clauses,
        "max_clause_len": cnf.max_clause_len, "clause_types": clause_type_counts(cnf),
        "qubits": {"vars": layout.n_vars, "clause_flags": res["n_clause_flag_qubits"],
                   "ladder_ancillas": res["n_ladder_ancillas"],
                   "padding_for_diffusion": layout.pool_size - (layout.n_acc + (1 if cnf.n_clauses else 0)
                                                                + len(layout.clause_scratch)),
                   "phase_kickback_output": 1, "total": layout.total_qubits},
        "gates_per_iteration": {"count_ops": res["count_ops_per_iteration"],
                                "n_gates": res["n_gates_per_iteration"],
                                "n_two_qubit": res["n_two_qubit_gates_per_iteration"],
                                "depth": res["depth_per_iteration"],
                                "n_ccx": res["n_ccx_per_iteration"],
                                "t_count_estimate": res["t_count_per_iteration"]},
    }

    bf = brute_force(cnf)
    dp = dpll_numpy(cnf)
    ps = pysat_solve(cnf)
    M = bf.n_solutions
    row["classical"] = {
        "M": M, "brute_force_time_s": bf.time_s, "brute_force_evals": bf.evals,
        "dpll_sat": dp.sat, "dpll_clause_evaluations": dp.evals, "dpll_time_s": dp.time_s,
        "pysat_sat": ps.sat, "pysat_time_s": ps.time_s, "pysat_decisions_plus_conflicts": ps.evals,
        "agree": bool(bf.sat == dp.sat == ps.sat),
    }
    row["M"] = M
    row["k_opt"] = optimal_iterations(cnf.n_vars, M)
    row["theta"] = grover_angle(cnf.n_vars, M)

    rng = random.Random(seed)
    row["bbht_analytic"] = bbht_expected_oracle_calls(cnf.n_vars, M, rng)
    row["grover_oracle_calls_known_M"] = row["k_opt"]
    # A fair common currency against DPLL: one oracle application evaluates every clause once
    # forward and once during uncomputation.
    row["grover_clause_evaluations_at_k_opt"] = 2 * row["k_opt"] * cnf.n_clauses
    row["classical_expected_random_guesses"] = (2 ** cnf.n_vars) / M if M else None

    if layout.total_qubits > QUBIT_CAP:
        row["simulated"] = False
        row["skip_reason"] = f"qubit budget {layout.total_qubits} > cap {QUBIT_CAP}"
        print(f"  {name}: SKIPPED ({row['skip_reason']})", flush=True)
        return row

    row["simulated"] = True
    ks = list(range(0, row["k_opt"] + 3)) if full_sweep else [row["k_opt"]]
    t0 = time.perf_counter()
    p_meas = [success_probability(be, cnf, k) for k in ks]
    row["sweep"] = {
        "full_sweep": full_sweep, "k": ks, "p_success_measured": p_meas,
        "p_success_theory": [theory_success_prob(cnf.n_vars, M, k) for k in ks],
        "max_abs_theory_deviation": max(abs(p - theory_success_prob(cnf.n_vars, M, k))
                                        for k, p in zip(ks, p_meas)),
        "statevector_time_s": round(time.perf_counter() - t0, 2),
    }
    row["p_success_at_k_opt"] = p_meas[ks.index(row["k_opt"])]

    # shot-based sample at k_opt (what a real run would do), classically verified
    oks = sample_measurement(be, cnf, row["k_opt"], shots=shots)
    row["shots"] = shots
    row["p_success_sampled"] = sum(oks) / len(oks)

    if layout.total_qubits <= BBHT_CIRCUIT_MAX_QUBITS:
        t1 = time.perf_counter()
        b = bbht_unknown_m(be, cnf, random.Random(seed))
        row["bbht_circuit"] = {"found": b.found, "oracle_calls": b.total_iterations,
                               "trials": b.trials, "time_s": round(time.perf_counter() - t1, 2)}

    print(f"  {name}: n={cnf.n_vars} C={cnf.n_clauses} N={layout.total_qubits} M={M} "
          f"k_opt={row['k_opt']} P(k_opt)={row['p_success_at_k_opt']:.4f} "
          f"dev={row['sweep']['max_abs_theory_deviation']:.2e} "
          f"ccx/iter={row['gates_per_iteration']['n_ccx']} "
          f"[{row['sweep']['statevector_time_s']}s]", flush=True)
    return row


def make_figures(rows: list[dict], out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    # ---- (a) success probability vs k, with the sin^2((2k+1)theta) theory curve
    swept = [r for r in rows if r.get("simulated") and r.get("sweep", {}).get("full_sweep")]
    by_n: dict[int, dict] = {}
    for r in swept:                      # one representative sized instance per n_vars
        if r["name"] != "realistic_example":
            by_n.setdefault(r["n_vars"], r)
    curves = [(f"n={n}, M={by_n[n]['M']}", by_n[n]) for n in sorted(by_n)]
    curves += [("hand-written example, n=6, M=1", r) for r in swept if r["name"] == "realistic_example"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    kmax = 0
    for i, (lbl, r) in enumerate(curves):
        c = colors[i % len(colors)]
        ks = r["sweep"]["k"]
        kmax = max(kmax, max(ks))
        kk = np.linspace(0, max(ks), 400)
        ax.plot(kk, np.sin((2 * kk + 1) * r["theta"]) ** 2, "-", color=c, alpha=.55, lw=1.2,
                label=rf"theory $\sin^2((2k+1)\theta)$  {lbl}")
        ax.plot(ks, r["sweep"]["p_success_measured"], "o", color=c, ms=5,
                label=f"measured  {lbl} ({r['qubits']['total']} qubits)")
        ax.axvline(r["k_opt"], color=c, ls=":", lw=1, alpha=.6)
    ax.set_xticks(range(0, kmax + 1, max(1, kmax // 10)))
    ax.set_xlabel("Grover iterations k")
    ax.set_ylabel("P(measure a satisfying assignment)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Grover on dependency-resolution SAT: exact success probability vs k\n"
                 "(dotted verticals = $k_{opt}$)", fontsize=10)
    ax.legend(fontsize=6.5, ncol=2, loc="lower right", framealpha=.9)
    ax.grid(alpha=.3)
    fig.tight_layout()
    f = out / "success_vs_iterations.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f.name)

    # ---- (b) gates / T-count per Grover iteration vs n_vars
    order = sorted(rows, key=lambda r: (r["n_vars"], r["seed"]))
    ns = sorted({r["n_vars"] for r in order})
    def agg(key, sub="gates_per_iteration"):
        return [float(np.mean([r[sub][key] for r in order if r["n_vars"] == n])) for n in ns]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.plot(ns, agg("n_gates"), "o-", label="all gates")
    ax1.plot(ns, agg("n_ccx"), "s-", label="Toffoli (ccx)")
    ax1.plot(ns, agg("n_two_qubit"), "^-", label="2+ qubit gates")
    ax1.plot(ns, agg("depth"), "d--", label="circuit depth")
    ax1.plot(ns, [float(np.mean([r["n_clauses"] for r in order if r["n_vars"] == n])) for n in ns],
             "v:", color="grey", label="CNF clauses")
    ax1.set_xlabel("n_vars (version variables)")
    ax1.set_xticks(ns)
    ax1.set_ylabel("count, per Grover iteration")
    ax1.set_title("Oracle + diffusion cost per iteration", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=.3)

    ax2.plot(ns, agg("t_count_estimate"), "o-", color="crimson", label="T-count estimate (7 T / ccx)")
    ax2.set_xlabel("n_vars (version variables)")
    ax2.set_xticks(ns)
    ax2.set_ylabel("T gates per Grover iteration", color="crimson")
    ax2.tick_params(axis="y", labelcolor="crimson")
    ax2.grid(alpha=.3)
    axq = ax2.twinx()
    axq.plot(ns, [float(np.mean([r["qubits"]["total"] for r in order if r["n_vars"] == n]))
                  for n in ns], "s--", color="navy", label="total qubits")
    axq.axhline(QUBIT_CAP, color="k", ls=":", lw=1)
    axq.set_ylim(top=max(28, max(r["qubits"]["total"] for r in order)) + 2)
    axq.text(ns[-1], QUBIT_CAP + 0.3, f"{QUBIT_CAP}-qubit simulation cap",
             fontsize=7, ha="right", va="bottom")
    axq.set_ylabel("total qubits", color="navy")
    axq.tick_params(axis="y", labelcolor="navy")
    ax2.set_title("T-count and qubit budget per iteration", fontsize=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = axq.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
    fig.tight_layout()
    f = out / "resources_vs_nvars.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f.name)
    return files


def main():
    args = parse_args("Grover vs classical SAT solvers on package-dependency instances",
                      lambda p: p.add_argument("--shots", type=int, default=1024))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)

    if args.quick:
        sizes = {8: dict(allow_wide=False)}      # + realistic_example (6 vars) = 2 instances
        seeds = [args.seed]
        include_realistic = True
    else:
        sizes = {6: dict(allow_wide=True), 8: dict(allow_wide=True),
                 10: dict(free_packages=2), 12: dict(free_packages=2)}
        seeds = [args.seed + i for i in range(5)]
        include_realistic = True

    rows: list[dict] = []
    if include_realistic:
        cnf, prob, note = realistic_example()
        print("realistic hand-written instance:", flush=True)
        rows.append(measure_instance(be, "realistic_example", cnf, args.seed, True, args.shots))
        rows[-1]["note"] = note
        rows[-1]["var_names"] = cnf.var_names
        rows[-1]["clauses"] = cnf.clauses
        rows[-1]["clause_descriptions"] = cnf.clause_descriptions
        rows[-1]["solutions"] = [list(s) for s in cnf.all_satisfying_assignments()]

    for n_vars, kw in sizes.items():
        print(f"n_vars={n_vars} {kw}:", flush=True)
        swept = 0
        for s in seeds:
            cnf, prob = sized_instance(s, n_vars, **kw)
            budget = qubit_budget(cnf).total_qubits
            allow = sweep_seeds_for(budget)
            full = swept < allow
            row = measure_instance(be, f"n{n_vars}_seed{s}", cnf, s, full, args.shots)
            if row.get("simulated") and full:
                swept += 1
            rows.append(row)

    # ------------------------------------------------------------------ aggregates
    sized = [r for r in rows if r["name"] != "realistic_example"]
    per_size = {}
    for n in sorted({r["n_vars"] for r in sized}):
        rs = [r for r in sized if r["n_vars"] == n]
        sim = [r for r in rs if r.get("simulated")]
        e = {
            "instances": len(rs), "simulated": len(sim),
            "n_clauses_mean": float(np.mean([r["n_clauses"] for r in rs])),
            "total_qubits_mean": float(np.mean([r["qubits"]["total"] for r in rs])),
            "M_values": sorted({r["M"] for r in rs}),
            "k_opt_values": sorted({r["k_opt"] for r in rs}),
            "gates_per_iteration_mean": float(np.mean([r["gates_per_iteration"]["n_gates"] for r in rs])),
            "ccx_per_iteration_mean": float(np.mean([r["gates_per_iteration"]["n_ccx"] for r in rs])),
            "t_count_per_iteration_mean": float(np.mean([r["gates_per_iteration"]["t_count_estimate"] for r in rs])),
            "depth_per_iteration_mean": float(np.mean([r["gates_per_iteration"]["depth"] for r in rs])),
            "pysat_time_s_mean": float(np.mean([r["classical"]["pysat_time_s"] for r in rs])),
            "brute_force_time_s_mean": float(np.mean([r["classical"]["brute_force_time_s"] for r in rs])),
            "dpll_clause_evaluations_mean": float(np.mean([r["classical"]["dpll_clause_evaluations"] for r in rs])),
            "grover_clause_evaluations_mean": float(np.mean([r["grover_clause_evaluations_at_k_opt"] for r in rs])),
            "grover_over_dpll_clause_evaluations": float(
                np.mean([r["grover_clause_evaluations_at_k_opt"] for r in rs])
                / np.mean([r["classical"]["dpll_clause_evaluations"] for r in rs])),
            "bbht_mean_oracle_calls": float(np.mean([r["bbht_analytic"]["mean_oracle_calls"] for r in rs])),
        }
        if sim:
            e["p_success_at_k_opt_mean"] = float(np.mean([r["p_success_at_k_opt"] for r in sim]))
            e["p_success_at_k_opt_min"] = float(np.min([r["p_success_at_k_opt"] for r in sim]))
            e["max_abs_theory_deviation"] = float(np.max([r["sweep"]["max_abs_theory_deviation"] for r in sim]))
        else:
            e["skipped_reason"] = rs[0].get("skip_reason")
        per_size[n] = e

    ext = extrapolate_200_vars()
    metrics = {
        "per_size": per_size,
        "n_instances": len(rows),
        "n_simulated": sum(1 for r in rows if r.get("simulated")),
        "n_skipped_over_qubit_cap": sum(1 for r in rows if not r.get("simulated")),
        "all_solvers_agree": all(r["classical"]["agree"] for r in rows),
        "max_abs_theory_deviation_overall": float(max(
            (r["sweep"]["max_abs_theory_deviation"] for r in rows if r.get("simulated")), default=float("nan"))),
        "extrapolation_200_vars": {
            "assumptions": ext.assumptions, "n_vars": ext.n_vars, "n_packages": ext.n_packages,
            "n_clauses": ext.n_clauses, "total_qubits": ext.total_qubits,
            "ccx_per_iteration": ext.ccx_per_iteration, "t_count_per_iteration": ext.t_count_per_iteration,
            "M_assumed": ext.M_assumed, "k_opt": ext.k_opt, "total_t_count": ext.total_t_count,
            "total_t_count_log10": math.log10(ext.total_t_count) if ext.total_t_count > 0 else None,
            "k_opt_log10": math.log10(ext.k_opt) if ext.k_opt > 0 else None,
        },
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = make_figures(rows, out)

    config = {
        "quick": args.quick, "seeds": seeds, "shots": args.shots, "qubit_cap": QUBIT_CAP,
        "bbht_circuit_max_qubits": BBHT_CIRCUIT_MAX_QUBITS,
        "sizes": {str(k): v for k, v in sizes.items()},
        "sweep_seeds_rule": "5 if total_qubits<=20 else 3 if <=22 else 2",
        "t_count_convention": "ccx = 7 T (Amy/Maslov/Mosca 2013); h/x/cx Clifford",
        "figures": figures,
    }
    write_results(out, config, metrics, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
