"""Penalty-free vs. penalty QAOA for 2D HP lattice protein folding (turn encoding). See README."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend

from hp_fold.common import parse_args, write_results
from hp_fold import qaoa_diag as qd
from hp_fold.hp import (build_landscape, audit, benchmark_sequences, enumerate_bits,
                        walk_string, n_qubits)
from hp_fold.classical import dfs_fold, sa_diagonal, hill_climb
from hp_fold import plots


def mixer_consistency_check(backend, n: int = 4) -> dict:
    """The one place qcore's backend API is used: verify that our numpy statevector
    (|+>^n initial state + RX(2 beta) mixer) agrees with the same circuit on a qcore backend."""
    from qcore import Circuit
    beta = 0.37
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(n):
        c.rx(2 * beta, q)
    ref = backend.statevector(c)
    ours = qd.apply_mixer(qd.initial_state(n), beta, n)
    return {"backend": backend.name, "n": n, "max_abs_diff": float(np.abs(ref - ours).max())}


def main():
    args = parse_args(
        "Penalty vs penalty-free QAOA for 2D HP lattice folding",
        lambda p: (p.add_argument("--pmax", type=int, default=3),
                   p.add_argument("--grid", type=int, default=50),
                   p.add_argument("--maxiter", type=int, default=100),
                   p.add_argument("--lam", type=float, default=2.0),
                   p.add_argument("--mu", type=float, default=1.0),
                   p.add_argument("--lam1", type=float, default=1.0),
                   p.add_argument("--reads", type=int, default=200)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    check = mixer_consistency_check(be)
    print(f"mixer/init consistency vs qcore {be.name}: max|diff| = {check['max_abs_diff']:.2e}", flush=True)

    if args.quick:
        Ns, n_random, pmax, grid, maxiter, reads = [6, 7], 1, min(args.pmax, 2), min(args.grid, 15), 60, 50
    else:
        Ns, n_random, pmax, grid, maxiter, reads = [6, 7, 8, 9, 10], 3, args.pmax, args.grid, args.maxiter, args.reads
    ps = list(range(1, pmax + 1))
    focus_seq = "HPHPPHHP"          # the N = 8 sequence used for the landscape / heat-map figures

    rows, grids_for_plot, focus_L = [], {}, None
    for N in Ns:
        for name, seq in benchmark_sequences(N, args.seed, n_random=n_random):
            tL = time.perf_counter()
            L = build_landscape(seq, lam=args.lam, mu=args.mu, lam1=args.lam1)
            t_enum = time.perf_counter() - tL
            a = audit(L)
            dfs = dfs_fold(seq)
            E_contacts = -L.contacts_all.astype(float)
            objs = {"pen": L.E_pen, "free": L.E_free}
            row = {"name": name, "seq": seq, "N": N, "n_qubits": L.n, "audit": a,
                   "enumeration_time_s": t_enum, "dfs": dfs,
                   "hill_climb": hill_climb(seq, L.E_true, restarts=50, seed=args.seed),
                   "sa": {}, "qaoa": {}, "grid": {}}
            assert dfs["E_min"] == L.E_min and dfs["n_optimal"] == int(L.optimal.sum())

            # uniform-superposition reference (p = 0)
            uni = np.full(L.M, 1.0 / L.M)
            row["random"] = qd.sample_metrics(uni, L.feasible, L.optimal, E_contacts, L.E_min)

            for tag, E in objs.items():
                sa = sa_diagonal(E, L.n, num_reads=reads, seed=args.seed)
                k = sa["best_index"]
                row["sa"][tag] = {**sa, "feasible": bool(L.feasible[k]), "optimal": bool(L.optimal[k]),
                                  "true_energy": (float(L.E_true[k]) if L.feasible[k] else None)}
                for p in ps:
                    tq = time.perf_counter()
                    x, fval, nfev = qd.optimize(E, L.n, p, maxiter=maxiter)
                    psi = qd.qaoa_state(E, L.n, x[:p], x[p:])
                    m = qd.sample_metrics(np.abs(psi) ** 2, L.feasible, L.optimal, E_contacts, L.E_min)
                    row["qaoa"][f"{tag}_p{p}"] = {**m, "expectation": fval, "nfev": nfev,
                                                  "angles": [float(v) for v in x],
                                                  "time_s": time.perf_counter() - tq}
                if grid:
                    tg = time.perf_counter()
                    gp = qd.grid_p1(E, L.n, grid, feasible=L.feasible, optimal=L.optimal,
                                    E_contacts=E_contacts)
                    i, j = np.unravel_index(int(np.argmin(gp["Z"])), gp["Z"].shape)
                    io, jo = np.unravel_index(int(np.argmax(gp["PO"])), gp["PO"].shape)
                    row["grid"][tag] = {
                        "n_grid": grid,
                        "best_expectation": float(gp["Z"][i, j]),
                        "best_gamma": float(gp["gammas"][i]), "best_beta": float(gp["betas"][j]),
                        "p_optimal_at_best_expectation": float(gp["PO"][i, j]),
                        "p_feasible_at_best_expectation": float(gp["PF"][i, j]),
                        "approx_ratio_at_best_expectation":
                            (1.0 if L.E_min == 0 else float(gp["MF"][i, j]) / L.E_min),
                        "max_p_optimal": float(gp["PO"][io, jo]),
                        "max_p_optimal_gamma": float(gp["gammas"][io]),
                        "max_p_optimal_beta": float(gp["betas"][jo]),
                        "max_p_feasible": float(gp["PF"].max()),
                        "time_s": time.perf_counter() - tg}
                    if seq == focus_seq:
                        grids_for_plot[tag] = gp
            if seq == focus_seq:
                focus_L = L
            rows.append(row)
            print(f"N={N} {name:6s} {seq} n={L.n} Emin={L.E_min:g} nopt={a['n_optimal']} "
                  f"feas={a['frac_feasible']:.3f} | pen argmin feas={a['penalty']['argmin_feasible_frac']:.2f} "
                  f"free argmin feas={a['free']['argmin_feasible_frac']:.2f} | "
                  f"P*(pen p{ps[-1]})={row['qaoa'][f'pen_p{ps[-1]}']['p_optimal']:.4f} "
                  f"P*(free p{ps[-1]})={row['qaoa'][f'free_p{ps[-1]}']['p_optimal']:.4f}", flush=True)

    # ------------------------------------------------------------------ aggregate per N
    agg = {}
    for N in Ns:
        rs = [r for r in rows if r["N"] == N]
        a = {"n_sequences": len(rs), "n_qubits": n_qubits(N),
             "frac_feasible": float(np.mean([r["audit"]["frac_feasible"] for r in rs])),
             "mean_n_optimal": float(np.mean([r["audit"]["n_optimal"] for r in rs])),
             "random_p_optimal": float(np.mean([r["random"]["p_optimal"] for r in rs])),
             "random_p_feasible": float(np.mean([r["random"]["p_feasible"] for r in rs])),
             "dfs_time_ms": float(np.mean([r["dfs"]["time_s"] for r in rs]) * 1000),
             "enumeration_time_ms": float(np.mean([r["enumeration_time_s"] for r in rs]) * 1000),
             "hill_climb_hit_rate": float(np.mean([r["hill_climb"]["hit_rate"] for r in rs])),
             "hill_climb_optimal_frac": float(np.mean([r["hill_climb"]["best_energy"] == r["audit"]["E_min"] for r in rs])),
             "pen_argmin_feasible_frac": float(np.mean([r["audit"]["penalty"]["argmin_feasible_frac"] for r in rs])),
             "free_argmin_feasible_frac": float(np.mean([r["audit"]["free"]["argmin_feasible_frac"] for r in rs])),
             "pen_argmin_all_correct": float(np.mean([r["audit"]["penalty"]["all_argmin_optimal"] for r in rs])),
             "free_argmin_all_correct": float(np.mean([r["audit"]["free"]["all_argmin_optimal"] for r in rs])),
             "pen_min_below_true": float(np.mean([r["audit"]["penalty"]["surrogate_min_below_true_optimum"] for r in rs])),
             "free_min_below_true": float(np.mean([r["audit"]["free"]["surrogate_min_below_true_optimum"] for r in rs])),
             }
        for tag in ("pen", "free"):
            a[f"{tag}_sa_optimal_frac"] = float(np.mean([r["sa"][tag]["optimal"] for r in rs]))
            a[f"{tag}_sa_feasible_frac"] = float(np.mean([r["sa"][tag]["feasible"] for r in rs]))
            a[f"{tag}_sa_time_ms"] = float(np.mean([r["sa"][tag]["time_s"] for r in rs]) * 1000)
            for p in ps:
                for k in ("p_optimal", "p_feasible", "approx_ratio_feasible", "p_optimal_given_feasible",
                          "nfev", "time_s"):
                    a[f"{tag}_p{p}_{k}"] = float(np.mean([r["qaoa"][f"{tag}_p{p}"][k] for r in rs]))
            if rs[0]["grid"]:
                for k in ("best_expectation", "p_optimal_at_best_expectation", "max_p_optimal",
                          "p_feasible_at_best_expectation", "approx_ratio_at_best_expectation", "time_s"):
                    a[f"{tag}_grid_{k}"] = float(np.mean([r["grid"][tag][k] for r in rs]))
        # penalty weight needed for a correct minimiser
        lams = [r["audit"]["lam_min_correct"] for r in rs]
        a["lam_min_correct_max"] = (max(l for l in lams if l is not None) if any(l is not None for l in lams) else None)
        lam1s = [r["audit"]["lam1_min_correct"] for r in rs]
        a["lam1_min_correct_max"] = (max(l for l in lam1s if l is not None) if any(l is not None for l in lam1s) else None)
        agg[N] = a

    # ------------------------------------------------------------------ figures
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    plots.plot_p_vs_depth(agg, ps, out / "p_optimal_vs_depth.png")
    if focus_L is None:                      # --quick never reaches N = 8
        focus_L = build_landscape(benchmark_sequences(Ns[-1], args.seed)[0][1],
                                  lam=args.lam, mu=args.mu, lam1=args.lam1)
    plots.plot_landscape_hist(focus_L, out / "landscape_hist.png")
    if not grids_for_plot:
        for tag, E in (("pen", focus_L.E_pen), ("free", focus_L.E_free)):
            grids_for_plot[tag] = qd.grid_p1(E, focus_L.n, max(grid, 15), feasible=focus_L.feasible,
                                             optimal=focus_L.optimal,
                                             E_contacts=-focus_L.contacts_all.astype(float))
    plots.plot_grid_heatmaps(grids_for_plot["pen"], grids_for_plot["free"], focus_L.seq,
                             out / "grid_p1_heatmap.png")

    write_results(args.out,
                  {"N_values": Ns, "n_random_per_N": n_random, "pmax": pmax, "grid": grid,
                   "maxiter": maxiter, "sa_reads": reads, "lam": args.lam, "mu": args.mu,
                   "lam1": args.lam1, "encoding": "turn, b1=+x fixed, b2 in {+x,+y}, n = 2N-5",
                   "statevector": "numpy (exact probabilities, infinite-shot limit)"},
                  {"per_N": agg, "mixer_consistency": check}, be.name, args.seed, t0,
                  extra={"instances": rows})


if __name__ == "__main__":
    main()
