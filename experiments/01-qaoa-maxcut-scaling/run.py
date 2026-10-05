"""QAOA MaxCut scaling benchmark. See README."""
from __future__ import annotations
import time
import numpy as np
import networkx as nx

from qcore import get_backend, Hamiltonian
from qaoa_maxcut.common import parse_args, write_results
from qaoa_maxcut.graphs import regular_graphs
from qaoa_maxcut.qaoa import optimize, transfer_init, sample_stats, energy_fn
from qaoa_maxcut.classical import (exact_maxcut, goemans_williamson, greedy_local_search,
                                   simulated_annealing, qp_relaxation, gw_warm_start, cut_value, uniform_sampling_baseline)


def ratio(E, emin, emax):
    return (emax - E) / (emax - emin)


def main():
    args = parse_args("QAOA MaxCut scaling", lambda p: (p.add_argument("--pmax", type=int, default=3),
                                                       p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    if args.quick:
        n_values, per_n, pmax, maxiter = [6, 8, 10], 2, min(args.pmax, 2), 60
    else:
        n_values, per_n, pmax, maxiter = [6, 8, 10, 12, 14, 16, 18, 20], 5, args.pmax, 150
    rows = []
    transferred: dict[int, np.ndarray] = {}   # p -> angles optimised on smallest n (parameter transfer)
    for name, g in regular_graphs(n_values, per_n, seed=args.seed):
        n = g.number_of_nodes()
        H = Hamiltonian.maxcut(g)
        emin, emax = exact_maxcut(H)
        maxcut = -emin
        gw_cut, gw_x, _ = goemans_williamson(g, seed=args.seed)
        greedy = greedy_local_search(g, seed=args.seed)
        sa = simulated_annealing(g, seed=args.seed)
        warm = gw_warm_start(g, seed=args.seed)          # WS-QAOA arm (Egger et al. 2021)
        warm_qp = qp_relaxation(g)                        # documented negative control
        row = {"graph": name, "n": n, "edges": g.number_of_edges(), "maxcut": maxcut,
               "gw_ratio": gw_cut / maxcut, "greedy_ratio": greedy / maxcut, "sa_ratio": sa / maxcut,
               "warm_rounded_ratio": cut_value(g, (warm > 0.5).astype(int)) / maxcut,
               "warm_qp_rounded_ratio": cut_value(g, (warm_qp > 0.5).astype(int)) / maxcut,
               "warm_qp_spread": float(np.ptp(warm_qp)), "uniform": uniform_sampling_baseline(H, args.shots), "qaoa": {}}
        for p in range(1, pmax + 1):
            x0 = transfer_init(p)
            # (a) fixed transferred angles (no per-instance optimisation): angles optimised on first (smallest) graph
            if p not in transferred:
                xt, _, _, _ = optimize(be, H, p, x0, maxiter=maxiter)
                transferred[p] = xt
            E_transfer = energy_fn(be, H, p)(transferred[p])
            # (b) per-instance optimisation from transferred init
            x_opt, E_opt, nfev, _ = optimize(be, H, p, transferred[p], maxiter=maxiter)
            # (c) warm-start QAOA from QP relaxation
            x_ws, E_ws, nfev_ws, _ = optimize(be, H, p, x0, warm=warm, maxiter=maxiter)
            st = sample_stats(be, H, x_opt, p, shots=args.shots)
            st_ws = sample_stats(be, H, x_ws, p, warm=warm, shots=args.shots)
            row["qaoa"][p] = {
                "transfer_ratio": ratio(E_transfer, emin, emax),
                "opt_ratio": ratio(E_opt, emin, emax), "nfev": nfev,
                "ws_ratio": ratio(E_ws, emin, emax), "nfev_ws": nfev_ws,
                "opt_best_sampled_ratio": -st["best_sampled_energy"] / maxcut,
                "ws_best_sampled_ratio": -st_ws["best_sampled_energy"] / maxcut,
                "opt_p_optimal": sum(c for b, c in st["counts"].items() if H.energy_of_bitstring(b) == emin) / args.shots,
                "angles_opt": [float(v) for v in x_opt], "angles_ws": [float(v) for v in x_ws],
            }
            row["qaoa"][p]["opt_p_optimal_over_uniform"] = row["qaoa"][p]["opt_p_optimal"] / row["uniform"]["p_optimal"]
            print(f"{name} p={p} transfer={row['qaoa'][p]['transfer_ratio']:.3f} opt={row['qaoa'][p]['opt_ratio']:.3f} "
                  f"ws={row['qaoa'][p]['ws_ratio']:.3f} gw={row['gw_ratio']:.3f} sa={row['sa_ratio']:.3f}", flush=True)
        rows.append(row)

    # aggregate per n
    agg = {}
    for n in n_values:
        rs = [r for r in rows if r["n"] == n]
        a = {"gw": np.mean([r["gw_ratio"] for r in rs]), "greedy": np.mean([r["greedy_ratio"] for r in rs]),
             "sa": np.mean([r["sa_ratio"] for r in rs]), "warm_rounded": np.mean([r["warm_rounded_ratio"] for r in rs]),
             "warm_qp_rounded": np.mean([r["warm_qp_rounded_ratio"] for r in rs]),
             "warm_qp_spread": np.mean([r["warm_qp_spread"] for r in rs]),
             "uniform_p_optimal": np.mean([r["uniform"]["p_optimal"] for r in rs]), "uniform_mean_ratio": np.mean([r["uniform"]["mean_ratio"] for r in rs]),
             "uniform_best_of_shots_ratio": np.mean([r["uniform"]["best_of_shots_ratio"] for r in rs])}
        for p in range(1, pmax + 1):
            for k in ("transfer_ratio", "opt_ratio", "ws_ratio", "opt_best_sampled_ratio", "ws_best_sampled_ratio", "opt_p_optimal", "opt_p_optimal_over_uniform"):
                a[f"p{p}_{k}"] = float(np.mean([r["qaoa"][p][k] for r in rs]))
        agg[n] = {k: float(v) for k, v in a.items()}

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ns = list(agg)
    ax.plot(ns, [agg[n]["gw"] for n in ns], "k--", label="GW (SDP)")
    ax.plot(ns, [agg[n]["sa"] for n in ns], "k:", label="SA")
    for p in range(1, pmax + 1):
        ax.plot(ns, [agg[n][f"p{p}_transfer_ratio"] for n in ns], marker="o", ls="-", label=f"QAOA p={p} transferred angles")
        ax.plot(ns, [agg[n][f"p{p}_opt_ratio"] for n in ns], marker="s", ls="--", label=f"QAOA p={p} optimised")
        ax.plot(ns, [agg[n][f"p{p}_ws_ratio"] for n in ns], marker="^", ls="-.", label=f"WS-QAOA p={p}")
    ax.set_xlabel("n (3-regular graphs)"); ax.set_ylabel("approximation ratio  ⟨C⟩ / MaxCut"); ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3); fig.tight_layout()
    from pathlib import Path; Path(args.out).mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{args.out}/ratio_vs_n.png", dpi=150)

    write_results(args.out, {"n_values": n_values, "per_n": per_n, "pmax": pmax, "maxiter": maxiter, "shots": args.shots,
                             "graph_family": "random 3-regular"},
                  {"per_n": agg}, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
