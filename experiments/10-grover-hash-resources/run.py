"""Grover second-preimage search on a toy hash: exact success vs theory, resource counts, extrapolation. See README."""
from __future__ import annotations
import math, time
import numpy as np
from qcore import get_backend
from grover_hash.common import parse_args, write_results
from grover_hash.hash import truncated_hash_table, preimages, gate_list
from grover_hash.grover import grover_circuit, iteration_circuit, k_opt, theory_success, success_probability, n_ancillas
from grover_hash.resources import count, per_iteration_model, extrapolate


def main():
    args = parse_args("Grover toy-hash resources", lambda p: (p.add_argument("--rounds", type=int, nargs="+", default=[2, 4]),
                                                            p.add_argument("--shots", type=int, default=1000)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    ws = [8, 10] if args.quick else [8, 10, 12, 14]      # w=14 -> 26 qubits; w=16 would need 30 (counted analytically below)
    rounds_list = [2] if args.quick else args.rounds
    rows = []
    rng = np.random.default_rng(args.seed)
    for rounds in rounds_list:
        for w in ws:
            t = w // 2
            N = 1 << w
            tab = truncated_hash_table(w, t, rounds, args.seed)
            # classical statistics of the truncated hash
            counts = np.bincount(tab, minlength=1 << t)
            x0 = int(rng.integers(0, N)); target = int(tab[x0])
            sols = preimages(tab, target); M = len(sols)
            ko = k_opt(N, M)
            if args.quick:
                ks = list(range(0, ko + 2))
            elif w <= 12:
                ks = list(range(0, ko + 4))
            else:                                   # 26 qubits: a k-iteration circuit costs O(k); keep 5 points
                ks = sorted({0, 1, max(ko - 1, 0), ko, ko + 1})
            it = iteration_circuit(w, t, rounds, target, args.seed)
            res = count(it); model = per_iteration_model(w, t, rounds)
            assert res["ccx"] == model["ccx"] and res["cx"] == model["cx"], (res, model)
            row = {"w": w, "t": t, "rounds": rounds, "N": N, "target": target, "x0": x0, "M": M, "k_opt": ko,
                   "hash_gates": len(gate_list(w, rounds, args.seed)), "qubits": w + n_ancillas(w, t),
                   "collision_stats": {"mean_preimages": float(counts.mean()), "max_preimages": int(counts.max()),
                                       "empty_outputs": int((counts == 0).sum()), "birthday_expected_pairs": float(N * (N - 1) / 2 / (1 << t))},
                   "per_iteration": res, "P": [], "theory": [], "k": ks}
            tb = time.perf_counter()
            for k in ks:
                c = grover_circuit(w, t, rounds, target, k, args.seed)
                row["P"].append(success_probability(be, c, w, sols)); row["theory"].append(theory_success(N, M, k))
            row["P_at_k_opt"] = row["P"][ks.index(ko)]; row["theory_at_k_opt"] = theory_success(N, M, ko)
            row["sim_time_s"] = time.perf_counter() - tb
            row["max_abs_dev_from_theory"] = float(np.max(np.abs(np.array(row["P"]) - np.array(row["theory"]))))
            # shot-based check at k_opt
            c = grover_circuit(w, t, rounds, target, ko, args.seed).measure_all()
            r = be.run(c, shots=args.shots)
            n = c.n_qubits
            hits = 0
            for b, cnt in r.counts.items():
                x = sum(int(b[q]) << q for q in range(w))
                hits += cnt if tab[x] == target else 0
            row["shots_success_at_k_opt"] = hits / args.shots
            # classical brute force
            tc = time.perf_counter(); _ = preimages(tab, target); row["classical_bruteforce_s"] = time.perf_counter() - tc
            rows.append(row)
            print(f"rounds={rounds} w={w} t={t} M={M} k_opt={ko} P(k_opt)={row['P'][min(ko, len(ks)-1)]:.4f} "
                  f"theory={row['theory'][min(ko, len(ks)-1)]:.4f} maxdev={row['max_abs_dev_from_theory']:.1e} "
                  f"qubits={row['qubits']} T/iter={res['t_count']} depth/iter={res['depth']} sim={row['sim_time_s']:.1f}s", flush=True)

    analytic = {f"w{w}": per_iteration_model(w, w // 2, rounds_list[-1]) for w in (16, 24, 32, 64, 128, 256)}
    extrap = {f"w{w}_t{t}_r{r}": extrapolate(w, t, r) for (w, t, r) in [(256, 128, 24), (256, 256, 24), (512, 256, 24), (1600, 256, 24), (128, 64, 24)]}

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(rounds_list), figsize=(6 * len(rounds_list), 4), squeeze=False)
    for ax, rounds in zip(axes[0], rounds_list):
        for row in [r for r in rows if r["rounds"] == rounds]:
            l, = ax.plot(row["k"], row["P"], marker="o", ms=3, label=f"w={row['w']} t={row['t']} M={row['M']}")
            ax.plot(row["k"], row["theory"], ls="--", color=l.get_color(), alpha=.6)
        ax.set_xlabel("Grover iterations k"); ax.set_ylabel("P(success)"); ax.set_title(f"{rounds} rounds (dashed = sin²((2k+1)θ))")
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "success_vs_iterations.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for rounds in rounds_list:
        rs = [r for r in rows if r["rounds"] == rounds]
        ax.plot([r["w"] for r in rs], [r["per_iteration"]["t_count"] for r in rs], marker="o", label=f"T-count / iteration, {rounds} rounds")
        ax.plot([r["w"] for r in rs], [r["per_iteration"]["depth"] for r in rs], marker="s", ls="--", label=f"depth / iteration, {rounds} rounds")
    ax.set_xlabel("state width w (bits)"); ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "resources_vs_w.png", dpi=150); plt.close(fig)

    write_results(args.out, {"ws": ws, "t": "w/2", "rounds": rounds_list, "shots": args.shots, "shifts": [1, 3], "T_per_ccx": 7},
                  {"instances": [{k: v for k, v in r.items() if k not in ("P", "theory", "k")} for r in rows], "analytic_per_iteration": analytic, "extrapolation": extrap},
                  be.name, args.seed, t0, extra={"curves": [{k: r[k] for k in ("w", "t", "rounds", "k", "P", "theory")} for r in rows]})


if __name__ == "__main__":
    main()
