"""Register allocation as graph colouring with spilling: exact vs Chaitin-Briggs vs DSATUR vs SA-QUBO vs
qudit-inspired mean-field vs QAOA, on bytecode interference graphs and synthetic controls. See README."""
from __future__ import annotations
import time
import numpy as np
import networkx as nx
from qcore import get_backend
from qcore.stats import bootstrap_ci
from regalloc_q.common import parse_args, write_results
from regalloc_q.interference import bytecode_instances, control_instances, graph_stats, Instance
from regalloc_q.solvers import exact_spill, chaitin_briggs, dsatur_spill, meanfield_anneal, repair, is_valid, spill_cost
from regalloc_q.qubo_model import build_qubo, decode, assignment_to_x, audit
from regalloc_q.qaoa import optimize, transfer_init, sample_stats


def ratio(opt: float, val: float) -> float:
    if val <= 0:
        return 1.0
    return opt / val


def solve_all(inst: Instance, k: int, seed: int, do_audit: bool, qaoa_cfg: dict | None) -> dict:
    w = inst.weights
    spill_x, col_x, info_x = exact_spill(inst, k)
    opt = spill_cost(inst, spill_x)
    assert is_valid(inst, spill_x, col_x, k)
    row = {"name": inst.name, "kind": inst.kind, "n": inst.n, "m": inst.graph.number_of_edges(), "k": k,
           "opt_cost": opt, "opt_n_spilled": len(spill_x), "exact": info_x, "methods": {}}

    def record(label, spill, col, info, raw_valid=None):
        valid = is_valid(inst, spill, col, k)
        if not valid:
            spill, col, _ = repair(inst, spill, col, k)
        c = spill_cost(inst, spill)
        row["methods"][label] = {"cost": c, "ratio": ratio(opt, c), "n_spilled": len(spill), "raw_valid": valid if raw_valid is None else raw_valid,
                                 "time_s": info.get("time_s", 0.0), **{kk: vv for kk, vv in info.items() if kk != "time_s"}}

    s, c, i = chaitin_briggs(inst, k); record("chaitin_briggs", s, c, i)
    s, c, i = dsatur_spill(inst, k); record("dsatur", s, c, i)
    s, c, i = meanfield_anneal(inst, k, seed=seed); record("meanfield", s, c, i, raw_valid=i["raw_valid"])
    qubo, nodes = build_qubo(inst, k)
    t0 = time.perf_counter(); e_sa, x_sa = qubo.solve_sa(num_reads=100, seed=seed); t_sa = time.perf_counter() - t0
    s, c, ok = decode(x_sa, nodes, k)
    record("sa_qubo", s, c, {"time_s": t_sa, "one_hot_ok": ok, "energy": float(e_sa)}, raw_valid=ok and is_valid(inst, s, c, k))
    row["qubits"] = inst.n * (k + 1)
    if do_audit and (k + 1) ** inst.n <= 300_000:
        row["audit"] = audit(inst, k, qubo, nodes)
    if qaoa_cfg and inst.n * (k + 1) <= qaoa_cfg["max_qubits"]:
        be = qaoa_cfg["backend"]; H = qubo.to_hamiltonian()
        sd, cd, _ = dsatur_spill(inst, k)
        warm = np.where(assignment_to_x(nodes, sd, cd, k) == 1, 0.9, 0.1).astype(float)
        row["qaoa"] = {}
        for p in range(1, qaoa_cfg["pmax"] + 1):
            for label, wv in (("uniform", None), ("warm", warm)):
                t0 = time.perf_counter()
                ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=qaoa_cfg["maxiter"])
                st = sample_stats(be, H, ang, p, warm=wv, shots=qaoa_cfg["shots"])
                counts = st["counts"]
                feas = 0
                for b, cnt in counts.items():
                    sb, cb, okb = decode([int(ch) for ch in b], nodes, k)
                    if okb and is_valid(inst, sb, cb, k):
                        feas += cnt
                best_bits = min(counts, key=lambda b: H.energy_of_bitstring(b))
                sb, cb, okb = decode([int(ch) for ch in best_bits], nodes, k)
                raw_valid = okb and is_valid(inst, sb, cb, k)
                if not raw_valid:
                    sb, cb, _ = repair(inst, sb, cb, k)
                row["qaoa"][f"p{p}_{label}"] = {"p_feasible": feas / qaoa_cfg["shots"], "best_sample_valid": raw_valid,
                                                "cost": spill_cost(inst, sb), "ratio": ratio(opt, spill_cost(inst, sb)),
                                                "nfev": nfev, "time_s": time.perf_counter() - t0}
        # equal-budget control: the same number of bit-vectors drawn uniformly at random, same decode / repair pipeline
        import hashlib
        t0 = time.perf_counter(); rng = np.random.default_rng([seed, k, int.from_bytes(hashlib.sha256(inst.name.encode()).digest()[:4], "little")])
        X = rng.integers(0, 2, size=(qaoa_cfg["shots"], qubo.n)); energies = np.array([qubo.energy(x) for x in X])
        feas = sum(1 for x in X if (lambda d: d[2] and is_valid(inst, d[0], d[1], k))(decode(x, nodes, k)))
        sb, cb, okb = decode(X[int(np.argmin(energies))], nodes, k); raw_valid = okb and is_valid(inst, sb, cb, k)
        if not raw_valid:
            sb, cb, _ = repair(inst, sb, cb, k)
        row["qaoa"]["random_bits"] = {"p_feasible": feas / qaoa_cfg["shots"], "p_feasible_analytic": ((k + 1) / 2 ** (k + 1)) ** inst.n,
                                      "best_sample_valid": raw_valid, "cost": spill_cost(inst, sb), "ratio": ratio(opt, spill_cost(inst, sb)),
                                      "nfev": 0, "time_s": time.perf_counter() - t0}
    return row


def main():
    args = parse_args("Register allocation colouring", lambda p: (p.add_argument("--pmax", type=int, default=2),
                                                                 p.add_argument("--shots", type=int, default=2000),
                                                                 p.add_argument("--solver-seed", type=int, default=None,
                                                                                help="seed for the stochastic solvers (mean-field, SA, QAOA sampling, random-bit control) only; "
                                                                                     "instances stay at --seed, so runs with different --solver-seed are paired")))
    t0 = time.perf_counter()
    solver_seed = args.seed if args.solver_seed is None else args.solver_seed
    be = get_backend(args.backend, seed=solver_seed)
    rng = np.random.default_rng(args.seed)
    if args.quick:
        insts = bytecode_instances(limit=10); ks = [2, 3]; pmax = 1; maxiter = 40; big_sizes = [30, 60]
    else:
        insts = bytecode_instances(); ks = [2, 3, 4]; pmax = args.pmax; maxiter = 80; big_sizes = [30, 60, 120, 240]
    sizes = sorted({i.n for i in insts})
    controls = control_instances(sizes, rng)
    qaoa_cfg = {"backend": be, "pmax": pmax, "maxiter": maxiter, "shots": args.shots, "max_qubits": 20}
    rows = []
    for inst in insts + controls:
        for k in ks:
            r = solve_all(inst, k, solver_seed, do_audit=(inst.n <= 8), qaoa_cfg=qaoa_cfg)
            r["stats"] = graph_stats(inst)
            rows.append(r)
            m = r["methods"]
            qa = "" if "qaoa" not in r else " qaoa:" + ",".join(f"{kk}={vv['ratio']:.2f}/{vv['p_feasible']:.2f}" for kk, vv in r["qaoa"].items())
            print(f"{inst.kind:8s} {inst.name:24s} n={inst.n:2d} k={k} opt={r['opt_cost']:5.0f}({r['opt_n_spilled']}) exact={r['exact']['exact']} "
                  f"CB={m['chaitin_briggs']['ratio']:.2f} DS={m['dsatur']['ratio']:.2f} MF={m['meanfield']['ratio']:.2f} SA={m['sa_qubo']['ratio']:.2f}(raw {m['sa_qubo']['raw_valid']}){qa}", flush=True)
    # larger synthetic graphs: scalable methods only (exact where feasible)
    big = []
    for n in big_sizes:
        for inst in control_instances([n], rng):
            for k in (3,):
                r = {"name": inst.name, "kind": inst.kind, "n": inst.n, "m": inst.graph.number_of_edges(), "k": k, "methods": {}}
                ref = None
                if inst.n <= 30:
                    s, c, i = exact_spill(inst, k, node_budget=3_000_000); ref = spill_cost(inst, s); r["opt_cost"] = ref; r["exact"] = i
                for label, fn in (("chaitin_briggs", chaitin_briggs), ("dsatur", dsatur_spill), ("meanfield", lambda I, K: meanfield_anneal(I, K, seed=solver_seed))):
                    s, c, i = fn(inst, k)
                    if not is_valid(inst, s, c, k):
                        s, c, _ = repair(inst, s, c, k)
                    r["methods"][label] = {"cost": spill_cost(inst, s), "n_spilled": len(s), "time_s": i["time_s"]}
                if inst.n <= 120:
                    qubo, nodes = build_qubo(inst, k)
                    tq = time.perf_counter(); _, x_sa = qubo.solve_sa(num_reads=50, seed=solver_seed)
                    s, c, ok = decode(x_sa, nodes, k); raw = ok and is_valid(inst, s, c, k)
                    if not raw:
                        s, c, _ = repair(inst, s, c, k)
                    r["methods"]["sa_qubo"] = {"cost": spill_cost(inst, s), "n_spilled": len(s), "time_s": time.perf_counter() - tq, "raw_valid": raw}
                best = min(v["cost"] for v in r["methods"].values()) if ref is None else ref
                for v in r["methods"].values():
                    v["ratio_to_best"] = ratio(best, v["cost"])
                big.append(r)
                print(f"BIG {inst.kind:8s} n={inst.n:3d} k={k} " + " ".join(f"{kk}={vv['cost']:.0f}({vv['time_s']:.2f}s)" for kk, vv in r["methods"].items()) + (f" exact={ref:.0f}" if ref is not None else ""), flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {}
    for kind in ("bytecode", "chordal", "random"):
        for k in ks:
            rs = [r for r in rows if r["kind"] == kind and r["k"] == k]
            if not rs:
                continue
            a = {"n_instances": len(rs), "exact_frac": float(np.mean([r["exact"]["exact"] for r in rs])),
                 "mean_opt_cost": float(np.mean([r["opt_cost"] for r in rs])), "mean_opt_spilled": float(np.mean([r["opt_n_spilled"] for r in rs])),
                 "frac_needs_spill": float(np.mean([r["opt_n_spilled"] > 0 for r in rs]))}
            for mth in ("chaitin_briggs", "dsatur", "meanfield", "sa_qubo"):
                vals = [r["methods"][mth]["ratio"] for r in rs]
                mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
                a[mth] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([v > 1 - 1e-9 for v in vals])),
                          "raw_valid_frac": float(np.mean([r["methods"][mth]["raw_valid"] for r in rs])),
                          "time_mean_s": float(np.mean([r["methods"][mth]["time_s"] for r in rs]))}
            a["exact_time_mean_s"] = float(np.mean([r["exact"]["time_s"] for r in rs]))
            auds = [r["audit"] for r in rs if "audit" in r]
            if auds:
                a["audit"] = {"n": len(auds), "onehot_argmin_optimal_frac": float(np.mean([x["onehot_argmin_is_optimal"] for x in auds])),
                              "global_argmin_feasible_frac": float(np.mean([x["global_argmin_feasible"] for x in auds if "global_argmin_feasible" in x])) if any("global_argmin_feasible" in x for x in auds) else None}
            qs = [r["qaoa"] for r in rs if "qaoa" in r]
            if qs:
                a["qaoa"] = {"n": len(qs)}
                for key in qs[0]:
                    a["qaoa"][key] = {"ratio_mean": float(np.mean([q[key]["ratio"] for q in qs])), "p_feasible_mean": float(np.mean([q[key]["p_feasible"] for q in qs])),
                                      "best_sample_valid_frac": float(np.mean([q[key]["best_sample_valid"] for q in qs]))}
            agg[f"{kind}_k{k}"] = a
    stats = {kind: {key: float(np.mean([r["stats"][key] for r in rows if r["kind"] == kind and r["k"] == ks[0]]))
                    for key in ("n", "m", "mean_degree", "max_degree", "isolated_frac", "clique_number", "is_chordal", "density")}
             for kind in ("bytecode", "chordal", "random")}
    chi_vs_clique = [(r["stats"]["clique_number"], r["k"]) for r in rows if r["kind"] == "bytecode"]

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        rs = [r for r in rows if r["kind"] == "bytecode" and r["k"] == k]
        for mth, st in (("chaitin_briggs", "k--v"), ("dsatur", "k:d"), ("meanfield", "g-o"), ("sa_qubo", "b-s")):
            ax.plot([r["n"] for r in rs], [r["methods"][mth]["ratio"] for r in rs], st, ms=4, alpha=.7, label=mth)
        ax.set_title(f"bytecode graphs, k = {k}"); ax.set_xlabel("locals n"); ax.set_ylabel("spill-cost ratio  OPT / method"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "spill_ratio_vs_n.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key in zip(axes, ("mean_degree", "clique_number", "density")):
        for kind, c in (("bytecode", "C0"), ("chordal", "C1"), ("random", "C2")):
            rs = [r for r in rows if r["kind"] == kind and r["k"] == ks[0]]
            ax.scatter([r["n"] for r in rs], [r["stats"][key] for r in rs], s=14, alpha=.7, color=c, label=f"{kind} (chordal {100*np.mean([r['stats']['is_chordal'] for r in rs]):.0f} %)")
        ax.set_xlabel("n"); ax.set_ylabel(key); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "graph_statistics.png", dpi=150); plt.close(fig)

    qrows = [r for r in rows if "qaoa" in r]
    if qrows:
        fig, ax = plt.subplots(figsize=(6, 4))
        keys = list(qrows[0]["qaoa"])
        xs = np.arange(len(keys))
        ax.bar(xs - 0.2, [np.mean([r["qaoa"][k]["p_feasible"] for r in qrows]) for k in keys], 0.4, label="P(sample feasible)")
        ax.bar(xs + 0.2, [np.mean([r["qaoa"][k]["ratio"] for r in qrows]) for k in keys], 0.4, label="cost ratio after repair")
        ax.set_xticks(xs); ax.set_xticklabels(keys, rotation=20); ax.set_ylim(0, 1.05); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
        ax.set_title(f"QAOA on {len(qrows)} instances with n(k+1) <= 20 qubits")
        fig.tight_layout(); fig.savefig(out / "qaoa_feasibility.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for mth, st in (("chaitin_briggs", "k--v"), ("dsatur", "k:d"), ("meanfield", "g-o"), ("sa_qubo", "b-s")):
        pts = [(r["n"], r["methods"][mth]["time_s"]) for r in big if mth in r["methods"] and r["kind"] == "chordal"]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], st, label=mth)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("n (chordal controls, k = 3)"); ax.set_ylabel("time [s]"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "time_vs_n_big.png", dpi=150); plt.close(fig)

    write_results(args.out, {"ks": ks, "n_bytecode": len(insts), "control_sizes": sizes, "big_sizes": big_sizes, "pmax": pmax,
                             "maxiter": maxiter, "shots": args.shots, "sa_reads": 100, "meanfield": {"steps": 300, "restarts": 8},
                             "qaoa_max_qubits": 20, "penalties": "B = sum(w)+1, A = 2B"},
                  {"per_kind_k": agg, "graph_stats": stats, "big": big}, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
