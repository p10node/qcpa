"""CI/CD DAG scheduling on heterogeneous runners: FIFO-by-label (CI server), HEFT, SA local search and
exact MILP against a time-indexed QUBO (two objective encodings) solved by SA and QAOA. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from cisched.common import parse_args, write_results
from cisched.instances import pipelines, topcuoglu, Instance
from cisched.schedule import Schedule, evaluate, fifo_default, heft, local_search, critical_path_lb
from cisched.exact import milp_continuous, milp_discrete
from cisched.qubo_model import build_qubo, decode, to_schedule, repair, audit
from cisched.qaoa import optimize, transfer_init, sample_stats


def ratio(opt: float, val: float) -> float:
    return 1.0 if val <= 0 else opt / val


def true_minutes(inst: Instance, s: Schedule, slot: int, lam: float = 0.0) -> dict:
    """A slotted schedule re-evaluated with the real (minute) durations."""
    return evaluate(inst, Schedule(s.start * slot, s.machine), lam)


def classical_block(inst: Instance, lam: float, seed: int, ls_iters: int, milp_limit: float) -> dict:
    row = {"methods": {}}
    sx, ix = milp_continuous(inst, lam, time_limit=milp_limit)
    ex = evaluate(inst, sx, lam)
    row["opt"] = ex["objective"]; row["opt_makespan"] = ex["makespan"]; row["opt_cost"] = ex["cost"]
    row["exact"] = {"optimal": ix["optimal"], "time_s": ix["time_s"], "n_binary": ix["n_binary"], "n_constraints": ix["n_constraints"]}
    row["lb"] = critical_path_lb(inst)
    for label, fn in (("fifo", lambda: fifo_default(inst)), ("heft", lambda: heft(inst, lam)),
                      ("local_search", lambda: local_search(inst, lam, iters=ls_iters, restarts=4, seed=seed))):
        s, info = fn(); e = evaluate(inst, s, lam)
        assert e["valid"], (inst.name, label)
        row["methods"][label] = {"objective": e["objective"], "makespan": e["makespan"], "cost": e["cost"],
                                 "ratio": ratio(row["opt"], e["objective"]), "time_s": info["time_s"]}
    return row


def qubo_block(inst: Instance, slot: int, horizon: float, encoding: str, lam: float, seed: int, opt_true: float,
               max_vars: int, max_quad: int, do_audit: bool) -> dict:
    s = inst.rescale(slot)
    h, _ = heft(s, lam); Th = int(np.ceil(evaluate(s, h, lam)["makespan"]))
    T = int(np.ceil(Th * horizon))
    _, var, meta = build_qubo(s, T, encoding, lam, count_only=True)
    out = {"slot": slot, "horizon": horizon, "encoding": encoding, "T": T, "T_heft": Th, **{k: meta[k] for k in
           ("n_vars", "n_x", "n_y", "n_unpruned", "n_quadratic_penalty_terms", "n_onehot_pairs", "penalty", "LB")}}
    out["pruned_frac"] = 1 - meta["n_vars"] / meta["n_unpruned"]
    # discretised exact optimum (same variables) evaluated in true minutes
    sd, idd = milp_discrete(s, T, lam)
    ed = evaluate(s, sd, lam); et = true_minutes(inst, sd, slot, lam)
    out["disc"] = {"optimal": idd["optimal"], "time_s": idd["time_s"], "objective_slots": ed["objective"],
                   "objective_true": et["objective"], "ratio_true": ratio(opt_true, et["objective"])}
    if meta["n_vars"] > max_vars or meta["n_quadratic_penalty_terms"] + meta["n_onehot_pairs"] > max_quad:
        out["skipped"] = True
        return out
    q, var, meta = build_qubo(s, T, encoding, lam)
    reads = 100 if q.n <= 300 else 30
    t0 = time.perf_counter(); e_sa, x_sa = q.solve_sa(num_reads=reads, seed=seed); t_sa = time.perf_counter() - t0
    st, mc, ok, y = decode(x_sa, var, s.J)
    sc = to_schedule(st, mc, s.J) if ok else None
    raw = evaluate(s, sc, lam) if sc is not None else {"valid": False}
    raw_true = true_minutes(inst, sc, slot, lam) if raw["valid"] else None
    rep = repair(s, st, mc); er = true_minutes(inst, rep, slot, lam)
    out["sa"] = {"reads": reads, "time_s": t_sa, "energy": float(e_sa), "one_hot": ok, "raw_valid": bool(raw["valid"]),
                 "raw_optimal_disc": bool(raw["valid"] and abs(raw["objective"] - ed["objective"]) < 1e-9),
                 "raw_objective_true": raw_true["objective"] if raw_true else None,
                 "raw_ratio_true": ratio(opt_true, raw_true["objective"]) if raw_true else 0.0,
                 "objective_true": er["objective"], "ratio_true": ratio(opt_true, er["objective"]),
                 "ratio_disc": ratio(ed["objective"], evaluate(s, rep, lam)["objective"])}
    if do_audit:
        a = audit(s, q, var, meta, ed["objective"], lam)
        if a is not None:
            out["audit"] = a
    out["_qubo"] = (q, var, s, ed["objective"], h)
    return out


def qaoa_block(be, q, var, s: Instance, opt_disc: float, h: Schedule, cfg: dict, slot: int, inst: Instance, opt_true: float) -> dict:
    from cisched.qubo_model import build_qubo as _b  # noqa
    H = q.to_hamiltonian()
    warm = np.full(q.n, 0.1)
    for i, v in enumerate(var):
        if v[0] == "y":
            if v[1] == int(np.ceil(evaluate(s, h)["makespan"])):
                warm[i] = 0.9
        elif int(h.machine[v[0]]) == v[1] and int(h.start[v[0]]) == v[2]:
            warm[i] = 0.9
    res = {}
    for p in range(1, cfg["pmax"] + 1):
        for label, wv in (("uniform", None), ("warm", warm)):
            t0 = time.perf_counter()
            ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=cfg["maxiter"])
            stt = sample_stats(be, H, ang, p, warm=wv, shots=cfg["shots"])
            counts = stt["counts"]; feas = 0
            for b, cnt in counts.items():
                st, mc, ok, y = decode([int(ch) for ch in b], var, s.J)
                if ok:
                    sc = to_schedule(st, mc, s.J); e = evaluate(s, sc)
                    if e["valid"] and (y is None or y >= e["makespan"] - 1e-9):
                        feas += cnt
            best_bits = min(counts, key=lambda b: H.energy_of_bitstring(b))
            st, mc, ok, y = decode([int(ch) for ch in best_bits], var, s.J)
            sc = to_schedule(st, mc, s.J) if ok else None
            raw_valid = bool(sc is not None and evaluate(s, sc)["valid"])
            rep = repair(s, st, mc); er = true_minutes(inst, rep, slot)
            res[f"p{p}_{label}"] = {"p_feasible": feas / cfg["shots"], "best_sample_valid": raw_valid,
                                    "objective_true": er["objective"], "ratio_true": ratio(opt_true, er["objective"]),
                                    "energy": float(e_opt), "nfev": nfev, "time_s": time.perf_counter() - t0}
    return res


def main():
    args = parse_args("CI/CD DAG scheduling QUBO", lambda p: (p.add_argument("--pmax", type=int, default=2),
                                                             p.add_argument("--shots", type=int, default=2000),
                                                             p.add_argument("--solver-seed", type=int, default=None,
                                                                            help="seed for the stochastic solvers (SA, local search, QAOA sampling) only; "
                                                                                 "instances stay at --seed, so runs with different --solver-seed are paired")))
    t0 = time.perf_counter()
    solver_seed = args.seed if args.solver_seed is None else args.solver_seed
    be = get_backend(args.backend, seed=solver_seed)
    rng = np.random.default_rng(args.seed)
    if args.quick:
        insts = pipelines(rng) + [topcuoglu(8, rng, beta=1.0, name=f"topcuoglu-v8-s{k}") for k in range(2)]
        slots, horizons, ls_iters, milp_limit, pmax, maxiter, lams = [1, 5], [1.0, 1.3], 300, 20.0, 1, 40, [0.0]
        scale_v, count_v = [50, 100], [20, 30]
    else:
        insts = []
        for rep in range(2):
            for p in pipelines(rng):
                p.name = f"{p.name}-s{rep}"; insts.append(p)
        # wide DAGs (alpha = 2) on 3 machines are where HEFT is not optimal; alpha = 1 at J = 12, 16 for contrast
        for v, alpha, reps in ((8, 2.0, 4), (10, 2.0, 4), (12, 1.0, 4), (12, 2.0, 4), (16, 1.0, 4)):
            for k in range(reps):
                insts.append(topcuoglu(v, rng, alpha=alpha, beta=1.0, pool="mid", name=f"topcuoglu-v{v}-a{alpha:.0f}-s{k}"))
        slots, horizons, ls_iters, milp_limit, pmax, maxiter, lams = [1, 2, 5], [1.0, 1.3], 1000, 120.0, args.pmax, 60, [0.0, 20.0]
        scale_v, count_v = [50, 100, 200, 400], [20, 30, 50]
    qaoa_cfg = {"pmax": pmax, "maxiter": maxiter, "shots": args.shots, "max_qubits": 20}
    max_vars, max_quad = 1500, 250_000
    rows = []
    for inst in insts:
        row = {"name": inst.name, "kind": inst.kind, "J": inst.J, "M": inst.M, "stats": inst.stats(), "lam": {}}
        for lam in lams:
            cb = classical_block(inst, lam, solver_seed, ls_iters, milp_limit)
            cb["qubo"] = []
            if lam == 0.0:
                for slot in slots:
                    for hz in horizons:
                        for enc in ("sink", "makespan"):
                            qb = qubo_block(inst, slot, hz, enc, lam, solver_seed, cb["opt"], max_vars, max_quad, do_audit=True)
                            if "_qubo" in qb:
                                q, var, s, opt_disc, h = qb.pop("_qubo")
                                if q.n <= qaoa_cfg["max_qubits"]:
                                    qb["qaoa"] = qaoa_block(be, q, var, s, opt_disc, h, qaoa_cfg, slot, inst, cb["opt"])
                            cb["qubo"].append(qb)
            else:   # cost-aware: one QUBO configuration (slot 1, loose horizon, makespan encoding)
                qb = qubo_block(inst, 1, 1.3, "makespan", lam, solver_seed, cb["opt"], max_vars, max_quad, do_audit=False)
                qb.pop("_qubo", None); cb["qubo"].append(qb)
            row["lam"][str(lam)] = cb
        rows.append(row)
        c0 = row["lam"]["0.0"]; m = c0["methods"]
        qs = " ".join(f"{qb['encoding'][0]}{qb['slot']}/{qb['horizon']}:{qb['n_vars']}v," + ("skip" if qb.get("skipped") else f"{qb['sa']['ratio_true']:.2f}{'*' if qb['sa']['raw_valid'] else ''}")
                      for qb in c0["qubo"])
        qa = "".join(f" qaoa[{qb['n_vars']}q]=" + ",".join(f"{v['ratio_true']:.2f}/{v['p_feasible']:.2f}" for v in qb["qaoa"].values()) for qb in c0["qubo"] if "qaoa" in qb)
        print(f"{inst.kind:8s} {inst.name:20s} J={inst.J:2d} M={inst.M} opt={c0['opt']:5.0f} (LB {c0['lb']:4.0f}, exact {c0['exact']['optimal']}, {c0['exact']['time_s']:.2f}s) "
              f"fifo={m['fifo']['ratio']:.2f} heft={m['heft']['ratio']:.2f} ls={m['local_search']['ratio']:.2f} | {qs}{qa}", flush=True)

    # ---------------------------------------------------------------- scaling
    scaling = []
    for v in scale_v:
        inst = topcuoglu(v, rng, beta=1.0, pool="big", name=f"scale-v{v}")
        r = {"J": v, "M": inst.M}
        for label, fn in (("fifo", lambda: fifo_default(inst)), ("heft", lambda: heft(inst)),
                          ("local_search", lambda: local_search(inst, iters=ls_iters if args.quick else 500, restarts=1, seed=solver_seed))):
            s, info = fn(); e = evaluate(inst, s); r[label] = {"makespan": e["makespan"], "time_s": info["time_s"]}
        r["lb"] = critical_path_lb(inst)
        scaling.append(r); print(f"SCALE J={v} " + " ".join(f"{k}={r[k]['makespan']:.0f}({r[k]['time_s']:.3f}s)" for k in ("fifo", "heft", "local_search")), flush=True)
    counts = []
    for v in count_v:
        inst = topcuoglu(v, rng, beta=1.0, pool="big", name=f"count-v{v}")
        for slot in (1, 5):
            s = inst.rescale(slot); T = int(np.ceil(evaluate(s, heft(s)[0])["makespan"]))
            for hz in (1.0, 1.3):
                _, _, meta = build_qubo(s, int(np.ceil(T * hz)), "makespan", count_only=True)
                counts.append({"J": v, "M": inst.M, "slot": slot, "horizon": hz, "T": int(np.ceil(T * hz)), "n_vars": meta["n_vars"],
                               "n_unpruned": meta["n_unpruned"], "n_quadratic": meta["n_quadratic_penalty_terms"] + meta["n_onehot_pairs"]})
        print(f"COUNT J={v}: " + " ".join(f"s{c['slot']}/h{c['horizon']}:{c['n_vars']}/{c['n_unpruned']}v,{c['n_quadratic']}q" for c in counts if c["J"] == v), flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {}
    for kind in ("pipeline", "random"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        a = {"n_instances": len(rs), "J_range": [min(r["J"] for r in rs), max(r["J"] for r in rs)]}
        for lam in lams:
            key = str(lam); cs = [r["lam"][key] for r in rs]
            b = {"exact_frac": float(np.mean([c["exact"]["optimal"] for c in cs])), "exact_time_mean_s": float(np.mean([c["exact"]["time_s"] for c in cs])),
                 "exact_time_max_s": float(np.max([c["exact"]["time_s"] for c in cs])),
                 "mean_opt": float(np.mean([c["opt"] for c in cs])), "lb_gap_frac": float(np.mean([c["opt_makespan"] / c["lb"] - 1 for c in cs]))}
            for mth in ("fifo", "heft", "local_search"):
                vals = [c["methods"][mth]["ratio"] for c in cs]
                mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
                b[mth] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([v > 1 - 1e-9 for v in vals])),
                          "worst_ratio": float(min(vals)), "time_mean_s": float(np.mean([c["methods"][mth]["time_s"] for c in cs])),
                          "cost_mean": float(np.mean([c["methods"][mth]["cost"] for c in cs])), "makespan_mean": float(np.mean([c["methods"][mth]["makespan"] for c in cs]))}
            b["opt_cost_mean"] = float(np.mean([c["opt_cost"] for c in cs])); b["opt_makespan_mean"] = float(np.mean([c["opt_makespan"] for c in cs]))
            qcfg = {}
            for c in cs:
                for qb in c["qubo"]:
                    qcfg.setdefault((qb["slot"], qb["horizon"], qb["encoding"]), []).append(qb)
            b["qubo"] = {}
            for (slot, hz, enc), qbs in qcfg.items():
                d = {"n": len(qbs), "n_vars_mean": float(np.mean([q["n_vars"] for q in qbs])), "n_unpruned_mean": float(np.mean([q["n_unpruned"] for q in qbs])),
                     "pruned_frac_mean": float(np.mean([q["pruned_frac"] for q in qbs])), "n_quadratic_mean": float(np.mean([q["n_quadratic_penalty_terms"] + q["n_onehot_pairs"] for q in qbs])),
                     "disc_ratio_true_mean": float(np.mean([q["disc"]["ratio_true"] for q in qbs])), "disc_optimal_frac": float(np.mean([q["disc"]["optimal"] for q in qbs])),
                     "disc_time_mean_s": float(np.mean([q["disc"]["time_s"] for q in qbs])), "skipped": int(sum(q.get("skipped", False) for q in qbs))}
                sa = [q["sa"] for q in qbs if "sa" in q]
                if sa:
                    vals = [x["ratio_true"] for x in sa]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
                    d["sa"] = {"n": len(sa), "ratio_true_mean": mean, "ci_lo": lo, "ci_hi": hi, "ratio_disc_mean": float(np.mean([x["ratio_disc"] for x in sa])),
                               "raw_valid_frac": float(np.mean([x["raw_valid"] for x in sa])), "raw_optimal_disc_frac": float(np.mean([x["raw_optimal_disc"] for x in sa])),
                               "raw_ratio_true_mean": float(np.mean([x["raw_ratio_true"] for x in sa])),
                               "raw_ratio_true_mean_valid": float(np.mean([x["raw_ratio_true"] for x in sa if x["raw_valid"]])) if any(x["raw_valid"] for x in sa) else None,
                               "optimal_true_frac": float(np.mean([x["ratio_true"] > 1 - 1e-9 for x in sa])), "time_mean_s": float(np.mean([x["time_s"] for x in sa]))}
                au = [q["audit"] for q in qbs if "audit" in q]
                if au:
                    g = [x for x in au if "global_argmin_feasible" in x]; o = [x for x in au if "n_feasible_assignments" in x]
                    d["audit"] = {"n": len(au), "n_global": len(g), "global_argmin_feasible_frac": float(np.mean([x["global_argmin_feasible"] for x in g])) if g else None,
                                  "global_argmin_optimal_frac": float(np.mean([x["global_argmin_is_optimal"] for x in g])) if g else None,
                                  "n_onehot": len(o), "onehot_argmin_optimal_frac": float(np.mean([x["onehot_argmin_is_optimal"] for x in o])) if o else None,
                                  "energy_equals_objective_frac": float(np.mean([x["energy_equals_objective"] for x in o])) if o else None,
                                  "spearman_mean": float(np.mean([x["spearman_energy_vs_objective"] for x in o])) if o else None,
                                  "spearman_min": float(np.min([x["spearman_energy_vs_objective"] for x in o])) if o else None,
                                  "n_optimal_schedules_mean": float(np.mean([x["n_optimal_schedules"] for x in o])) if o else None,
                                  "n_feasible_mean": float(np.mean([x["n_feasible_assignments"] for x in o])) if o else None}
                qa = [q["qaoa"] for q in qbs if "qaoa" in q]
                if qa:
                    d["qaoa"] = {"n": len(qa), "n_vars_mean": float(np.mean([q["n_vars"] for q in qbs if "qaoa" in q]))}
                    for qk in qa[0]:
                        d["qaoa"][qk] = {"ratio_true_mean": float(np.mean([x[qk]["ratio_true"] for x in qa])), "p_feasible_mean": float(np.mean([x[qk]["p_feasible"] for x in qa])),
                                         "best_sample_valid_frac": float(np.mean([x[qk]["best_sample_valid"] for x in qa])), "time_mean_s": float(np.mean([x[qk]["time_s"] for x in qa]))}
                b["qubo"][f"slot{slot}_h{hz}_{enc}"] = d
            a[key] = b
        agg[kind] = a

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, kind in zip(axes, ("pipeline", "random")):
        rs = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["J"])
        if not rs:
            continue
        for mth, st in (("fifo", "k:x"), ("heft", "k--v"), ("local_search", "g-o")):
            ax.plot([r["J"] for r in rs], [r["lam"]["0.0"]["methods"][mth]["ratio"] for r in rs], st, ms=4, alpha=.7, label=mth)
        key = f"slot1_h1.3_makespan"
        pts = [(r["J"], qb["sa"]["ratio_true"]) for r in rs for qb in r["lam"]["0.0"]["qubo"] if qb["slot"] == 1 and qb["horizon"] == 1.3 and qb["encoding"] == "makespan" and "sa" in qb]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "b-s", ms=4, alpha=.7, label="SA-QUBO (slot 1, T = 1.3 HEFT, makespan enc.)")
        ax.set_title(kind); ax.set_xlabel("jobs J"); ax.set_ylabel("OPT / method (makespan)"); ax.set_ylim(0.4, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "ratio_vs_J.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (slot, hz), st in (((1, 1.0), "b-o"), ((1, 1.3), "b--s"), ((5, 1.0), "r-o"), ((5, 1.3), "r--s")):
        pts = sorted((c["J"], c["n_vars"]) for c in counts if c["slot"] == slot and c["horizon"] == hz)
        pts_r = sorted((r["J"], qb["n_vars"]) for r in rows for qb in r["lam"]["0.0"]["qubo"] if qb["slot"] == slot and qb["horizon"] == hz and qb["encoding"] == "makespan")
        allp = sorted(pts_r + pts)
        if allp:
            ax.plot([p[0] for p in allp], [p[1] for p in allp], st, ms=3, alpha=.7, label=f"slot {slot} min, T = {hz} × HEFT")
    unp = sorted((c["J"], c["n_unpruned"]) for c in counts if c["slot"] == 1 and c["horizon"] == 1.0)
    if unp:
        ax.plot([p[0] for p in unp], [p[1] for p in unp], "k:", label="unpruned J·M·T (slot 1, tight)")
    ax.set_yscale("log"); ax.set_xlabel("jobs J"); ax.set_ylabel("qubits (makespan encoding)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "qubits_vs_J.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, c in (("pipeline", "C0"), ("random", "C1")):
        xs, ys = [], []
        for slot in slots:
            vals = [qb["disc"]["ratio_true"] for r in rows if r["kind"] == kind for qb in r["lam"]["0.0"]["qubo"] if qb["slot"] == slot and qb["horizon"] == 1.3 and qb["encoding"] == "makespan"]
            if vals:
                xs.append(slot); ys.append(np.mean(vals))
        if xs:
            ax.plot(xs, ys, "-o", color=c, label=f"{kind}: exact optimum of the slotted problem")
    ax.set_xlabel("slot length [min]"); ax.set_ylabel("OPT / discretised OPT (true minutes)"); ax.set_ylim(0.6, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "discretisation_loss.png", dpi=150); plt.close(fig)

    qrows = [(r["name"], qb) for r in rows for qb in r["lam"]["0.0"]["qubo"] if "qaoa" in qb]
    if qrows:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        keys = list(qrows[0][1]["qaoa"]); xs = np.arange(len(keys))
        ax.bar(xs - 0.2, [np.mean([qb["qaoa"][k]["p_feasible"] for _, qb in qrows]) for k in keys], 0.4, label="P(sample feasible)")
        ax.bar(xs + 0.2, [np.mean([qb["qaoa"][k]["ratio_true"] for _, qb in qrows]) for k in keys], 0.4, label="OPT / makespan after repair")
        ax.set_xticks(xs); ax.set_xticklabels(keys, rotation=20); ax.set_ylim(0, 1.05); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
        ax.set_title(f"QAOA on {len(qrows)} QUBO configurations with <= 20 qubits")
        fig.tight_layout(); fig.savefig(out / "qaoa_feasibility.png", dpi=150); plt.close(fig)

    write_results(args.out, {"n_instances": len(insts), "solver_seed": solver_seed, "slots": slots, "horizons": horizons, "lams": lams, "ls_iters": ls_iters,
                             "milp_time_limit_s": milp_limit, "qaoa": qaoa_cfg, "sa_reads": "100 if n <= 300 else 30",
                             "qubo_caps": {"max_vars": max_vars, "max_quadratic": max_quad}, "scale_v": scale_v, "count_v": count_v,
                             "penalties": "A = B = C = objective range + 1", "runner_prices_usd_per_min": [0.008, 0.032, 0.08, 0.07]},
                  {"per_kind": agg, "scaling": scaling, "qubit_counts": counts}, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
