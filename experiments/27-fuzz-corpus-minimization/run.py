"""Fuzzing seed-corpus minimisation as set cover: afl-cmin, greedy, exact ILP and set-cover reductions vs
QUBO encodings (exactly-one, slack) solved by SB, SA and QAOA on real edge-coverage of stdlib parsers;
fair sampling over the set of minimum corpora. See README."""
from __future__ import annotations
import time
import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci
from fuzzmin.common import parse_args, write_results
from fuzzmin.targets import targets
from fuzzmin.tracer import grow_corpus
from fuzzmin.instance import from_coverage, reduce_instance, lift, Instance
from fuzzmin.solvers import afl_cmin, greedy, exact_ilp, enumerate_optima, sb_minimize, repair, diversity
from fuzzmin.qubo_model import build_qubo, audit, decode, slack_qubits
from fuzzmin.qaoa import optimize, transfer_init, sample_stats


def ratio(opt, val):
    return 1.0 if val <= 0 else opt / val


def solve_classical(inst: Instance, weighted: bool, milp_limit: float) -> dict:
    f = inst.size if weighted else inst.count
    out = {}
    xe, ie = exact_ilp(inst, weighted, time_limit=milp_limit)
    opt = f(xe); out["opt"] = opt; out["exact"] = {"time_s": ie["time_s"], "optimal": ie["optimal"], "count": inst.count(xe), "bytes": inst.size(xe)}
    for label, fn in (("afl_cmin", lambda: afl_cmin(inst)), ("greedy", lambda: greedy(inst, weighted))):
        x, info = fn(); assert inst.covers(x)
        out[label] = {"value": f(x), "ratio": ratio(opt, f(x)), "count": inst.count(x), "bytes": inst.size(x), "time_s": info["time_s"], "optimal": bool(abs(f(x) - opt) < 1e-9)}
    return out, xe


def qubo_arm(core: Instance, inst: Instance, opt: float, weighted: bool, encoding: str, seed: int, be, qaoa_cfg: dict, max_vars: int, do_sb_unreduced: bool = False) -> dict:
    """SB / SA / (QAOA) on the core's QUBO; results lifted to the original instance and scored on the real objective."""
    f = inst.size if weighted else inst.count
    q, meta = build_qubo(core, encoding, weighted)
    out = {"encoding": encoding, **meta}
    if q.n > max_vars:
        out["skipped"] = True
        return out
    # SB
    r = sb_minimize(q.Q, q.offset, variant="dSB", R=64, n_steps=1000, seed=seed)
    xs = decode(r["x"], core); raw_cover = core.covers(xs)
    xr, ch = repair(core, xs, weighted); xl = lift(core, xr, inst.N); xl_raw = lift(core, xs, inst.N)
    out["sb"] = {"time_s": r["time_s"], "energy": r["energy"], "raw_cover": bool(raw_cover), "raw_value": f(xl_raw) if raw_cover else None,
                 "raw_ratio": ratio(opt, f(xl_raw)) if raw_cover else 0.0, "value": f(xl), "ratio": ratio(opt, f(xl)), "repair_changes": ch,
                 "frac_trajectories_cover": float(np.mean([core.covers(decode(x, core)) for x in r["all_x"]])),
                 "frac_trajectories_optimal": float(np.mean([core.covers(decode(x, core)) and abs(f(lift(core, decode(x, core), inst.N)) - opt) < 1e-9 for x in r["all_x"]]))}
    # SA
    t0 = time.perf_counter(); e_sa, x_sa = q.solve_sa(num_reads=100, seed=seed); t_sa = time.perf_counter() - t0
    xs = decode(x_sa, core); raw_cover = core.covers(xs); xr, ch = repair(core, xs, weighted); xl = lift(core, xr, inst.N); xl_raw = lift(core, xs, inst.N)
    out["sa"] = {"time_s": t_sa, "energy": float(e_sa), "raw_cover": bool(raw_cover), "raw_value": f(xl_raw) if raw_cover else None,
                 "raw_ratio": ratio(opt, f(xl_raw)) if raw_cover else 0.0, "value": f(xl), "ratio": ratio(opt, f(xl)), "repair_changes": ch}
    # audit
    core_opt = opt - (inst.size(lift(core, np.zeros(core.N, bool), inst.N)) if weighted else len(core.forced))
    a = audit(core, q, encoding, core_opt, weighted)
    if a is not None:
        out["audit"] = a
    # QAOA
    if q.n <= qaoa_cfg["max_qubits"] and q.n > 0:
        H = q.to_hamiltonian()
        xg, _ = greedy(core, weighted)
        warm = np.full(q.n, 0.1); warm[:core.N] = np.where(xg, 0.9, 0.1)
        out["qaoa"] = {}
        for p in range(1, qaoa_cfg["pmax"] + 1):
            for label, wv in (("uniform", None), ("warm", warm)):
                t0 = time.perf_counter()
                ang, e_opt, nfev, _ = optimize(be, H, p, transfer_init(p), warm=wv, maxiter=qaoa_cfg["maxiter"])
                st = sample_stats(be, H, ang, p, warm=wv, shots=qaoa_cfg["shots"])
                counts = st["counts"]; feas = 0; opt_hits = 0
                for b, cnt in counts.items():
                    xb = decode(np.array([int(ch) for ch in b]), core)
                    if core.covers(xb):
                        feas += cnt
                        if abs(f(lift(core, xb, inst.N)) - opt) < 1e-9:
                            opt_hits += cnt
                best_bits = min(counts, key=lambda b: H.energy_of_bitstring(b))
                xb = decode(np.array([int(ch) for ch in best_bits]), core); raw = core.covers(xb)
                xr, _ = repair(core, xb, weighted); xl = lift(core, xr, inst.N)
                out["qaoa"][f"p{p}_{label}"] = {"p_feasible": feas / qaoa_cfg["shots"], "p_optimal": opt_hits / qaoa_cfg["shots"], "best_sample_cover": bool(raw),
                                                "value": f(xl), "ratio": ratio(opt, f(xl)), "nfev": nfev, "time_s": time.perf_counter() - t0}
    return out


def fairness(core: Instance, inst: Instance, optima: list[np.ndarray], weighted: bool, seed: int, n_samples: int) -> dict:
    """Do SA and SB sample the minimum corpora uniformly? Hit counts per optimum over n_samples reads /
    trajectories, normalised entropy and total-variation distance from uniform; plus the diversity spread of
    the optima and where greedy / afl-cmin land."""
    keys = {tuple(np.flatnonzero(o)): i for i, o in enumerate(optima)}
    K = len(optima)
    q, meta = build_qubo(core, "slack", weighted)
    res = {"K": K, "n_qubits": q.n, "n_samples": n_samples}
    def tally(xs):
        hits = np.zeros(K); n_cover = 0
        for x in xs:
            xb = decode(np.asarray(x), core)
            if core.covers(xb):
                n_cover += 1
                k = keys.get(tuple(np.flatnonzero(xb)))
                if k is not None:
                    hits[k] += 1
        if hits.sum() == 0:
            return {"hits": hits.tolist(), "n_cover": n_cover, "n_optimal": 0, "entropy_norm": None, "tv_from_uniform": None, "n_optima_seen": 0}
        p = hits / hits.sum()
        H = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(K)) if K > 1 else 1.0
        tv = float(0.5 * np.abs(p - 1.0 / K).sum())
        return {"hits": hits.tolist(), "n_cover": n_cover, "n_optimal": int(hits.sum()), "entropy_norm": H, "tv_from_uniform": tv,
                "n_optima_seen": int((hits > 0).sum())}
    r = sb_minimize(q.Q, q.offset, variant="dSB", R=n_samples, n_steps=1000, seed=seed); res["sb"] = tally(r["all_x"]); res["sb"]["time_s"] = r["time_s"]
    try:
        import dimod, neal
        bqm = dimod.BinaryQuadraticModel.from_qubo({(i, j): q.Q[i, j] + (q.Q[j, i] if i != j else 0) for i in range(q.n) for j in range(i, q.n) if q.Q[i, j] or q.Q[j, i]}, offset=q.offset)
        t0 = time.perf_counter(); ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=n_samples, seed=seed)
        xs = [np.array([s[i] for i in range(q.n)]) for s in ss.samples()]
        res["sa"] = tally(xs); res["sa"]["time_s"] = time.perf_counter() - t0
    except ImportError:
        pass
    divs = [diversity(inst, lift(core, o, inst.N)) for o in optima]
    res["diversity"] = {"jaccard_min": min(d["jaccard"] for d in divs), "jaccard_max": max(d["jaccard"] for d in divs),
                        "bytes_min": min(d["bytes"] for d in divs), "bytes_max": max(d["bytes"] for d in divs),
                        "multiplicity_min": min(d["multiplicity"] for d in divs), "multiplicity_max": max(d["multiplicity"] for d in divs)}
    for label, fn in (("greedy", lambda: greedy(inst, weighted)), ("afl_cmin", lambda: afl_cmin(inst))):
        x, _ = fn(); d = diversity(inst, x)
        k = keys.get(tuple(np.flatnonzero(x[core.seed_ids])) if core.N else ())
        res[label] = {"is_optimal": k is not None, "jaccard": d["jaccard"], "bytes": d["bytes"], "multiplicity": d["multiplicity"]}
    return res


def main():
    args = parse_args("Fuzz corpus minimisation", lambda p: (p.add_argument("--pmax", type=int, default=2), p.add_argument("--shots", type=int, default=2000)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    if args.quick:
        Ns, big_N, pmax, maxiter, n_fair, milp_limit, max_vars = [300], [], 1, 40, 100, 20.0, 1200
    else:
        Ns, big_N, pmax, maxiter, n_fair, milp_limit, max_vars = [300, 1000, 3000], [10000, 100000], args.pmax, 60, 500, 60.0, 1500
    qaoa_cfg = {"pmax": pmax, "maxiter": maxiter, "shots": args.shots, "max_qubits": 20}
    rows = []
    for t in targets():
        for N in Ns:
            tg = time.perf_counter(); seeds, covs = grow_corpus(t, N, rng); t_gen = time.perf_counter() - tg
            inst = from_coverage(t.name, covs, [len(s) for s in seeds])
            row = {"target": t.name, "N": N, "E": inst.E, "gen_time_s": t_gen, "stats": inst.stats(), "unreduced_qubits": {"exactly_one": inst.N, "slack": inst.N + slack_qubits(inst)}, "obj": {}}
            for weighted in (False, True):
                key = "bytes" if weighted else "count"
                cb, xe = solve_classical(inst, weighted, milp_limit)
                tr = time.perf_counter(); core = reduce_instance(inst, weighted); cb["reduce_time_s"] = time.perf_counter() - tr
                cb["core"] = core.stats(); cb["core"]["forced_value"] = inst.size(lift(core, np.zeros(core.N, bool), inst.N)) if weighted else len(core.forced)
                xr, ir = exact_ilp(core, weighted, time_limit=milp_limit); xl = lift(core, xr, inst.N)
                cb["core_exact"] = {"time_s": ir["time_s"], "value": (inst.size if weighted else inst.count)(xl), "matches_opt": bool(abs((inst.size if weighted else inst.count)(xl) - cb["opt"]) < 1e-9), "covers": bool(inst.covers(xl))}
                cb["core_qubits"] = {"exactly_one": core.N, "slack": core.N + slack_qubits(core)}
                if core.N > 0:
                    cb["qubo"] = {enc: qubo_arm(core, inst, cb["opt"], weighted, enc, args.seed, be, qaoa_cfg, max_vars) for enc in ("exactly-one", "slack")}
                    opts, io = enumerate_optima(core, weighted, max_k=100, time_limit=milp_limit)
                    cb["optima"] = {"n": io["n"], "complete": io["complete"], "time_s": io["time_s"]}
                    if io["complete"] and 2 <= io["n"] <= 100 and core.N + slack_qubits(core) <= max_vars:
                        cb["fairness"] = fairness(core, inst, opts, weighted, args.seed, n_fair)
                else:
                    cb["optima"] = {"n": 1, "complete": True, "time_s": 0.0}
                row["obj"][key] = cb
            rows.append(row)
            c = row["obj"]["count"]
            qs = ""
            if "qubo" in c:
                for enc, qb in c["qubo"].items():
                    if qb.get("skipped"):
                        qs += f" {enc}:{qb['n_vars']}q skip"
                    else:
                        qs += f" {enc}:{qb['n_vars']}q SB={qb['sb']['ratio']:.2f}{'*' if qb['sb']['raw_cover'] else ''} SA={qb['sa']['ratio']:.2f}{'*' if qb['sa']['raw_cover'] else ''}"
                        if "audit" in qb:
                            qs += f" audit(cover={qb['audit']['global_argmin_is_cover']},opt={qb['audit']['global_argmin_is_optimal']})"
                        if "qaoa" in qb:
                            qs += " qaoa=" + ",".join(f"{v['ratio']:.2f}/{v['p_feasible']:.2f}" for v in qb["qaoa"].values())
            fz = f" fair(K={c['fairness']['K']}: SB opt={c['fairness']['sb']['n_optimal']} H={c['fairness']['sb']['entropy_norm']} SA opt={c['fairness'].get('sa', {}).get('n_optimal')} H={c['fairness'].get('sa', {}).get('entropy_norm')})" if "fairness" in c else ""
            print(f"{t.name:13s} N={N:5d} E={inst.E:4d} core={c['core']['N']}/{c['core']['E']} forced={c['core']['n_forced']} | opt={c['opt']} cmin={c['afl_cmin']['count']} greedy={c['greedy']['count']} ({c['exact']['time_s']:.2f}s) optima={c['optima']['n']}{'' if c['optima']['complete'] else '+'} |{qs}{fz}", flush=True)
    # ---------------------------------------------------------------- scaling (classical + reduction only)
    scaling = []
    for N_big in big_N:
        for t in (targets() if N_big <= 10000 else [x for x in targets() if x.name in ("html.parser", "re", "urllib.parse")]):
            tg = time.perf_counter(); seeds, covs = grow_corpus(t, N_big, rng); t_gen = time.perf_counter() - tg
            inst = from_coverage(t.name, covs, [len(s) for s in seeds])
            n_distinct = len({np.packbits(inst.A[:, i]).tobytes() for i in range(inst.N)})
            cb, _ = solve_classical(inst, False, milp_limit)
            tr = time.perf_counter(); core = reduce_instance(inst); t_red = time.perf_counter() - tr
            xr, ir = exact_ilp(core, False, time_limit=milp_limit); xl = lift(core, xr, inst.N)
            scaling.append({"target": t.name, "N": N_big, "E": inst.E, "n_distinct_coverage_sets": n_distinct, "gen_time_s": t_gen, "opt": cb["opt"], "afl_cmin": cb["afl_cmin"], "greedy": cb["greedy"], "exact": cb["exact"],
                            "reduce_time_s": t_red, "core": core.stats(), "core_exact": {"time_s": ir["time_s"], "value": inst.count(xl), "matches_opt": inst.count(xl) == cb["opt"]},
                            "unreduced_slack_qubits": inst.N + slack_qubits(inst), "core_slack_qubits": core.N + slack_qubits(core)})
            print(f"SCALE {t.name:13s} N={N_big} E={inst.E} distinct={n_distinct} opt={cb['opt']} cmin={cb['afl_cmin']['count']} greedy={cb['greedy']['count']} exact {cb['exact']['time_s']:.2f}s reduce {t_red:.1f}s core={core.N}/{core.E} core-exact {ir['time_s']:.2f}s ok={inst.count(xl) == cb['opt']} qubits {inst.N + slack_qubits(inst)} -> {core.N + slack_qubits(core)}", flush=True)

    # ---------------------------------------------------------------- aggregate
    agg = {}
    for key in ("count", "bytes"):
        cs = [r["obj"][key] for r in rows]
        a = {"n_instances": len(cs)}
        for m in ("afl_cmin", "greedy"):
            vals = [c[m]["ratio"] for c in cs]; mean, lo, hi = bootstrap_ci(vals, seed=args.seed)
            a[m] = {"ratio_mean": mean, "ci_lo": lo, "ci_hi": hi, "optimal_frac": float(np.mean([c[m]["optimal"] for c in cs])), "worst_ratio": float(min(vals)),
                    "time_mean_s": float(np.mean([c[m]["time_s"] for c in cs]))}
        a["exact"] = {"time_mean_s": float(np.mean([c["exact"]["time_s"] for c in cs])), "time_max_s": float(max(c["exact"]["time_s"] for c in cs)), "optimal_frac": float(np.mean([c["exact"]["optimal"] for c in cs]))}
        a["core"] = {"N_mean": float(np.mean([c["core"]["N"] for c in cs])), "N_max": int(max(c["core"]["N"] for c in cs)), "E_mean": float(np.mean([c["core"]["E"] for c in cs])),
                     "empty_frac": float(np.mean([c["core"]["N"] == 0 for c in cs])), "forced_frac_of_opt": float(np.mean([c["core"]["n_forced"] / max(c["exact"]["count"], 1) for c in cs])),
                     "core_exact_matches_opt_frac": float(np.mean([c["core_exact"]["matches_opt"] for c in cs])), "reduce_time_mean_s": float(np.mean([c["reduce_time_s"] for c in cs])),
                     "qubits_slack_unreduced_mean": float(np.mean([r["unreduced_qubits"]["slack"] for r in rows])), "qubits_slack_core_mean": float(np.mean([c["core_qubits"]["slack"] for c in cs])),
                     "qubits_exactly_one_core_mean": float(np.mean([c["core_qubits"]["exactly_one"] for c in cs]))}
        a["optima"] = {"n_mean": float(np.mean([c["optima"]["n"] for c in cs])), "n_max": int(max(c["optima"]["n"] for c in cs)), "degenerate_frac": float(np.mean([c["optima"]["n"] > 1 for c in cs]))}
        for enc in ("exactly-one", "slack"):
            qbs = [c["qubo"][enc] for c in cs if "qubo" in c and not c["qubo"][enc].get("skipped")]
            if not qbs:
                continue
            d = {"n": len(qbs), "n_vars_mean": float(np.mean([q["n_vars"] for q in qbs])), "n_vars_max": int(max(q["n_vars"] for q in qbs)),
                 "skipped": int(sum(1 for c in cs if "qubo" in c and c["qubo"][enc].get("skipped")))}
            for s in ("sb", "sa"):
                d[s] = {"raw_cover_frac": float(np.mean([q[s]["raw_cover"] for q in qbs])), "raw_ratio_mean": float(np.mean([q[s]["raw_ratio"] for q in qbs])),
                        "ratio_mean": float(np.mean([q[s]["ratio"] for q in qbs])), "optimal_frac": float(np.mean([q[s]["ratio"] > 1 - 1e-9 for q in qbs])),
                        "time_mean_s": float(np.mean([q[s]["time_s"] for q in qbs]))}
            d["sb"]["frac_trajectories_cover_mean"] = float(np.mean([q["sb"]["frac_trajectories_cover"] for q in qbs]))
            d["sb"]["frac_trajectories_optimal_mean"] = float(np.mean([q["sb"]["frac_trajectories_optimal"] for q in qbs]))
            au = [q["audit"] for q in qbs if "audit" in q]
            if au:
                d["audit"] = {"n": len(au), "global_argmin_cover_frac": float(np.mean([x["global_argmin_is_cover"] for x in au])), "global_argmin_optimal_frac": float(np.mean([x["global_argmin_is_optimal"] for x in au])),
                              "min_cover_energy_above_opt_frac": float(np.mean([x["min_energy_over_covers"] > x["min_objective_over_covers"] + 1e-9 for x in au if x["min_energy_over_covers"] is not None]))}
            qa = [q["qaoa"] for q in qbs if "qaoa" in q]
            if qa:
                d["qaoa"] = {"n": len(qa), "n_vars_mean": float(np.mean([q["n_vars"] for q in qbs if "qaoa" in q]))}
                for k in qa[0]:
                    d["qaoa"][k] = {"ratio_mean": float(np.mean([x[k]["ratio"] for x in qa])), "p_feasible_mean": float(np.mean([x[k]["p_feasible"] for x in qa])), "p_optimal_mean": float(np.mean([x[k]["p_optimal"] for x in qa])),
                                    "best_sample_cover_frac": float(np.mean([x[k]["best_sample_cover"] for x in qa])), "time_mean_s": float(np.mean([x[k]["time_s"] for x in qa]))}
            a[enc] = d
        fz = [c["fairness"] for c in cs if "fairness" in c]
        if fz:
            a["fairness"] = {"n": len(fz), "K_mean": float(np.mean([f["K"] for f in fz])),
                             "sb_hit_frac": float(np.mean([f["sb"]["n_optimal"] > 0 for f in fz])),
                             "sb_entropy_mean": float(np.mean([f["sb"]["entropy_norm"] for f in fz if f["sb"]["entropy_norm"] is not None])) if any(f["sb"]["entropy_norm"] is not None for f in fz) else None,
                             "sb_tv_mean": float(np.mean([f["sb"]["tv_from_uniform"] for f in fz if f["sb"]["tv_from_uniform"] is not None])) if any(f["sb"]["tv_from_uniform"] is not None for f in fz) else None,
                             "sb_optima_seen_frac": float(np.mean([f["sb"]["n_optima_seen"] / f["K"] for f in fz])), "sb_optimal_frac": float(np.mean([f["sb"]["n_optimal"] / f["n_samples"] for f in fz])),
                             "sa_hit_frac": float(np.mean([f["sa"]["n_optimal"] > 0 for f in fz if "sa" in f])),
                             "sa_entropy_mean": float(np.mean([f["sa"]["entropy_norm"] for f in fz if "sa" in f and f["sa"]["entropy_norm"] is not None])) if any("sa" in f and f["sa"]["entropy_norm"] is not None for f in fz) else None,
                             "sa_tv_mean": float(np.mean([f["sa"]["tv_from_uniform"] for f in fz if "sa" in f and f["sa"]["tv_from_uniform"] is not None])) if any("sa" in f and f["sa"]["tv_from_uniform"] is not None for f in fz) else None,
                             "sa_optima_seen_frac": float(np.mean([f["sa"]["n_optima_seen"] / f["K"] for f in fz if "sa" in f])), "sa_optimal_frac": float(np.mean([f["sa"]["n_optimal"] / f["n_samples"] for f in fz if "sa" in f])),
                             "greedy_optimal_frac": float(np.mean([f["greedy"]["is_optimal"] for f in fz])), "afl_cmin_optimal_frac": float(np.mean([f["afl_cmin"]["is_optimal"] for f in fz])),
                             "jaccard_spread_mean": float(np.mean([f["diversity"]["jaccard_max"] - f["diversity"]["jaccard_min"] for f in fz])),
                             "bytes_spread_rel_mean": float(np.mean([(f["diversity"]["bytes_max"] - f["diversity"]["bytes_min"]) / max(f["diversity"]["bytes_min"], 1) for f in fz]))}
        agg[key] = a

    # ---------------------------------------------------------------- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    names = sorted({r["target"] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(rows)); labels = [f"{r['target']}\nN={r['N']}" for r in rows]
    ax.bar(xs - 0.3, [r["obj"]["count"]["afl_cmin"]["count"] for r in rows], 0.3, label="afl-cmin")
    ax.bar(xs, [r["obj"]["count"]["greedy"]["count"] for r in rows], 0.3, label="greedy set cover")
    ax.bar(xs + 0.3, [r["obj"]["count"]["exact"]["count"] for r in rows], 0.3, label="exact (ILP)")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6, rotation=60); ax.set_ylabel("minimised corpus size (seeds)"); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "corpus_size.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for nm, c in zip(names, plt.cm.tab10.colors):
        rs = [r for r in rows if r["target"] == nm]
        ax.plot([r["N"] for r in rs], [r["unreduced_qubits"]["slack"] for r in rs], "--", color=c, alpha=.6)
        ax.plot([r["N"] for r in rs], [max(r["obj"]["count"]["core_qubits"]["slack"], 1) for r in rs], "-o", color=c, label=nm)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("corpus size N"); ax.set_ylabel("qubits, slack encoding (dashed: unreduced, solid: core)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "qubits_vs_N.png", dpi=150); plt.close(fig)
    fz = [(r["target"], r["N"], r["obj"]["count"]["fairness"]) for r in rows if "fairness" in r["obj"]["count"]]
    if fz:
        fig, axes = plt.subplots(1, min(len(fz), 4), figsize=(3.2 * min(len(fz), 4), 3.2), squeeze=False)
        for ax, (nm, N, f) in zip(axes[0], fz[:4]):
            K = f["K"]; x = np.arange(K)
            ax.bar(x - 0.2, np.array(f["sb"]["hits"]) / max(f["sb"]["n_optimal"], 1), 0.4, label="SB")
            if "sa" in f:
                ax.bar(x + 0.2, np.array(f["sa"]["hits"]) / max(f["sa"]["n_optimal"], 1), 0.4, label="SA")
            ax.axhline(1 / K, color="k", ls=":", label="uniform"); ax.set_title(f"{nm} N={N}, K={K}", fontsize=8); ax.set_xlabel("optimal corpus"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(out / "fair_sampling.png", dpi=150); plt.close(fig)
    write_results(args.out, {"Ns": Ns, "big_N": big_N, "qaoa": qaoa_cfg, "sb": {"variant": "dSB", "R": 64, "steps": 1000}, "sa_reads": 100, "fair_samples": n_fair,
                             "milp_time_limit_s": milp_limit, "max_qubo_vars": max_vars, "targets": [t.name for t in targets()]},
                  {"per_objective": agg, "scaling": scaling}, be.name, args.seed, t0, extra={"instances": rows})


if __name__ == "__main__":
    main()
