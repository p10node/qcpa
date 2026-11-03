"""Integer factoring as a QUBO: the annealing-factoring claims audited. See README.

Sections (all written to <out>/results.json, log in <out>/run.log, figures in <out>/*.png):
  pilot      Rosenberg penalty weight lambda chosen on separate pilot instances (seed + 1000)
  encoding   variable counts / coefficient ranges of six encodings vs bit length (n = 4 .. 32)
  audit      exhaustive (<= 24 variables): ground states, gap, spurious 1-flip minima, steepest-descent basins,
             energy-vs-distance-to-factors proxy audit; the quartic (N - pq)^2 landscape over p, q bits
  solvers    SA (dwave-neal, 3 anneal lengths), random-restart local search, dSB, PIMC-SQA, uniform control
  variants   SA at one anneal length on the block-2, direct+elim and symmetry-broken encodings
  classical  trial division, Pollard-Brent rho, Fermat, exact MILP (HiGHS)
  named      the integers of the annealing-factoring literature
  qaoa       QAOA p <= 2 on the smallest non-trivial instance
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np

from qcore import get_backend
from qubo_factoring.common import parse_args, write_results
from qubo_factoring.data import semiprimes, Semiprime, h32
from qubo_factoring.encoding import build
from qubo_factoring.audit import audit, direct_landscape
from qubo_factoring import bench, classical, metrics, plots

FULL = dict(n_enc=list(range(4, 33)), k_inst=5, n_solve=list(range(4, 27)), sa_sweeps=[16, 128, 1024],
            sa_budget={16: 2 ** 19, 128: 2 ** 19, 1024: 2 ** 19}, stop_k=30, ls_restarts=2 ** 15, uniform_draws=2 ** 16, dsb_max_n=20,
            dsb=dict(trajectories=256, steps=512, rounds=4), sqa_max_n=14,
            sqa=dict(reads=64, P=16, T=0.005, steps=128, rounds=4), var_sweeps=128, var_budget=2 ** 17,
            var_max_n=22, audit_max_vars=24, milp_per_n=3, milp_limit=10.0, pilot_n=[12, 14, 16],
            pilot_lams=[0.25, 0.5, 1.0, 2.0, 4.0], pilot_reads=2048, named_budget=2 ** 20, named_22bit_budget=2 ** 21, fit_min_n=12,
            qaoa=dict(p_max=2, grid=24, restarts=4), stop_after_empty=2)
QUICK = dict(n_enc=list(range(4, 21)), k_inst=3, n_solve=list(range(4, 15)), sa_sweeps=[64],
             sa_budget={64: 2 ** 14}, stop_k=20, ls_restarts=2 ** 12, uniform_draws=2 ** 12, dsb_max_n=12,
             dsb=dict(trajectories=64, steps=256, rounds=1), sqa_max_n=10,
             sqa=dict(reads=16, P=8, T=0.005, steps=64, rounds=1), var_sweeps=64, var_budget=2 ** 12,
             var_max_n=12, audit_max_vars=16, milp_per_n=1, milp_limit=5.0, pilot_n=[10, 12],
             pilot_lams=[1.0, 2.0], pilot_reads=256, named_budget=2 ** 13, named_22bit_budget=2 ** 12, fit_min_n=8,
             qaoa=dict(p_max=1, grid=8, restarts=1), stop_after_empty=2)
NAMED = [  # integer, where it appears
    (143, "Xu et al. 2012 (NMR adiabatic, 4 qubits); Jiang et al. 2018 (12 qubits)"),
    (56153, "Dattani & Bryans 2014 (same 4-qubit Hamiltonian as 143)"),
    (59989, "Jiang et al. 2018 (59 logical qubits)"),
    (376289, "Jiang et al. 2018 (D-Wave 2000Q, 94 logical qubits)"),
    (1005973, "Peng et al. 2019 (D-Wave 2000Q)"),
    (1028171, "Wang, Hu, Yao & Wang 2020 (88 qubits, qbsolv)"),
    (2269753, "Wang et al. 2024 (D-Wave Advantage, '22-bit RSA integer')"),
    (8219999, "record cited by Willsch et al. 2024 (23 bits, D-Wave)"),
]


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()


def factor_pair(N: int) -> Semiprime:
    d, _ = classical.trial_division(N)
    return Semiprime(N, d, N // d)


def lg(x):
    return float(np.log2(x)) if x and np.isfinite(x) and x > 0 else None


# ----------------------------------------------------------------------------- sections
def run_pilot(cfg, seed, log):
    """Choose lambda on pilot instances (instance seed + 1000), SA with the middle anneal length."""
    sweeps = cfg["sa_sweeps"][len(cfg["sa_sweeps"]) // 2]
    rows = {}
    for lam in cfg["pilot_lams"]:
        ps, js = [], []
        for n in cfg["pilot_n"]:
            for sp in semiprimes(n, 3, seed + 1000):
                enc = build(sp, lam=lam)
                if enc.n_vars == 0:
                    continue
                r = bench.sa_arm(enc, sweeps, sweeps * cfg["pilot_reads"], 10 ** 9, h32("pilot", sp.N, lam, seed))
                ps.append(r["p"]); js.append((r["k"] + 0.5) / (r["n"] + 1.0))
        rows[str(lam)] = {"mean_p": float(np.mean(ps)), "median_p": float(np.median(ps)), "n": len(ps),
                          "mean_log10_p_jeffreys": float(np.mean(np.log10(js)))}
        log(f"[pilot] lam={lam}: mean P(success)/read = {rows[str(lam)]['mean_p']:.4f}, geometric mean (Jeffreys) "
            f"{10 ** rows[str(lam)]['mean_log10_p_jeffreys']:.4f} (n={len(ps)}, {sweeps} sweeps)")
    best = max(rows, key=lambda k: rows[k]["mean_log10_p_jeffreys"])
    log(f"[pilot] chosen lam = {best}")
    return float(best), {"sweeps": sweeps, "rows": rows, "chosen": float(best)}


def run_encoding(insts, lam, log):
    out = {}
    for n, sps in insts.items():
        rows = []
        for sp in sps:
            row = {"N": sp.N, "p": sp.p, "q": sp.q, "bp": sp.bp, "bq": sp.bq}
            for name, kw in bench.VARIANTS.items():
                if kw.get("sym_break") and sp.bp != sp.bq:
                    continue
                enc = build(sp, lam=lam, **kw)
                x = enc.planted()
                e_pl = enc.qubo.energy(x)
                info = {k: v for k, v in enc.info.items() if k != "rules"}
                info["planted_energy"] = e_pl
                info["exceeds_float64"] = bool(enc.info["qubo_max"] * max(1, enc.n_vars) ** 2 > 2 ** 53)
                info["planted_decodes"] = bool(enc.success(x)[0])
                if name == "table+elim":
                    info["rules"] = enc.info["rules"]
                    info["solved_by_preprocessing"] = bench.solved_outright(enc)
                row[name] = info
            rows.append(row)
        out[str(n)] = rows
        m = {v: np.median([r[v]["n_vars"] for r in rows if v in r]) for v in bench.VARIANTS if any(v in r for r in rows)}
        log(f"[encoding] n={n:2d}: " + " ".join(f"{k}={v:g}" for k, v in m.items()) +
            f" | free pq bits {np.median([r['table+elim']['free_pq'] for r in rows]):g}/{np.median([r['bp'] + r['bq'] - 4 for r in rows]):g}")
    return out


def run_audit(insts, lam, cfg, log):
    out = {}
    for n, sps in insts.items():
        rows = []
        for sp in sps:
            row = {"N": sp.N}
            for name in ("table+elim", "direct+elim", "table+elim+sym", "table", "direct"):
                kw = bench.VARIANTS[name]
                if kw.get("sym_break") and sp.bp != sp.bq:
                    continue
                enc = build(sp, lam=lam, **kw)
                if enc.n_vars > cfg["audit_max_vars"]:
                    continue
                a = audit(enc, cfg["audit_max_vars"])
                a["max_coef"] = enc.info["qubo_max"]
                row[name] = a
            row["quartic_pq"] = direct_landscape(sp, max_free=22)
            rows.append(row)
        out[str(n)] = rows
        ex = [r["table+elim"] for r in rows if "table+elim" in r and r["table+elim"]["n_vars"] > 0]
        if ex:
            log(f"[audit] n={n:2d}: {len(ex)} exhaustive table+elim instances, ground states all factors: "
                f"{all(a['ground_all_factor'] for a in ex)}, spurious minima median {np.median([a['n_spurious_minima'] for a in ex]):g}, "
                f"basin(GS) median {np.median([a['basin_ground'] for a in ex]):.4f}")
    return out


def run_solvers(insts, lam, cfg, seed, log):
    out = {}; empty_run = {}
    arms_all = [f"SA{s}" for s in cfg["sa_sweeps"]] + ["LS", "dSB", "SQA"]
    stopped = set()
    for n in cfg["n_solve"]:
        rows = []
        for sp in insts[n]:
            t0 = time.perf_counter()
            enc = build(sp, lam=lam)
            row = {"N": sp.N, "n_vars": enc.n_vars, "free_pq": enc.info["free_pq"]}
            row["uniform"] = bench.uniform_arm(enc, cfg["uniform_draws"], h32("uniform", sp.N, seed))
            for s in cfg["sa_sweeps"]:
                if f"SA{s}" not in stopped:
                    row[f"SA{s}"] = bench.sa_arm(enc, s, cfg["sa_budget"][s], cfg["stop_k"], h32("SA", s, sp.N, seed))
            if "LS" not in stopped:
                row["LS"] = bench.ls_arm(enc, cfg["ls_restarts"], cfg["stop_k"], h32("LS", sp.N, seed))
            if n <= cfg["dsb_max_n"] and enc.n_vars > 0:
                d = cfg["dsb"]
                row["dSB"] = bench.dsb_arm(enc, d["trajectories"], d["steps"], d["rounds"], cfg["stop_k"], h32("dSB", sp.N, seed))
            if n <= cfg["sqa_max_n"] and enc.n_vars > 0:
                q = cfg["sqa"]
                row["SQA"] = bench.sqa_arm(enc, q["reads"], q["P"], q["T"], q["steps"], q["rounds"], cfg["stop_k"], h32("SQA", sp.N, seed))
            row["time_s"] = time.perf_counter() - t0
            rows.append(row)
            log(f"[solvers] n={n:2d} N={sp.N:>9d} vars={enc.n_vars:3d} F={enc.info['free_pq']:2d} | " +
                " ".join(f"{a}={row[a]['k']}/{row[a]['n']}" for a in arms_all if a in row) +
                f" | U p={row['uniform']['p_exact']:.2e} [{row['time_s']:.1f}s]")
        if not rows:
            continue
        out[str(n)] = rows
        for a in arms_all[:-2]:
            if a in stopped:
                continue
            if all(a in r and r[a]["k"] == 0 for r in rows):
                empty_run[a] = empty_run.get(a, 0) + 1
                if empty_run[a] >= cfg["stop_after_empty"]:
                    stopped.add(a); log(f"[solvers] {a}: no success at {empty_run[a]} consecutive sizes -> stopped after n={n}")
            else:
                empty_run[a] = 0
    return out


def run_variants(insts, lam, cfg, seed, log):
    out = {}
    s = cfg["var_sweeps"]
    for n in cfg["n_solve"]:
        if n > cfg["var_max_n"]:
            break
        rows = []
        for sp in insts[n]:
            row = {"N": sp.N}
            for name in ("table+elim", "block2+elim", "direct+elim", "table+elim+sym"):
                kw = bench.VARIANTS[name]
                if kw.get("sym_break") and sp.bp != sp.bq:
                    continue
                enc = build(sp, lam=lam, **kw)
                r = bench.sa_arm(enc, s, cfg["var_budget"], cfg["stop_k"], h32("var", name, sp.N, seed))
                r.update({"n_vars": enc.n_vars, "qubo_range": enc.info["qubo_range"]})
                row[name] = r
            rows.append(row)
        if not rows:
            continue
        out[str(n)] = rows
        log(f"[variants] n={n:2d}: " + " ".join(
            f"{v}: P={np.median([r[v]['p'] for r in rows if v in r]):.4f}" for v in ("table+elim", "block2+elim", "direct+elim", "table+elim+sym")
            if any(v in r for r in rows)))
    return out


def run_classical(insts, cfg, seed, log):
    out = {}
    for n, sps in insts.items():
        rows = []
        for i, sp in enumerate(sps):
            t_td, (d, k_td) = classical.timed(classical.trial_division, sp.N, repeats=7)
            t_rho, (g, k_rho) = classical.timed(classical.pollard_brent, sp.N, h32("rho", sp.N, seed), repeats=7)
            t_f, (f, k_f) = classical.timed(classical.fermat, sp.N, repeats=3)
            row = {"N": sp.N, "trial": {"divisions": k_td, "time_s": t_td, "ok": d in (sp.p, sp.q)},
                   "rho": {"evals": k_rho, "time_s": t_rho, "ok": g in (sp.p, sp.q)},
                   "fermat": {"iters": k_f, "time_s": t_f, "ok": f in (sp.p, sp.q)}}
            if i < cfg["milp_per_n"]:
                row["milp"] = classical.milp_factor(sp, cfg["milp_limit"])
            rows.append(row)
        out[str(n)] = rows
        ml = [r["milp"] for r in rows if "milp" in r]
        log(f"[classical] n={n:2d}: trial {np.median([r['trial']['divisions'] for r in rows]):g} div "
            f"({np.median([r['trial']['time_s'] for r in rows]) * 1e6:.1f} us), rho {np.median([r['rho']['evals'] for r in rows]):g} evals "
            f"({np.median([r['rho']['time_s'] for r in rows]) * 1e6:.1f} us), fermat {np.median([r['fermat']['iters'] for r in rows]):g} it"
            + (f", MILP {np.median([m['time_s'] for m in ml]):.2f} s solved {sum(m['solved'] for m in ml)}/{len(ml)}" if ml else ""))
    return out


def run_named(lam, cfg, sweeps_by_n, seed, log):
    out = []
    for N, src in NAMED:
        sp = factor_pair(N)
        row = {"N": N, "p": sp.p, "q": sp.q, "n": sp.n, "bp": sp.bp, "bq": sp.bq, "source": src,
               "q_minus_p": sp.q - sp.p}
        for name in ("table", "table+elim", "block2+elim", "direct+elim"):
            enc = build(sp, lam=lam, **bench.VARIANTS[name])
            row[name] = {k: enc.info[k] for k in ("n_vars", "free_pq", "qubo_range")}
            row[name]["solved_by_preprocessing"] = bench.solved_outright(enc)
        enc = build(sp, lam=lam)
        s = sweeps_by_n.get(sp.n, cfg["sa_sweeps"][len(cfg["sa_sweeps"]) // 2])
        row["SA"] = bench.sa_arm(enc, s, cfg["named_budget"], cfg["stop_k"], h32("named-SA", N, seed))
        row["SA"]["budget_sweeps"] = cfg["named_budget"]
        if N == 2269753:            # the "22-bit RSA integer": every anneal length, larger budget
            row["SA_by_sweeps"] = {}
            for s2 in cfg["sa_sweeps"]:
                r2 = bench.sa_arm(enc, s2, cfg["named_22bit_budget"], cfg["stop_k"], h32("named-22", s2, N, seed))
                r2["budget_sweeps"] = cfg["named_22bit_budget"]
                row["SA_by_sweeps"][str(s2)] = r2
                log(f"[named] 2269753 SA{s2}: {r2['k']}/{r2['n']} reads, R99 {'>' if r2['censored'] else ''}{r2['R99']:.3g}, "
                    f"TTS99 {'>' if r2['censored'] else ''}{r2['TTS99_s']:.3g} s")
        row["SA"]["sweeps"] = s
        row["LS"] = bench.ls_arm(enc, cfg["ls_restarts"], cfg["stop_k"], h32("named-LS", N, seed))
        row["uniform"] = bench.uniform_arm(enc, cfg["uniform_draws"], h32("named-U", N, seed))
        t_td, (_, k_td) = classical.timed(classical.trial_division, N, repeats=7)
        t_rho, (_, k_rho) = classical.timed(classical.pollard_brent, N, h32("rho", N, seed), repeats=7)
        t_f, (_, k_f) = classical.timed(classical.fermat, N, repeats=3)
        row["classical"] = {"trial_divisions": k_td, "trial_s": t_td, "rho_evals": k_rho, "rho_s": t_rho,
                            "fermat_iters": k_f, "fermat_s": t_f}
        out.append(row)
        log(f"[named] {N} = {sp.p} x {sp.q} ({sp.n} bits): vars {row['table+elim']['n_vars']} (b2 {row['block2+elim']['n_vars']}, "
            f"direct {row['direct+elim']['n_vars']}), SA{s} {row['SA']['k']}/{row['SA']['n']}, LS {row['LS']['k']}/{row['LS']['n']}, "
            f"U p={row['uniform']['p_exact']:.1e}, Fermat {k_f} it, trial {k_td} div ({t_td * 1e6:.1f} us)")
    return out


def named_vs_benchmark(named, per_n, solv, sweeps_by_n):
    """Each literature integer against the random balanced semiprimes of the same bit length: live p, q bits F,
    SA per-read P at the same anneal length, and both relative to the uniform guess."""
    out = []
    for r in named:
        n = r["n"]; rows = solv.get(str(n))
        d = {"N": r["N"], "n": n}
        if rows:
            s = r["SA"]["sweeps"]
            ps = [x[f"SA{s}"]["p"] for x in rows if f"SA{s}" in x]
            d.update({"bench_median_F": float(np.median([x["uniform"]["live_pq_bits"] for x in rows])),
                      "bench_median_p_SA": float(np.median(ps)) if ps else None,
                      "bench_median_p_uniform": float(np.median([x["uniform"]["p_exact"] for x in rows])),
                      "named_F": r["uniform"]["live_pq_bits"], "named_p_SA": r["SA"]["p"], "named_p_uniform": r["uniform"]["p_exact"],
                      "sweeps": s})
            if ps and np.median(ps) > 0 and r["SA"]["p"] > 0:
                d["p_SA_ratio_named_over_bench"] = r["SA"]["p"] / float(np.median(ps))
        out.append(d)
    return out


def rerun_named(out: Path, log):
    """Re-run only the literature-integer section (deterministic seeds) with the current anneal-length choice and
    merge it into results.json."""
    import json
    payload = json.loads((out / "results.json").read_text())
    cfg = dict(payload["config"]); seed = payload["seed"]; m = payload["metrics"]
    cfg["sa_budget"] = {int(k): v for k, v in cfg["sa_budget"].items()}
    sweeps_by_n = {int(k): v for k, v in m["sa_best_sweeps_by_n"].items()}
    t = time.perf_counter()
    m["named"] = run_named(m["lambda"], cfg, sweeps_by_n, seed, log)
    m["section_wall_clock_s"]["named"] = time.perf_counter() - t
    m["named_vs_benchmark"] = named_vs_benchmark(m["named"], m["per_n"], payload["details"]["solvers"], sweeps_by_n)
    from datetime import datetime, timezone
    payload["named_rerun_at"] = datetime.now(timezone.utc).isoformat()
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=float))
    log(f"[rerun-named] literature integers re-run with anneal lengths {sorted(set(r['SA']['sweeps'] for r in m['named']))}")


def reaggregate(out: Path, log):
    """Recompute every summary in metrics from the per-instance records in results.json (no new sampling)."""
    import json
    payload = json.loads((out / "results.json").read_text())
    cfg = dict(payload["config"]); seed = payload["seed"]; det = payload["details"]; m = payload["metrics"]
    per_n, fits, sweeps_by_n, enc_sum, vs_u = aggregate(cfg, det["solvers"], det["classical"], det["encoding"], seed)
    m.update({"encoding_summary": enc_sum, "audit_summary": audit_summary(det["audit"]), "per_n": per_n, "fits": fits,
              "vs_uniform": vs_u, "variants_summary": variant_summary(det["variants"], seed),
              "sa_best_sweeps_by_n": {str(k): v for k, v in sweeps_by_n.items()}})
    m["named_vs_benchmark"] = named_vs_benchmark(m["named"], per_n, det["solvers"], sweeps_by_n)
    from datetime import datetime, timezone
    payload["reaggregated_at"] = datetime.now(timezone.utc).isoformat()
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=float))
    plots.make_all(payload, out)
    log(f"[reaggregate] summaries recomputed from {out / 'results.json'} details")


def run_qaoa(insts, lam, cfg, be, seed, log):
    """QAOA on the benchmark instance with the most variables in [6, 12] (statevector, so <= 12 qubits)."""
    from qubo_factoring import qaoa
    cands = [(build(sp, lam=lam).n_vars, sp) for n in sorted(insts) for sp in insts[n]]
    cands = [c for c in cands if 6 <= c[0] <= 12]
    if not cands:
        return None
    _, sp = max(cands, key=lambda c: (c[0], -c[1].N))
    enc = build(sp, lam=lam)
    t0 = time.perf_counter()
    q = cfg["qaoa"]
    r = qaoa.run(enc, be, q["p_max"], q["grid"], q["restarts"], seed)
    r["time_s"] = time.perf_counter() - t0
    sa = bench.sa_arm(enc, 16, 16 * 4096, 10 ** 9, h32("qaoa-SA", sp.N, seed))
    r["SA16_p"] = sa["p"]; r["SA16_evals"] = sa["evals_per_sample"]
    ls = bench.ls_arm(enc, 4096, 10 ** 9, h32("qaoa-LS", sp.N, seed))
    r["LS_p"] = ls["p"]; r["LS_evals"] = ls["evals_per_sample"]
    log(f"[qaoa] N={sp.N} ({enc.n_vars} qubits): uniform {r['uniform_p_success']:.3f}, " +
        ", ".join(f"p={k}: P={v['p_success']:.3f} (E={v['energy']:.3f})" for k, v in r["layers"].items()) +
        f", p=1 oracle-angle P={r['p1_grid_oracle_p_success']:.3f}; SA16 per read {sa['p']:.3f}; LS per restart {ls['p']:.3f} [{r['time_s']:.1f}s]")
    return r


# ----------------------------------------------------------------------------- aggregation
def aggregate(cfg, solv, clas, enc_tab, seed):
    arms = [f"SA{s}" for s in cfg["sa_sweeps"]] + ["LS", "dSB", "SQA"]
    per_n = {}
    for n in cfg["n_solve"]:
        rows = solv.get(str(n))
        if not rows:
            continue
        d = {"n_instances": len(rows)}
        for a in arms + ["uniform"]:
            rr = [r[a] for r in rows if a in r]
            if not rr:
                continue
            le = [np.log10(max(x["E99_exact"] if a == "uniform" else x["E99"], 1.0)) for x in rr]
            lr = [np.log10(max(x["R99_exact"] if a == "uniform" else x["R99"], 1.0)) for x in rr]
            ps = [x["p_exact"] if a == "uniform" else x["p"] for x in rr]
            d[a] = {"p": metrics.ci(ps, seed=seed), "log10_E99": metrics.ci(le, seed=seed), "log10_R99": metrics.ci(lr, seed=seed),
                    "n_censored": int(sum(x.get("censored", False) for x in rr)) if a != "uniform" else 0, "n": len(rr),
                    "p_repaired": metrics.ci([x["p_repaired"] for x in rr], seed=seed),
                    "p_ub": metrics.ci([x["p_exact"] if a == "uniform" else (x["p"] if x["k"] > 0 else 3.0 / x["n"]) for x in rr], seed=seed),
                    "time_per_sample_s": float(np.median([x["time_per_sample_s"] for x in rr])),
                    "log10_TTS99_s": metrics.ci([np.log10(max(x["TTS99_s"], 1e-12)) for x in rr if a != "uniform"], seed=seed)}
            fd = [x["fail_mean_distance"] for x in rr if x.get("fail_mean_distance") is not None]
            if fd:
                d[a]["fail_mean_distance"] = float(np.mean(fd))
        c = clas.get(str(n), [])
        if c:
            d["trial_log10_div"] = metrics.ci([np.log10(r["trial"]["divisions"]) for r in c], seed=seed)
            d["rho_log10_evals"] = metrics.ci([np.log10(max(r["rho"]["evals"], 1)) for r in c], seed=seed)
            d["trial_time_s"] = float(np.median([r["trial"]["time_s"] for r in c]))
            d["rho_time_s"] = float(np.median([r["rho"]["time_s"] for r in c]))
        d["uniform_live_pq_bits"] = float(np.median([r["uniform"]["live_pq_bits"] for r in rows]))
        d["mean_distance_uniform"] = float(np.mean([r["uniform"]["mean_distance"] for r in rows]))
        per_n[str(n)] = d
    # SA at its per-size best anneal length (min median log10 E99 among the settings; censored values enter as bounds)
    # Among settings whose median is uncensored; if every setting is censored at this n, keep the previous size's choice
    # (a censored E99 is a lower bound set by the read count, not a measurement).
    sweeps_by_n = {}; prev = None
    for n in sorted(per_n, key=int):
        d = per_n[n]
        have = [s for s in cfg["sa_sweeps"] if f"SA{s}" in d and d[f"SA{s}"]["log10_E99"]["stat"] is not None]
        unc = [(d[f"SA{s}"]["log10_E99"]["stat"], s) for s in have if d[f"SA{s}"]["n_censored"] * 2 < d[f"SA{s}"]["n"]]
        if unc:
            best = min(unc)[1]
        elif prev in have:
            best = prev
        elif have:
            best = min((d[f"SA{s}"]["log10_E99"]["stat"], s) for s in have)[1]
        else:
            continue
        prev = best; sweeps_by_n[int(n)] = best
        d["SA*"] = dict(d[f"SA{best}"]); d["SA*"]["sweeps"] = best
    # paired comparison with the exact uniform guess on the same instance
    vs_u = {}
    for arm in ["SA*", "LS", "dSB", "SQA"] + [f"SA{s}" for s in cfg["sa_sweeps"]]:
        pooled_p, pooled_e, by_n, sizes = [], [], {}, []
        for n in cfg["n_solve"]:
            rows = solv.get(str(n))
            if not rows:
                continue
            if arm == "SA*" and n not in sweeps_by_n:
                continue
            a = f"SA{sweeps_by_n[n]}" if arm == "SA*" else arm
            rr = [(r[a], r["uniform"]) for r in rows if a in r]
            if not rr:
                continue
            censored = any(x["k"] == 0 for x, _ in rr)
            # MLE p; a size enters the pooled comparison only if no instance is censored (k = 0), because any
            # smoothing of k = 0 (Jeffreys, rule of three) would credit the arm with successes it never had
            lp = [np.log10(max(x["p"], 1e-300) / u["p_exact"]) for x, u in rr]
            le = [np.log10(x["E99"] / u["E99_exact"]) for x, u in rr]
            by_n[str(n)] = {"log10_p_ratio": metrics.ci(lp, stat=np.mean, seed=seed) if not censored else None,
                            "log10_E99_ratio_lower_bound": metrics.ci(le, stat=np.mean, seed=seed), "censored": censored}
            if n >= cfg["fit_min_n"] and not censored:
                pooled_p += lp; pooled_e += le; sizes.append(n)
        vs_u[arm] = {"by_n": by_n, "pooled_log10_p_ratio": metrics.ci(pooled_p, stat=np.mean, seed=seed),
                     "pooled_log10_E99_ratio": metrics.ci(pooled_e, stat=np.mean, seed=seed), "n_pooled": len(pooled_p),
                     "pooled_sizes": sizes}
    # scaling exponents: log2(cost) per instance vs n, sizes n >= fit_min_n where the arm's median is uncensored
    fits = {}
    def logs_for(arm, key):
        res = {}
        for n in cfg["n_solve"]:
            rows = solv.get(str(n))
            if not rows or n < cfg["fit_min_n"]:
                continue
            if arm == "SA*":
                if n not in sweeps_by_n:
                    continue
                a = f"SA{sweeps_by_n[n]}"
            else:
                a = arm
            rr = [r[a] for r in rows if a in r]
            if not rr:
                continue
            if arm != "uniform" and sum(x["censored"] for x in rr) * 2 >= len(rr):
                continue
            res[n] = [np.log2(max(x[key + ("_exact" if arm == "uniform" else "")], 1.0)) for x in rr]
        return res
    for arm in ["SA*", "LS", "dSB", "uniform"] + [f"SA{s}" for s in cfg["sa_sweeps"]]:
        for key in ("E99", "R99"):
            lb = logs_for(arm, key)
            fits[f"{arm}_{key}"] = metrics.fit_exponent(sorted(lb), lb, seed=seed)
    for arm, key in (("trial", "divisions"), ("rho", "evals")):
        lb = {n: [np.log2(max(r[arm][key], 1)) for r in clas[str(n)]] for n in cfg["n_enc"] if str(n) in clas and n >= cfg["fit_min_n"]}
        fits[f"{arm}_{key}"] = metrics.fit_exponent(sorted(lb), lb, seed=seed)
    lb = {n: [np.log2(max(r["milp"]["time_s"], 1e-4)) for r in clas[str(n)] if "milp" in r] for n in cfg["n_enc"] if str(n) in clas and n >= cfg["fit_min_n"]}
    lb = {n: v for n, v in lb.items() if v}
    fits["milp_time_s"] = metrics.fit_exponent(sorted(lb), lb, seed=seed)
    # encoding summary per n
    enc_sum = {}
    for n, rows in enc_tab.items():
        e = {}
        for v in bench.VARIANTS:
            rr = [r[v] for r in rows if v in r]
            if rr:
                e[v] = {k: float(np.median([x[k] for x in rr])) for k in ("n_vars", "n_aux", "n_carry", "free_pq", "qubo_range",
                                                                          "ising_range", "unit_gap_after_autoscale", "qubo_max")}
                e[v]["min_n_vars"] = float(min(x["n_vars"] for x in rr)); e[v]["max_n_vars"] = float(max(x["n_vars"] for x in rr))
                e[v]["planted_energy_zero"] = bool(all(abs(x["planted_energy"]) < 0.5 for x in rr))
                e[v]["any_exceeds_float64"] = bool(any(x["exceeds_float64"] for x in rr))
                e[v]["planted_decodes"] = bool(all(x["planted_decodes"] for x in rr))
        e["free_pq_before"] = float(np.median([r["bp"] + r["bq"] - 4 for r in rows]))
        e["frac_solved_by_preprocessing"] = float(np.mean([r["table+elim"]["solved_by_preprocessing"] for r in rows]))
        e["frac_pq_bits_fixed"] = float(np.mean([1 - r["table+elim"]["free_pq"] / max(1, r["bp"] + r["bq"] - 4) for r in rows]))
        e["bp_bq"] = sorted({f"{r['bp']}+{r['bq']}" for r in rows})
        enc_sum[n] = e
    return per_n, fits, sweeps_by_n, enc_sum, vs_u


def variant_summary(var, seed):
    """Paired comparison per instance: log10 of the Jeffreys-smoothed per-read P and of E99 (sweeps x variables)
    for each variant relative to table+elim, pooled over sizes with at least one success in either arm."""
    out = {}
    for v in ("block2+elim", "direct+elim", "table+elim+sym"):
        dp, de, wins, losses, sizes = [], [], 0, 0, set()
        for n, rows in var.items():
            for r in rows:
                if v not in r or "table+elim" not in r:
                    continue
                a, b = r["table+elim"], r[v]
                if a["k"] == 0 and b["k"] == 0:
                    continue
                ja = (a["k"] + 0.5) / (a["n"] + 1); jb = (b["k"] + 0.5) / (b["n"] + 1)
                dp.append(np.log10(jb / ja))
                de.append(np.log10(metrics.r99(jb) * b["evals_per_sample"]) - np.log10(metrics.r99(ja) * a["evals_per_sample"]))
                wins += int(jb > ja); losses += int(jb < ja); sizes.add(int(n))
        out[v] = {"log10_p_ratio": metrics.ci(dp, stat=np.mean, seed=seed), "log10_E99_ratio": metrics.ci(de, stat=np.mean, seed=seed),
                  "higher_p": wins, "lower_p": losses, "sizes": sorted(sizes)}
    per_n = {}
    for n, rows in var.items():
        per_n[n] = {v: {"median_p": float(np.median([r[v]["p"] for r in rows if v in r])),
                        "median_n_vars": float(np.median([r[v]["n_vars"] for r in rows if v in r])),
                        "n": sum(v in r for r in rows)}
                    for v in ("table+elim", "block2+elim", "direct+elim", "table+elim+sym") if any(v in r for r in rows)}
    return {"paired": out, "per_n": per_n}


def audit_pooled(aud, min_vars: int = 10):
    """Over every exhaustively audited encoding: exactness counts; over those with >= min_vars variables: the
    energy-vs-distance proxy statistics."""
    out = {"n_audited": 0, "all_ground_are_factors": True, "planted_is_ground": True, "max_vars": 0, "by_variant": {}}
    for rows in aud.values():
        for r in rows:
            for v, a in r.items():
                if v in ("N", "quartic_pq") or not isinstance(a, dict) or not a.get("exhaustive") or a["n_vars"] == 0:
                    continue
                out["n_audited"] += 1; out["max_vars"] = max(out["max_vars"], a["n_vars"])
                out["all_ground_are_factors"] &= bool(a["ground_all_factor"]); out["planted_is_ground"] &= bool(a["planted_is_ground"])
                b = out["by_variant"].setdefault(v, {"n": 0, "proxy": []})
                b["n"] += 1
                if a["n_vars"] >= min_vars and "proxy" in a:
                    b["proxy"].append(a["proxy"])
    for v, b in out["by_variant"].items():
        pr = b.pop("proxy")
        ra = [p["spearman_energy_distance_all"] for p in pr if p["spearman_energy_distance_all"] is not None]
        rl = [p["spearman_energy_distance_low1pct"] for p in pr if p["spearman_energy_distance_low1pct"] is not None]
        fe = [p for p in pr if p["first_excited_mean_distance"] is not None]
        b.update({"n_proxy": len(pr), "min_vars": min_vars})
        if ra:
            b.update({"spearman_all_median": float(np.median(ra)), "spearman_all_min": float(min(ra)), "spearman_all_max": float(max(ra))})
        if rl:
            b.update({"spearman_low1pct_median": float(np.median(rl)), "spearman_low1pct_min": float(min(rl)), "spearman_low1pct_max": float(max(rl))})
        if fe:
            b.update({"first_excited_mean_distance": float(np.mean([p["first_excited_mean_distance"] for p in fe])),
                      "uniform_mean_distance": float(np.mean([p["uniform_mean_distance"] for p in fe])),
                      "first_excited_frac_decode_factor": float(np.mean([p["first_excited_frac_decode_factor"] for p in fe]))})
    return out


def audit_summary(aud):
    out = {"pooled": audit_pooled(aud)}
    for n, rows in aud.items():
        d = {}
        for v in ("table+elim", "direct+elim", "table+elim+sym", "table", "direct"):
            ex = [r[v] for r in rows if v in r and r[v].get("exhaustive") and r[v]["n_vars"] > 0]
            if not ex:
                continue
            d[v] = {"n": len(ex), "n_vars_median": float(np.median([a["n_vars"] for a in ex])),
                    "all_ground_are_factors": bool(all(a["ground_all_factor"] for a in ex)),
                    "planted_is_ground": bool(all(a["planted_is_ground"] for a in ex)),
                    "n_ground": sorted({a["n_ground"] for a in ex}),
                    "gap_values": sorted({a["gap"] for a in ex if a["gap"] is not None}),
                    "gap_over_max_coef_median": float(np.median([a["gap_over_max_coef"] for a in ex if a["gap_over_max_coef"]])) if any(a["gap_over_max_coef"] for a in ex) else None,
                    "spurious_minima_median": float(np.median([a["n_spurious_minima"] for a in ex])),
                    "frac_spurious_minima_median": float(np.median([a["frac_spurious_minima"] for a in ex])),
                    "basin_ground_median": float(np.median([a["basin_ground"] for a in ex])),
                    "basin_factor_median": float(np.median([a["basin_factor"] for a in ex])),
                    "uniform_factor_median": float(np.median([a["uniform_factor"] for a in ex]))}
            pr = [a["proxy"] for a in ex if "proxy" in a]
            if pr:
                d[v]["spearman_all_median"] = float(np.median([p["spearman_energy_distance_all"] for p in pr if p["spearman_energy_distance_all"] is not None]))
                vals = [p["spearman_energy_distance_low1pct"] for p in pr if p["spearman_energy_distance_low1pct"] is not None]
                d[v]["spearman_low1pct_median"] = float(np.median(vals)) if vals else None
                d[v]["first_excited_mean_distance"] = float(np.mean([p["first_excited_mean_distance"] for p in pr if p["first_excited_mean_distance"] is not None]))
                d[v]["uniform_mean_distance"] = float(np.mean([p["uniform_mean_distance"] for p in pr]))
                d[v]["first_excited_frac_decode_factor"] = float(np.mean([p["first_excited_frac_decode_factor"] for p in pr if p["first_excited_frac_decode_factor"] is not None]))
        qa = [r["quartic_pq"] for r in rows if r["quartic_pq"].get("exhaustive") and r["quartic_pq"]["free"] > 0]
        if qa:
            d["quartic_pq"] = {"n": len(qa), "free_median": float(np.median([a["free"] for a in qa])),
                               "spurious_minima_median": float(np.median([a["n_spurious_minima"] for a in qa])),
                               "basin_ground_median": float(np.median([a["basin_ground"] for a in qa])),
                               "uniform_ground_median": float(np.median([a["uniform_ground"] for a in qa]))}
        if d:
            out[n] = d
    return out


def main():
    def extra(p):
        p.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
        p.add_argument("--rerun-named", action="store_true",
                       help="re-run only the literature-integer section into <out>/results.json (after --reaggregate)")
        p.add_argument("--reaggregate", action="store_true",
                       help="recompute the summaries in <out>/results.json from its per-instance records, then redraw")
    args = parse_args("Integer factoring as a QUBO: annealing-factoring claims audited", extra)
    out = Path(args.out)
    if args.replot:
        import json
        plots.make_all(json.loads((out / "results.json").read_text()), out)
        return
    if args.reaggregate or args.rerun_named:
        with open(out / "run.log", "a") as f:
            lg = lambda *a: (print(*a, flush=True), f.write(" ".join(map(str, a)) + "\n"), f.flush())
            if args.reaggregate:
                reaggregate(out, lg)
            if args.rerun_named:
                rerun_named(out, lg)
                reaggregate(out, lg)
        return
    t0 = time.perf_counter()
    log = Log(out / "run.log")
    cfg = QUICK if args.quick else FULL
    be = get_backend(args.backend or "aer", seed=args.seed)
    log(f"[setup] backend={be.name} seed={args.seed} quick={args.quick}")
    insts = {n: semiprimes(n, cfg["k_inst"], args.seed) for n in cfg["n_enc"]}
    # solver sets: the first k instances of the same seeded draw that preprocessing does not solve outright
    solve_sets = {}
    for n in cfg["n_solve"]:
        pool = semiprimes(n, 8 * cfg["k_inst"], args.seed)
        nt = [sp for sp in pool if not bench.solved_outright(build(sp))][:cfg["k_inst"]]
        solve_sets[n] = nt
        log(f"[setup] n={n:2d}: {len(nt)} non-trivial solver instances (pool {len(pool)})")
    T = {}
    t = time.perf_counter(); lam, pilot = run_pilot(cfg, args.seed, log); T["pilot"] = time.perf_counter() - t
    t = time.perf_counter(); enc_tab = run_encoding(insts, lam, log); T["encoding"] = time.perf_counter() - t
    t = time.perf_counter(); aud = run_audit({n: insts[n] for n in cfg["n_enc"] if n <= 16}, lam, cfg, log); T["audit"] = time.perf_counter() - t
    t = time.perf_counter(); solv = run_solvers(solve_sets, lam, cfg, args.seed, log); T["solvers"] = time.perf_counter() - t
    t = time.perf_counter(); var = run_variants(solve_sets, lam, cfg, args.seed, log); T["variants"] = time.perf_counter() - t
    t = time.perf_counter(); clas = run_classical(insts, cfg, args.seed, log); T["classical"] = time.perf_counter() - t
    per_n, fits, sweeps_by_n, enc_sum, vs_u = aggregate(cfg, solv, clas, enc_tab, args.seed)
    t = time.perf_counter(); named = run_named(lam, cfg, sweeps_by_n, args.seed, log); T["named"] = time.perf_counter() - t
    t = time.perf_counter(); qa = run_qaoa(solve_sets, lam, cfg, be, args.seed, log); T["qaoa"] = time.perf_counter() - t
    for k, v in fits.items():
        if v["alpha"] is not None:
            log(f"[fit] {k}: log2 cost ~ {v['alpha']:.3f} n  [{v['lo']:.3f}, {v['hi']:.3f}] over n = {v['sizes'][0]}..{v['sizes'][-1]}")
    named_cmp = named_vs_benchmark(named, per_n, solv, sweeps_by_n)
    metrics_out = {"named_vs_benchmark": named_cmp, "lambda": lam, "pilot": pilot, "encoding_summary": enc_sum, "audit_summary": audit_summary(aud),
                   "per_n": per_n, "fits": fits, "vs_uniform": vs_u, "variants_summary": variant_summary(var, args.seed), "sa_best_sweeps_by_n": {str(k): v for k, v in sweeps_by_n.items()},
                   "named": named, "qaoa": qa, "section_wall_clock_s": T}
    details = {"encoding": enc_tab, "audit": aud, "solvers": solv, "variants": var, "classical": clas}
    config = {k: v for k, v in cfg.items()}
    config.update({"quick": args.quick, "instances": {str(n): [[s.N, s.p, s.q] for s in v] for n, v in insts.items()},
                   "solver_instances": {str(n): [[s.N, s.p, s.q] for s in v] for n, v in solve_sets.items()}})
    payload = write_results(out, config, metrics_out, be.name, args.seed, t0, extra={"details": details})
    plots.make_all(payload, out)
    log(f"[done] wall-clock {time.perf_counter() - t0:.1f} s; sections " + ", ".join(f"{k} {v:.0f}s" for k, v in T.items()))


if __name__ == "__main__":
    main()
