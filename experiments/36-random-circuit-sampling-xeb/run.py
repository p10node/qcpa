"""Random-circuit sampling (RCS) and linear XEB on a laptop. See README.

Sections
  A  main sweep over (topology, n, depth, circuit seed): exact statevector (timed), ideal / uniform / noisy-model
     XEB, classical spoofers (product of marginals, depth truncation, patch, patch + post-selection, MPS chi),
     half-cut entanglement, and for the first seed the tensor-network single-amplitude cost.
  B  tensor-network amplitudes beyond statevector memory (n = 32-48).
  C  exact noisy XEB from the density-matrix backend (n <= 10) vs the global-depolarising model.
  D  aggregation, crossover surface, figures, results.json.
"""
from __future__ import annotations

import math
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", message=".*kahypar.*")

from qcore import get_backend
from rcs_xeb.common import parse_args, write_results
from rcs_xeb.circuits import make_spec
from rcs_xeb import xeb as X
from rcs_xeb.tn import tn_amplitude_cost, sv_cost, configure_cotengra
from rcs_xeb.mps import mps_fidelity, half_cut_entropy
from rcs_xeb.spoofers import probs_of, truncated_probs, patch_probs, product_of_marginals
from rcs_xeb.noisy import noisy_probabilities, pauli_trajectory_xeb

P1_GRID = [0.0, 1e-3, 3e-3, 1e-2, 3e-2]
TOPS = ["1d", "2d"]
N_AMPS_XEB = 1000          # amplitudes an XEB verification needs (per circuit) in the crossover definition


def config(quick: bool) -> dict:
    if quick:
        return dict(sizes=[8, 12], depths=[2, 4, 8], n_seeds=2, shots=2000,
                    mps={12: [2, 4, 8, 16, 32, 64], 8: [16, 64]}, trunc_max_n=12, entropy_max_n=12, K=10, tn_flop_cap=2e8,
                    density_n=[6], density_depths=[4, 8], density_extra=[], beyond=[],
                    traj=[(t, 8, d, p, 40) for t in TOPS for d in (4, 8) for p in (3e-3, 3e-2)])
    return dict(sizes=[8, 12, 16, 20, 24], depths=[2, 4, 8, 12, 16, 24], n_seeds=3, shots=2000,
                mps={24: [2, 4, 8, 16, 32, 64], 20: [16, 64]}, trunc_max_n=20, entropy_max_n=20, K=10, tn_flop_cap=2e9,
                density_n=[6, 8], density_depths=[4, 8, 12],
                density_extra=[(t, 10, 8, 1e-2) for t in TOPS],
                beyond=[(t, n, d) for t, ns in (("1d", (32, 48)), ("2d", (32, 40))) for n in ns for d in (4, 8, 12)],
                traj=[(t, n, d, p, 100) for t in TOPS for n in (8, 12, 16) for d in (4, 8, 12) for p in P1_GRID[1:]]
                     + [(t, 20, d, p, 48) for t in TOPS for d in (4, 12) for p in P1_GRID[1:]])


def tn_budget(top: str, n: int, d: int, quick: bool) -> tuple[float, int]:
    """(max_time per path search in s, number of independent searches; best is kept)."""
    if quick:
        return 0.3, 1
    searches = 2 if (n == 24 or (12 <= n <= 24 and d >= 12)) else 1
    if n <= 12:
        return 0.5, searches
    if n <= 16:
        return 1.5, searches
    return (8.0 if (top == "2d" and d >= 12) else 3.0), searches


def xs(p, idx):
    F, se = X.xeb_from_indices(p, idx)
    return {"xeb": F, "se": se}


def reaggregate(args):
    """Recompute metrics and figures from the raw records of an existing results.json (no simulation)."""
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    path = Path(args.out) / "results.json"
    d = json.loads(path.read_text())
    cfg = d["config"]
    agg = aggregate(d["records"], d["tn_records"], d["density_records"], cfg, cfg["seeds"], cfg["shots"])
    agg["trajectory_validation"] = aggregate_traj(d["trajectory_records"], d["records"])
    from rcs_xeb.plots import make_figures
    make_figures(agg, d["records"], d["tn_records"], d["density_records"], cfg, args.out, d["trajectory_records"])
    d["metrics"] = agg
    d["reaggregated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(d, indent=2, default=float))
    print("re-aggregated", path)


def main():
    args = parse_args("Random-circuit sampling: SV vs TN crossover, MPS chi vs depth, noisy XEB vs spoofers",
                      lambda p: p.add_argument("--reaggregate", action="store_true",
                                               help="recompute metrics/figures from an existing <out>/results.json"))
    if args.reaggregate:
        return reaggregate(args)
    t0 = time.perf_counter()
    load0 = os.getloadavg()
    configure_cotengra(4)
    cfg = config(args.quick)
    be = get_backend(args.backend, seed=args.seed)
    seeds = [args.seed + i for i in range(cfg["n_seeds"])]
    S = cfg["shots"]
    print(f"backend={be.name} seeds={seeds} load={load0}", flush=True)

    # ------------------------------------------------------------------ A. main sweep
    records, tn_records = [], []
    for top in TOPS:
        for n in cfg["sizes"]:
            for d in cfg["depths"]:
                for seed in seeds:
                    spec = make_spec(top, n, d, seed)
                    c = spec.circuit()
                    rng = np.random.default_rng([args.seed, seed, n, d, TOPS.index(top), 17])
                    ts = time.perf_counter()
                    psi = be.statevector(c)
                    t_sv = time.perf_counter() - ts
                    p = np.abs(psi) ** 2
                    p /= p.sum()
                    cdf = np.cumsum(p)
                    n1, n2 = spec.gate_counts()
                    r = {"topology": top, "n": n, "depth": d, "seed": seed, "shape": spec.shape, "n_1q": n1, "n_cz": n2,
                         "n_cut_cz": spec.n_cut_cz, "chi_exact_bound": spec.mps_exact_bond_bound(),
                         "t_sv": t_sv, "sv_cost": sv_cost(c)}
                    xid = X.ideal_xeb(p)
                    r["xeb_ideal_exact"] = xid
                    r["ideal_sampled"] = xs(p, X.sample_indices(p, S, rng, cdf))
                    r["uniform_sampled"] = xs(p, X.uniform_indices(n, S, rng))
                    # noisy device, global-depolarising model (validated against the density backend in section C)
                    r["noisy_model"] = {}
                    for p1 in P1_GRID:
                        Fr = X.fidelity_model(n1, n2, p1, form="replace")
                        Fp = X.fidelity_model(n1, n2, p1, form="pauli")
                        r["noisy_model"][str(p1)] = {"F_replace": Fr, "F_pauli": Fp, "xeb_exact_pauli": Fp * xid,
                                                     "xeb_exact_replace": Fr * xid,
                                                     **xs(p, X.sample_global_depolarising(p, Fp, S, rng, cdf))}
                    # spoofers
                    sp = {}
                    m, q = product_of_marginals(p, n)
                    sp["product_exact_marginals"] = {"exact": X.xeb_exact(p, q), **xs(p, X.sample_product(m, S, rng)),
                                                     "mean_abs_bias": float(np.mean(np.abs(m - 0.5)))}
                    del q
                    qA, qB = patch_probs(be, spec)
                    qpatch = np.kron(qA, qB)
                    sp["patch"] = {"exact": X.xeb_exact(p, qpatch), **xs(p, X.sample_patch(qA, qB, S, rng))}
                    sp[f"patch_top1of{cfg['K']}"] = {"exact": None, **xs(p, X.sample_patch(qA, qB, S, rng, K=cfg["K"]))}
                    del qpatch
                    if n <= cfg["trunc_max_n"]:
                        for k in (1, 2, 4):
                            if k > d:
                                continue
                            qk = truncated_probs(be, spec, k)
                            sp[f"truncated_k{k}"] = {"exact": X.xeb_exact(p, qk), **xs(p, X.sample_indices(qk, S, rng))}
                            if k == 1:
                                mk, qm = product_of_marginals(qk, n)
                                sp["product_truncated_marginals"] = {"exact": X.xeb_exact(p, qm), **xs(p, X.sample_product(mk, S, rng))}
                    r["mps"] = []
                    if n in cfg["mps"]:
                        for chi in cfg["mps"][n]:
                            mr = mps_fidelity(c, chi, psi, p)
                            qm = mr.pop("q")
                            mr.update(xs(p, X.sample_indices(qm, S, rng)))
                            r["mps"].append(mr)
                            sp[f"mps_chi{chi}"] = {"exact": mr["xeb_exact"], "xeb": mr["xeb"], "se": mr["se"]}
                            del qm
                    r["spoofers"] = sp
                    for name, v in sp.items():
                        target = v["exact"] if v["exact"] is not None else v["xeb"]
                        v["p1_cross"] = X.crossing_p1(target, xid, n1, n2, form="pauli")
                    r["p1_verifiable"] = X.crossing_p1(2 / math.sqrt(S), xid, n1, n2, form="pauli")
                    if n <= cfg["entropy_max_n"]:
                        r["S_half"] = half_cut_entropy(psi, n)
                    if seed == seeds[0]:
                        mt, ns_ = tn_budget(top, n, d, args.quick)
                        tn = tn_amplitude_cost(c, max_time=mt, n_searches=ns_, flop_cap=cfg["tn_flop_cap"],
                                               rng=np.random.default_rng([args.seed, n, d, 99]), psi=psi)
                        tn.update(topology=top, depth=d, sv_cost=r["sv_cost"], beyond_sv=False)
                        tn_records.append(tn)
                        tn_msg = f" TN W={tn['W']:.0f} log10C={tn['log10_cost']:.1f} t_amp={tn['t_amp']}"
                    else:
                        tn_msg = ""
                    records.append(r)
                    best = max(sp.items(), key=lambda kv: kv[1]["exact"] if kv[1]["exact"] is not None else kv[1]["xeb"])
                    print(f"[A] {top} n={n:2d} d={d:2d} s={seed} t_sv={t_sv:.3f}s XEB_ideal={xid:.3f} "
                          f"sampled={r['ideal_sampled']['xeb']:.3f}±{r['ideal_sampled']['se']:.3f} "
                          f"best spoof={best[0]}:{best[1]['exact'] if best[1]['exact'] is not None else best[1]['xeb']:.2e}{tn_msg} "
                          f"[{time.perf_counter() - t0:.0f}s]", flush=True)
                    del psi, p, cdf

    # ------------------------------------------------------------------ B. TN beyond statevector memory
    for top, n, d in cfg["beyond"]:
        spec = make_spec(top, n, d, seeds[0])
        c = spec.circuit()
        mt, ns_ = tn_budget(top, n, d, args.quick)
        tn = tn_amplitude_cost(c, max_time=mt, n_searches=ns_, flop_cap=cfg["tn_flop_cap"],
                               rng=np.random.default_rng([args.seed, n, d, 99]))
        tn.update(topology=top, depth=d, sv_cost=sv_cost(c), beyond_sv=True, sv_memory_GB=16 * 2 ** n / 1e9)
        tn_records.append(tn)
        print(f"[B] {top} n={n} d={d} TN W={tn['W']:.0f} log10C={tn['log10_cost']:.1f} t_amp={tn['t_amp']} "
              f"(SV would need {tn['sv_memory_GB']:.0f} GB) [{time.perf_counter() - t0:.0f}s]", flush=True)

    # ------------------------------------------------------------------ C. density-matrix validation (n <= 10)
    dens = []
    jobs = [(top, n, d, seed, p1) for n in cfg["density_n"] for top in TOPS for d in cfg["density_depths"]
            for seed in seeds for p1 in P1_GRID]
    jobs += [(top, n, d, seeds[0], p1) for top, n, d, p1 in cfg["density_extra"]]
    ideal_cache = {}
    for top, n, d, seed, p1 in jobs:
        spec = make_spec(top, n, d, seed)
        c = spec.circuit()
        key = (top, n, d, seed)
        if key not in ideal_cache:
            ideal_cache[key] = probs_of(be, c)
        p = ideal_cache[key]
        ts = time.perf_counter()
        # p1 = 0: the density backend with a zero-strength channel reproduces p exactly (checked in tests and once here)
        pn = noisy_probabilities(c, p1, seed=seed) if (p1 > 0 or seed == seeds[0]) else p
        t_rho = time.perf_counter() - ts
        n1, n2 = spec.gate_counts()
        xid = X.ideal_xeb(p)
        rng = np.random.default_rng([args.seed, seed, n, d, TOPS.index(top), int(p1 * 1e6), 23])
        rec = {"topology": top, "n": n, "depth": d, "seed": seed, "p1": p1, "p2": 10 * p1, "n_1q": n1, "n_cz": n2,
               "xeb_ideal_exact": xid, "xeb_noisy_exact": X.xeb_exact(p, pn), "t_density": t_rho,
               "noisy_sampled": xs(p, X.sample_indices(pn, S, rng)),
               "model_replace": X.fidelity_model(n1, n2, p1, form="replace") * xid,
               "model_pauli": X.fidelity_model(n1, n2, p1, form="pauli") * xid,
               "max_abs_dp_vs_ideal": float(np.max(np.abs(pn - p)))}
        dens.append(rec)
        print(f"[C] {top} n={n} d={d} s={seed} p1={p1:g}: exact noisy XEB={rec['xeb_noisy_exact']:.4f} "
              f"model(pauli)={rec['model_pauli']:.4f} model(replace)={rec['model_replace']:.4f} "
              f"({t_rho:.1f}s) [{time.perf_counter() - t0:.0f}s]", flush=True)

    # ------------------------------------------------------------------ C2. Pauli-trajectory Monte Carlo (n = 8-20)
    traj = []
    for top, n, d, p1, T in cfg["traj"]:
        spec = make_spec(top, n, d, seeds[0])
        p = probs_of(be, spec.circuit())
        n1, n2 = spec.gate_counts()
        xid = X.ideal_xeb(p)
        ts = time.perf_counter()
        tr = pauli_trajectory_xeb(be, spec, p1, T, np.random.default_rng([args.seed, n, d, TOPS.index(top), int(p1 * 1e6), 29]), p)
        dref = [r["xeb_noisy_exact"] for r in dens if (r["topology"], r["n"], r["depth"], r["seed"], r["p1"]) == (top, n, d, seeds[0], p1)]
        rec = {"topology": top, "n": n, "depth": d, "seed": seeds[0], "p1": p1, "xeb_ideal_exact": xid, **tr,
               "t_traj": time.perf_counter() - ts, "density_exact": dref[0] if dref else None,
               "model_replace": X.fidelity_model(n1, n2, p1, form="replace") * xid,
               "model_pauli": X.fidelity_model(n1, n2, p1, form="pauli") * xid}
        traj.append(rec)
        print(f"[C2] {top} n={n} d={d} p1={p1:g}: trajectories XEB={tr['xeb']:.4f}±{tr['se']:.4f} ({tr['sims']}/{T} sims) "
              f"density={rec['density_exact']} model(pauli)={rec['model_pauli']:.4f} [{time.perf_counter() - t0:.0f}s]", flush=True)

    # ------------------------------------------------------------------ D. aggregation
    agg = aggregate(records, tn_records, dens, cfg, seeds, S)
    agg["trajectory_validation"] = aggregate_traj(traj, records)
    from rcs_xeb.plots import make_figures
    make_figures(agg, records, tn_records, dens, cfg, args.out, traj)
    load1 = os.getloadavg()
    write_results(args.out, {**{k: v for k, v in cfg.items()}, "seeds": seeds, "p1_grid": P1_GRID, "p2_over_p1": 10,
                             "n_amps_xeb": N_AMPS_XEB, "gate_set": "Haar SU(2) u3 + CZ",
                             "load_avg_start": load0, "load_avg_end": load1},
                  agg, be.name, args.seed, t0, extra={"records": records, "tn_records": tn_records, "density_records": dens,
                                                   "trajectory_records": traj})


# ---------------------------------------------------------------------- aggregation helpers
def _cross_from_curve(p1s, ys, target):
    """Smallest p1 at which the measured curve (p1 = 0 first) drops below target; log-log interpolation between grid
    points. 0.0 if already below at p1 = 0, None if never below on the grid (i.e. > the largest p1)."""
    if ys[0] <= target:
        return 0.0
    for k in range(1, len(p1s)):
        if ys[k] <= target:
            x0, x1, y0, y1 = p1s[k - 1], p1s[k], ys[k - 1], ys[k]
            if x0 == 0:
                x0 = x1 / 10
            if y0 > 0 and y1 > 0 and target > 0:
                t = (math.log(target) - math.log(y0)) / (math.log(y1) - math.log(y0))
            else:
                t = (target - y0) / (y1 - y0)
            return float(math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0))))
    return None


def aggregate_traj(traj, records):
    rows, summ, cross = {}, {}, {}
    for r in traj:
        row = {k: r[k] for k in ("topology", "n", "depth", "p1", "xeb", "se", "T", "sims", "density_exact", "model_pauli",
                                 "model_replace", "xeb_ideal_exact")}
        row["ratio_exact_over_model_pauli"] = r["xeb"] / r["model_pauli"] if r["model_pauli"] > 0 else None
        row["z_vs_model_pauli"] = (r["xeb"] - r["model_pauli"]) / r["se"] if r["se"] > 0 else None
        row["z_vs_density"] = (r["xeb"] - r["density_exact"]) / r["se"] if (r["density_exact"] is not None and r["se"] > 0) else None
        rows[f"{r['topology']}_n{r['n']}_d{r['depth']}_p{r['p1']:g}"] = row
    for n in sorted({r["n"] for r in traj}):
        for p1 in sorted({r["p1"] for r in traj}):
            rr = [row for row in rows.values() if row["n"] == n and row["p1"] == p1 and row["xeb"] > 0.05]
            if rr:
                ratios = [x["ratio_exact_over_model_pauli"] for x in rr]
                summ[f"n{n}_p{p1:g}"] = {"mean_ratio_exact_over_model_pauli": float(np.mean(ratios)),
                                         "min_ratio": float(np.min(ratios)), "max_ratio": float(np.max(ratios)), "n_points": len(rr)}
    # spoofer crossing noise from the exact (trajectory) curve vs from the global-depolarising model, same circuit (seed)
    for (top, n, d) in sorted({(r["topology"], r["n"], r["depth"]) for r in traj}):
        tr = sorted([r for r in traj if (r["topology"], r["n"], r["depth"]) == (top, n, d)], key=lambda r: r["p1"])
        seed = tr[0]["seed"]
        rec = next((x for x in records if (x["topology"], x["n"], x["depth"], x["seed"]) == (top, n, d, seed)), None)
        if rec is None or len(tr) < 3:
            continue
        p1s = [0.0] + [r["p1"] for r in tr]
        ys = [rec["xeb_ideal_exact"]] + [r["xeb"] for r in tr]
        c = {}
        for name, v in rec["spoofers"].items():
            target = v["exact"] if v["exact"] is not None else v["xeb"]
            c[name] = {"spoofer_xeb": target, "p1_cross_exact": _cross_from_curve(p1s, ys, target) if target > 0 else None,
                       "p1_cross_model": v["p1_cross"]}
        c["_verifiable_2SE"] = {"p1_cross_exact": _cross_from_curve(p1s, ys, 2 / math.sqrt(2000)),
                                "p1_cross_model": rec["p1_verifiable"]}
        cross[f"{top}_n{n}_d{d}"] = {"seed": seed, "p1_grid": p1s, "xeb_exact": ys, "spoofers": c}
    zs = [row["z_vs_density"] for row in rows.values() if row["z_vs_density"] is not None]
    return {"rows": rows, "summary": summ, "crossing": cross,
            "max_abs_z_vs_density": float(np.max(np.abs(zs))) if zs else None}


def _mse(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0)


def aggregate(records, tn_records, dens, cfg, seeds, S):
    out = {"per_point": {}, "crossover": {}, "mps": {}, "density_validation": {}, "headline": {}}
    # ---- per (top, n, d)
    groups = {}
    for r in records:
        groups.setdefault((r["topology"], r["n"], r["depth"]), []).append(r)
    for (top, n, d), rs in groups.items():
        key = f"{top}_n{n}_d{d}"
        g = {"topology": top, "n": n, "depth": d, "n_1q": rs[0]["n_1q"], "n_cz": rs[0]["n_cz"], "n_cut_cz": rs[0]["n_cut_cz"],
             "t_sv_median": float(np.median([r["t_sv"] for r in rs])), "t_sv_min": float(np.min([r["t_sv"] for r in rs])),
             "t_sv_all": [r["t_sv"] for r in rs],
             "sv_cost": rs[0]["sv_cost"]}
        g["xeb_ideal_exact"], g["xeb_ideal_exact_se_seeds"] = _mse([r["xeb_ideal_exact"] for r in rs])
        g["xeb_ideal_sampled"], g["xeb_ideal_sampled_se_seeds"] = _mse([r["ideal_sampled"]["xeb"] for r in rs])
        g["xeb_ideal_sampled_se_samples"] = float(np.mean([r["ideal_sampled"]["se"] for r in rs]))
        g["xeb_uniform_sampled"], g["xeb_uniform_sampled_se_seeds"] = _mse([r["uniform_sampled"]["xeb"] for r in rs])
        g["noisy_model"] = {}
        for p1 in P1_GRID:
            k = str(p1)
            e, _ = _mse([r["noisy_model"][k]["xeb_exact_pauli"] for r in rs])
            er, _ = _mse([r["noisy_model"][k]["xeb_exact_replace"] for r in rs])
            sm, sse = _mse([r["noisy_model"][k]["xeb"] for r in rs])
            g["noisy_model"][k] = {"F_pauli": rs[0]["noisy_model"][k]["F_pauli"], "F_replace": rs[0]["noisy_model"][k]["F_replace"],
                                   "xeb_exact_pauli": e, "xeb_exact_replace": er, "xeb_sampled": sm, "xeb_sampled_se_seeds": sse,
                                   "xeb_sampled_se_samples": float(np.mean([r["noisy_model"][k]["se"] for r in rs]))}
        g["spoofers"] = {}
        for name in rs[0]["spoofers"]:
            vals = [r["spoofers"][name] for r in rs if name in r["spoofers"]]
            ex, exse = _mse([v["exact"] for v in vals])
            sm, sse = _mse([v["xeb"] for v in vals])
            target = ex if ex is not None else sm
            g["spoofers"][name] = {"exact": ex, "exact_se_seeds": exse, "sampled": sm, "sampled_se_seeds": sse,
                                   "sampled_se_samples": float(np.mean([v["se"] for v in vals])),
                                   "p1_cross": X.crossing_p1(target, g["xeb_ideal_exact"], g["n_1q"], g["n_cz"], form="pauli"),
                                   "p1_cross_per_seed": [v["p1_cross"] for v in vals]}
        g["p1_verifiable"] = X.crossing_p1(2 / math.sqrt(S), g["xeb_ideal_exact"], g["n_1q"], g["n_cz"], form="pauli")
        if "S_half" in rs[0]:
            g["S_half"], g["S_half_se_seeds"] = _mse([r["S_half"] for r in rs])
            g["S_page"] = (n // 2) - 1 / (2 * math.log(2)) * 2 ** (2 * (n // 2) - n)   # Page (1993), bits, equal cut
        out["per_point"][key] = g
        if rs[0]["mps"]:
            chis = [mm["chi"] for mm in rs[0]["mps"]]
            mp = {"n": n, "topology": top, "depth": d, "chis": {}}
            for i, chi in enumerate(chis):
                F, Fse = _mse([r["mps"][i]["F"] for r in rs])
                Fe, _ = _mse([r["mps"][i]["F_est"] for r in rs])
                xe, xse = _mse([r["mps"][i]["xeb_exact"] for r in rs])
                mp["chis"][str(chi)] = {"F": F, "F_se_seeds": Fse, "F_est": Fe, "xeb_exact": xe, "xeb_exact_se_seeds": xse,
                                        "t_sim_mean": float(np.mean([r["mps"][i]["t_sim"] for r in rs]))}
            ok = [chi for chi in chis if mp["chis"][str(chi)]["F"] >= 0.99]
            mp["chi_star_F099"] = min(ok) if ok else None
            per_seed = []
            for r in rs:
                oks = [m["chi"] for m in r["mps"] if m["F"] >= 0.99]
                per_seed.append(min(oks) if oks else None)
            mp["chi_star_per_seed"] = per_seed
            mp["chi_exact_bound"] = rs[0]["chi_exact_bound"]
            out["mps"][f"{top}_n{n}_d{d}"] = mp

    # ---- crossover (TN single amplitude x N_AMPS_XEB vs one statevector)
    contracted = [t for t in tn_records if t["contracted"] and t["t_contract"] and t["cost"] >= 1e7]
    rate = float(np.median([t["cost"] / t["t_contract"] for t in contracted])) if contracted else None
    small = [t for t in tn_records if t["contracted"]]
    overhead = float(np.median([min(t["t_amp_all"]) - (t["t_contract"] or 0) for t in small])) if small else None
    out["crossover"]["tn_rate_cmacs_per_s"] = rate
    out["crossover"]["tn_amp_overhead_s"] = overhead
    sv_pts = [g for g in out["per_point"].values() if g["n"] >= 16]
    sv_rate = float(np.median([g["sv_cost"] / g["t_sv_min"] for g in sv_pts])) if sv_pts else None
    out["crossover"]["sv_rate_cmacs_per_s"] = sv_rate
    table = {}
    for t in tn_records:
        est = t["t_amp"] is None
        # timings: minimum over repeats (3 amplitudes; 3 circuit seeds for SV) = least contaminated by machine load
        t_amp = min(t["t_amp_all"]) if not est else ((overhead or 0) + t["cost"] / rate if rate else None)
        row = {"topology": t["topology"], "n": t["n"], "depth": t["depth"], "W": t["W"], "log10_cost": t["log10_cost"],
               "t_search": t["t_search"], "searches": t["searches"], "t_amp": t_amp, "t_amp_estimated": est, "rel_err": t["rel_err"],
               "log10_sv_cost": math.log10(t["sv_cost"]), "beyond_sv": t["beyond_sv"], "max_time": t["max_time"]}
        g = out["per_point"].get(f"{t['topology']}_n{t['n']}_d{t['depth']}")
        t_sv = g["t_sv_min"] if g else (t["sv_cost"] / sv_rate if sv_rate else None)
        row["t_sv"] = t_sv
        row["t_sv_estimated"] = g is None
        row["log10_ratio_flops"] = math.log10(N_AMPS_XEB * max(t["cost"], 1.0) / t["sv_cost"])
        row["log10_ratio_wall"] = math.log10(N_AMPS_XEB * t_amp / t_sv) if (t_amp and t_sv) else None
        row["breakeven_amps_flops"] = t["sv_cost"] / max(t["cost"], 1.0)
        row["breakeven_amps_wall"] = t_sv / t_amp if (t_amp and t_sv) else None
        if t["beyond_sv"]:
            row["sv_memory_GB"] = t["sv_memory_GB"]
        table[f"{t['topology']}_n{t['n']}_d{t['depth']}"] = row
    out["crossover"]["table"] = table
    # smallest depth at which TN x 1000 is dearer than SV, per (top, n)
    first = {}
    for key, row in table.items():
        if row["beyond_sv"]:
            continue
        for metric in ("flops", "wall"):
            v = row[f"log10_ratio_{metric}"]
            k2 = f"{row['topology']}_n{row['n']}_{metric}"
            first.setdefault(k2, None)
            if v is not None and v > 0 and (first[k2] is None or row["depth"] < first[k2]):
                first[k2] = row["depth"]
    out["crossover"]["min_depth_where_sv_cheaper"] = first
    errs = [t["rel_err"] for t in tn_records if t["rel_err"] is not None]
    out["crossover"]["tn_vs_sv_max_rel_err"] = float(max(errs)) if errs else None

    # ---- density validation
    dg = {}
    for r in dens:
        dg.setdefault((r["topology"], r["n"], r["depth"], r["p1"]), []).append(r)
    rows = {}
    for (top, n, d, p1), rs in dg.items():
        ex, exse = _mse([r["xeb_noisy_exact"] for r in rs])
        mp_, _ = _mse([r["model_pauli"] for r in rs])
        mr_, _ = _mse([r["model_replace"] for r in rs])
        sm, sse = _mse([r["noisy_sampled"]["xeb"] for r in rs])
        rows[f"{top}_n{n}_d{d}_p{p1:g}"] = {"topology": top, "n": n, "depth": d, "p1": p1, "xeb_exact": ex, "xeb_exact_se_seeds": exse,
                                           "xeb_sampled": sm, "xeb_sampled_se_seeds": sse,
                                           "xeb_sampled_se_samples": float(np.mean([r["noisy_sampled"]["se"] for r in rs])),
                                           "model_pauli": mp_, "model_replace": mr_, "n_seeds": len(rs),
                                           "rel_err_pauli": (mp_ - ex) / ex if ex else None,
                                           "rel_err_replace": (mr_ - ex) / ex if ex else None,
                                           "t_density_mean": float(np.mean([r["t_density"] for r in rs]))}
    out["density_validation"]["rows"] = rows
    summ = {}
    for form in ("pauli", "replace"):
        for d in sorted({r["depth"] for r in dens}):
            errs = [row[f"rel_err_{form}"] for row in rows.values() if row["depth"] == d and row["p1"] > 0
                    and row[f"rel_err_{form}"] is not None and row["xeb_exact"] > 0.05]
            if errs:
                summ[f"{form}_d{d}"] = {"mean_rel_err": float(np.mean(errs)), "max_abs_rel_err": float(np.max(np.abs(errs))),
                                        "n_points": len(errs)}
    out["density_validation"]["summary"] = summ
    p0 = [r["max_abs_dp_vs_ideal"] for r in dens if r["p1"] == 0 and r["seed"] == seeds[0]]
    out["density_validation"]["p1_zero_max_abs_dp"] = float(max(p0)) if p0 else None

    # ---- headline at the largest n
    nmax = max(cfg["sizes"])
    for top in TOPS:
        for d in cfg["depths"]:
            g = out["per_point"].get(f"{top}_n{nmax}_d{d}")
            if not g:
                continue
            best_name, best = max(((k, v) for k, v in g["spoofers"].items()),
                                  key=lambda kv: kv[1]["exact"] if kv[1]["exact"] is not None else kv[1]["sampled"])
            out["headline"][f"{top}_n{nmax}_d{d}"] = {
                "xeb_ideal": g["xeb_ideal_exact"],
                "xeb_noisy_p1_1e-3": g["noisy_model"]["0.001"]["xeb_exact_pauli"],
                "xeb_noisy_p1_3e-3": g["noisy_model"]["0.003"]["xeb_exact_pauli"],
                "best_spoofer": best_name, "best_spoofer_xeb": best["exact"] if best["exact"] is not None else best["sampled"],
                "best_spoofer_p1_cross": best["p1_cross"], "p1_verifiable": g["p1_verifiable"]}
    return out


if __name__ == "__main__":
    main()
