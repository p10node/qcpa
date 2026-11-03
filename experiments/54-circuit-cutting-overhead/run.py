"""Gate cutting at laptop scale (README §3–§5). Sections:
  A qpd         the RZZ(θ) six-term QPD vs the RZZ channel (Choi matrices), γ(θ), the 8-term wire QPD
  B chain       kicked-Ising chain n = 16/20/24 cut in the middle, k = 1…6 cut gates (one per Floquet step),
                θ_h ∈ {0.4, 0.8}; reduced cut-edge angle θ_cut at n = 24. Per point: exact referee (Aer statevector),
                exact term sum, QPD sampler (R repetitions × N draws), equal-shot un-cut control, sign controls, MPS
  C allocation  shots per draw S (fragment cross-pairing) and 'run every sub-experiment' at equal total shots
  D qaoa        p = 1 QAOA on two 3-regular halves joined by 1…4 separator edges (one cut per edge)
  E wire        the k = 1 chain cut through one wire (γ = 4) instead of the gate (γ = 3)
  F aer_device  the n = 24, θ_h = 0.8, k ≤ 4 sweep with every fragment run on qcore's Aer backend
  G headline, figures"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from qcore import get_backend
from qcore.stats import bootstrap_ci

from circuit_cutting.common import parse_args, write_results
from circuit_cutting.circuits import (gate_cut, kicked_ising_chain, obs_cut_fraction, obs_magnetisation, obs_z, obs_zz,
                                      qaoa_p1, qaoa_p1_optimal_angles, two_block_graph, wire_cut_chain_k1)
from circuit_cutting.mps import mps_moments
from circuit_cutting.qpd import (choi, gamma_rzz, pauli_basis_inputs, qpd_channel, rzz_qpd, rzz_unitary,
                                 unitary_channel, wire_channel, wire_qpd)
from circuit_cutting.sampler import (CutEstimator, block_stats, counts_to_bits, full_circuit_moments,
                                     observable_exact, observable_per_shot, stable_seed)
from circuit_cutting.plots import make_figures

SE_TARGET = 0.02
BUDGET = 1e6


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()


def config(quick: bool) -> dict:
    if quick:
        return {"chain_n": [8, 12], "theta_h": [0.8], "k_list": [1, 2, 3], "theta_cut_reduced": [-math.pi / 8],
                "reduced_n": 12, "R": 20, "N": 500, "alloc_n": 12, "alloc_k": [1, 2, 3], "alloc_S": [1, 4, 16],
                "alloc_T": 2048, "alloc_exh_S": 4, "qaoa_half": 6, "qaoa_sep": [1, 2], "wire_n": 8,
                "aer_n": 12, "aer_k": [1, 2], "mps_n": 12, "maxcut_bruteforce": True}
    return {"chain_n": [16, 20, 24], "theta_h": [0.4, 0.8], "k_list": [1, 2, 3, 4, 5, 6],
            "theta_cut_reduced": [-math.pi / 4, -math.pi / 8, -math.pi / 16], "reduced_n": 24, "R": 24, "N": 2000,
            "alloc_n": 24, "alloc_k": [1, 2, 3, 4, 5, 6], "alloc_S": [1, 4, 16, 64], "alloc_T": 8192,
            "alloc_exh_S": 4, "qaoa_half": 12, "qaoa_sep": [1, 2, 3, 4], "wire_n": 24, "aer_n": 24,
            "aer_k": [1, 2, 3, 4], "mps_n": 24, "maxcut_bruteforce": True}


def fkey(x: float) -> str:
    return f"{x:.4f}"


def device(args, *parts):
    """A fresh seeded qcore backend for one sampled circuit (the stand-in device)."""
    return get_backend(args.backend or "aer", seed=stable_seed(args.seed, *parts))


# ======================================================================== A
def section_qpd(log) -> dict:
    out = {"rzz": {}, "wire": {}}
    for th in [-math.pi / 2, math.pi / 2, -math.pi / 4, -math.pi / 8, -math.pi / 16, 0.3, 1.1, 2.5]:
        q = rzz_qpd(th)
        U = rzz_unitary(th)
        Jq = choi(lambda r: qpd_channel(q, r))
        Ju = choi(lambda r: unitary_channel(U, r))
        pauli_err = max(float(np.abs(qpd_channel(q, P) - unitary_channel(U, P)).max()) for _, P in pauli_basis_inputs(2))
        out["rzz"][fkey(th)] = {"theta": th, "gamma": q.gamma, "gamma_formula": gamma_rzz(th), "n_terms": len(q.terms),
                                "choi_max_abs_err": float(np.abs(Jq - Ju).max()), "pauli_basis_max_err": pauli_err,
                                "coefs": [float(c) for c in q.coefs]}
        log(f"[A] rzz θ={th:+.4f}: γ={q.gamma:.4f} (1+2|sinθ|={gamma_rzz(th):.4f}) Choi err {np.abs(Jq - Ju).max():.1e}")
    wq = wire_qpd()
    werr = max(float(np.abs(wire_channel(P) - P).max()) for _, P in pauli_basis_inputs(1))
    out["wire"] = {"gamma": wq.gamma, "n_terms": len(wq.terms), "pauli_basis_max_err": werr}
    log(f"[A] wire: γ={wq.gamma} {len(wq.terms)} terms, identity-channel err {werr:.1e}")
    return out


# ======================================================================== B
def chain_point(args, cfg, be, log, n, theta_h, theta_cut, k, do_mps=False, time_exact=False) -> dict:
    name = f"chain{n}_th{theta_h}_tc{fkey(theta_cut)}_k{k}"
    R, N = cfg["R"], cfg["N"]
    full = kicked_ising_chain(n, k, theta_h, theta_cut=theta_cut)
    prob = gate_cut(full, list(range(n // 2)))
    a, b = n // 2 - 1, n // 2
    obs = [obs_z(0), obs_z(a), obs_z(b), obs_zz(a, b), obs_magnetisation(n)]
    monos = sorted({tuple(sorted(m)) for o in obs for _, m in o.terms})
    rec = {"n": n, "theta_h": theta_h, "theta_cut": theta_cut, "k": k, "gamma_per_cut": gamma_rzz(theta_cut),
           "Gamma": prob.gamma, "Gamma2": prob.gamma ** 2, "fragment_qubits": prob.sizes,
           "n_sub_experiments": {s: 5 ** k for s in ("L", "R")}, "gates_full": len(full.gates),
           "obs_names": [o.name for o in obs], "time": {}}
    t0 = time.perf_counter()
    p = be.probabilities(full)
    rec["time"]["full_statevector_s"] = time.perf_counter() - t0
    mom = full_circuit_moments(p, n, monos)
    del p
    exact = {o.name: observable_exact(o, mom) for o in obs}
    rec["exact"] = exact

    ce = CutEstimator(prob, obs)
    if time_exact:
        t0 = time.perf_counter(); ce.enumerate(); rec["time"]["cut_exact_enumeration_s"] = time.perf_counter() - t0
    d = ce.draw(R * N, np.random.default_rng(stable_seed(args.seed, name, "draw")))
    rq = ce.requests(d, 1, stable_seed(args.seed, name, "shots"))
    t0 = time.perf_counter()
    ce.enumerate(rq)
    rec["time"]["cut_tree_with_sampling_s"] = time.perf_counter() - t0
    ex = ce.exact()
    rec["time"]["contract_s"] = ce.t_contract
    pd = ce.per_draw(d, rq, np.random.default_rng(stable_seed(args.seed, name, "xi")))
    rec["distinct_sub_experiments_drawn"] = {s: len(d["groups"][s]) for s in ("L", "R")}

    t0 = time.perf_counter()
    res = device(args, name, "uncut").run(full, shots=R * N)
    bits = counts_to_bits(res.counts, np.random.default_rng(stable_seed(args.seed, name, "uncut-shuffle")))
    rec["time"]["uncut_shots_s"] = time.perf_counter() - t0

    rec["obs"] = {}
    for o in obs:
        e = exact[o.name]
        cut = block_stats(pd[o.name]["est"], R, e, seed=stable_seed(name, o.name))
        unc = block_stats(observable_per_shot(o, bits), R, e, seed=stable_seed(name, o.name, "u"))
        r = {"exact": e, "cut_exact_term_sum": ex[o.name]["cut_exact"],
             "decomposition_err": abs(ex[o.name]["cut_exact"] - e), "cut": cut, "uncut": unc,
             "var_theory": ex[o.name].get("var_theory_S1"),
             "overhead_measured": cut["var_per_draw"] / unc["var_per_draw"] if unc["var_per_draw"] > 0 else None,
             "controls": {}}
        for cn in ("control_no_meas_sign", "control_no_sign", "control_random_sign"):
            st = block_stats(pd[o.name][cn], R, e, seed=stable_seed(name, o.name, cn))
            r["controls"][cn] = {"exact_value": ex[o.name][cn], "exact_bias": ex[o.name][cn] - e,
                                 "sampled_bias": st["bias"], "sampled_bias_ci": st["bias_ci"], "rmse": st["rmse"]}
        rec["obs"][o.name] = r
    if do_mps:
        rec["mps"] = {}
        for chi in sorted({max(1, 2 ** (k - 1)), 2 ** k}):
            mm = mps_moments(full, chi, monos)
            vals = {o.name: observable_exact(o, mm["values"]) for o in obs}
            rec["mps"][str(chi)] = {"max_abs_err": max(abs(vals[o.name] - exact[o.name]) for o in obs),
                                    "max_abs_diff_to_cut_term_sum": max(abs(vals[o.name] - rec["obs"][o.name]["cut_exact_term_sum"]) for o in obs),
                                    "err": {o.name: vals[o.name] - exact[o.name] for o in obs},
                                    "time_s": mm["time_s"], "max_bond": mm["max_bond"],
                                    "fidelity_estimate": mm["fidelity_estimate"]}
    zz = rec["obs"][f"Z{a}Z{b}"]
    log(f"[B] {name}: Γ={prob.gamma:.2f} decomp err {max(r['decomposition_err'] for r in rec['obs'].values()):.1e} "
        f"| ZZ exact {zz['exact']:+.4f} cut bias {zz['cut']['bias']:+.3f} [{zz['cut']['bias_ci'][0]:+.3f},{zz['cut']['bias_ci'][1]:+.3f}] "
        f"var {zz['cut']['var_per_draw']:.1f} (th {zz['var_theory']:.1f}) uncut var {zz['uncut']['var_per_draw']:.3f} "
        f"| t_sv {rec['time']['full_statevector_s']:.2f}s tree {rec['time']['cut_tree_with_sampling_s']:.2f}s"
        + (f" mps(χ={2 ** k}) err {rec['mps'][str(2 ** k)]['max_abs_err']:.1e}" if do_mps else ""))
    return rec


def fit_slope(ks, vs) -> dict:
    ks = np.asarray(ks, float); vs = np.asarray(vs, float)
    ok = vs > 0
    if ok.sum() < 2:
        return {"slope": float("nan"), "gamma_eff": float("nan")}
    sl, ic = np.polyfit(ks[ok], np.log(vs[ok]), 1)
    return {"slope": float(sl), "intercept": float(ic), "gamma_eff": float(math.exp(sl / 2))}


def section_chain(args, cfg, be, log) -> dict:
    out = {"points": {}, "fits": {}, "budget": {}}
    nmax = max(cfg["chain_n"])
    for n in cfg["chain_n"]:
        for th in cfg["theta_h"]:
            for k in cfg["k_list"]:
                rec = chain_point(args, cfg, be, log, n, th, -math.pi / 2, k, do_mps=(n == cfg["mps_n"]),
                                  time_exact=(n == nmax))
                out["points"][f"{n}|{th}|{fkey(-math.pi / 2)}|{k}"] = rec
    for tc in cfg["theta_cut_reduced"]:
        for k in cfg["k_list"]:
            th = max(cfg["theta_h"])
            rec = chain_point(args, cfg, be, log, cfg["reduced_n"], th, tc, k)
            out["points"][f"{cfg['reduced_n']}|{th}|{fkey(tc)}|{k}"] = rec
    # fits of log var vs k and the shot budget, per (n, θ_h, θ_cut) series
    series = {}
    for key, rec in out["points"].items():
        n, th, tc, k = key.split("|")
        series.setdefault(f"{n}|{th}|{tc}", []).append(rec)
    for skey, recs in series.items():
        recs = sorted(recs, key=lambda r: r["k"])
        g = recs[0]["gamma_per_cut"]
        f = {"gamma_per_cut": g, "two_ln_gamma": 2 * math.log(g), "obs": {}}
        b = {"gamma_per_cut": g, "obs": {}}
        for oname in recs[0]["obs_names"]:
            ks = [r["k"] for r in recs]
            vs = [r["obs"][oname]["cut"]["var_per_draw"] for r in recs]
            f["obs"][oname] = fit_slope(ks, vs)
            shots = [r["obs"][oname]["cut"]["shots_for_se_0.02"] for r in recs]
            shots_hi = [r["obs"][oname]["cut"]["shots_for_se_0.02_ci"][1] for r in recs]
            under = [k for k, s_ in zip(ks, shots) if s_ <= BUDGET]
            uncut = [r["obs"][oname]["uncut"]["shots_for_se_0.02"] for r in recs]
            # theory: per-shot variance ≤ Γ² for ±1-valued strings -> k_max = floor(ln(budget·SE²)/(2 ln γ))
            b["obs"][oname] = {"k": ks, "shots_for_se_0.02": shots, "shots_ci_hi": shots_hi,
                               "uncut_shots_for_se_0.02": uncut,
                               "k_max_measured_within_budget": max(under) if under else 0,
                               "first_k_over_budget_measured": next((k for k, s_ in zip(ks, shots) if s_ > BUDGET), None)}
        b["k_max_bound"] = int(math.floor(math.log(BUDGET * SE_TARGET ** 2) / (2 * math.log(g))))
        out["fits"][skey] = f
        out["budget"][skey] = b
        log(f"[B] fit {skey}: 2lnγ={2 * math.log(g):.3f}; slopes "
            + ", ".join(f"{o}={f['obs'][o]['slope']:.3f}" for o in f["obs"]) + f"; k_max(bound, 1e6 shots)={b['k_max_bound']}")
    return out


# ======================================================================== C
def section_allocation(args, cfg, be, log) -> dict:
    n, th = cfg["alloc_n"], max(cfg["theta_h"])
    a, b = n // 2 - 1, n // 2
    R, T = cfg["R"], cfg["alloc_T"]
    out = {"n": n, "theta_h": th, "T_shots_per_rep": T, "R": R, "S_list": cfg["alloc_S"],
           "exhaustive_S": cfg["alloc_exh_S"], "points": {}}
    for k in cfg["alloc_k"]:
        name = f"alloc{n}_k{k}"
        full = kicked_ising_chain(n, k, th)
        prob = gate_cut(full, list(range(n // 2)))
        obs = [obs_zz(a, b), obs_magnetisation(n)]
        ce = CutEstimator(prob, obs)
        p = be.probabilities(full)
        mom = full_circuit_moments(p, n, sorted({tuple(sorted(m)) for o in obs for _, m in o.terms}))
        del p
        exact = {o.name: observable_exact(o, mom) for o in obs}
        rec = {"k": k, "Gamma2": prob.gamma ** 2, "exact": exact, "sampled": {}, "time": {}}
        draws, reqs = {}, {"L": [], "R": []}
        for S in cfg["alloc_S"]:
            d = ce.draw(R * (T // S), np.random.default_rng(stable_seed(args.seed, name, "draw", S)))
            rq = ce.requests(d, S, stable_seed(args.seed, name, "shots", S))
            draws[S] = (d, rq)
            for s in ("L", "R"):
                reqs[s].append(rq[s])
        t0 = time.perf_counter()
        ce.enumerate(reqs)
        rec["time"]["sampled_all_S_s"] = time.perf_counter() - t0
        ex = ce.exact()
        for S, (d, rq) in draws.items():
            pd = ce.per_draw(d, rq)
            r = {}
            for i, o in enumerate(obs):
                st = block_stats(pd[o.name]["est"], R, exact[o.name], seed=stable_seed(name, o.name, S))
                r[o.name] = {"var_per_draw": st["var_per_draw"], "var_ci": st["var_ci"],
                             "var_per_shot": st["var_per_draw"] * S,
                             "var_per_shot_ci": [x * S for x in st["var_ci"]],
                             "var_per_shot_theory": (ce.var_theory_product(i, S) * S if o.pauli_product else None),
                             "bias": st["bias"], "bias_ci": st["bias_ci"]}
            rec["sampled"][str(S)] = r
        Se = cfg["alloc_exh_S"]
        t0 = time.perf_counter()
        exh = ce.exhaustive(R, Se, stable_seed(args.seed, name, "exhaustive"))
        rec["time"]["exhaustive_s"] = time.perf_counter() - t0
        cost = ce.frag["L"].n_patterns * Se
        rec["exhaustive"] = {"S_per_sub_experiment": Se, "shots_per_rep": cost, "sub_experiments_per_side": ce.frag["L"].n_patterns}
        for i, o in enumerate(obs):
            v = exh[o.name]
            vv = bootstrap_ci(v, stat=lambda x: np.var(x, ddof=1), seed=stable_seed(name, o.name, "exh"))
            bb = bootstrap_ci(v - exact[o.name], seed=stable_seed(name, o.name, "exhb"))
            th_ = ce.var_theory_exhaustive(i, Se) * cost if o.pauli_product else None
            rec["exhaustive"][o.name] = {"var_of_estimate": vv[0], "var_per_shot": vv[0] * cost,
                                         "var_per_shot_ci": [vv[1] * cost, vv[2] * cost],
                                         "var_per_shot_theory": th_,
                                         "bias": bb[0], "bias_ci": [bb[1], bb[2]],
                                         "shots_for_se_0.02": max(vv[0] * cost / SE_TARGET ** 2, cost),
                                         "shots_for_se_0.02_theory": (max(th_ / SE_TARGET ** 2, cost) if th_ else None)}
        out["points"][str(k)] = rec
        zz = f"Z{a}Z{b}"
        log(f"[C] k={k} Γ²={prob.gamma ** 2:.0f}: per-shot var ZZ " + ", ".join(
            f"S={S}: {rec['sampled'][str(S)][zz]['var_per_shot']:.1f} (th {rec['sampled'][str(S)][zz]['var_per_shot_theory']:.1f})"
            for S in cfg["alloc_S"]) + f"; exhaustive(S'={Se}, {cost} shots/rep): {rec['exhaustive'][zz]['var_per_shot']:.1f} (th {rec['exhaustive'][zz]['var_per_shot_theory']:.1f})"
            f" | M: S=1 {rec['sampled']['1']['M']['var_per_shot']:.1f}, exhaustive {rec['exhaustive']['M']['var_per_shot']:.1f}")
    return out


# ======================================================================== D
def maxcut_bruteforce(G, n) -> tuple[int, float]:
    t0 = time.perf_counter()
    x = np.arange(2 ** n, dtype=np.uint32)
    cut = np.zeros(2 ** n, dtype=np.int16)
    for u, v in G.edges():
        cut += (((x >> (n - 1 - u)) ^ (x >> (n - 1 - v))) & 1).astype(np.int16)
    return int(cut.max()), time.perf_counter() - t0


def section_qaoa(args, cfg, be, log) -> dict:
    R, N = cfg["R"], cfg["N"]
    nh = cfg["qaoa_half"]
    n = 2 * nh
    out = {"n": n, "n_half": nh, "graph_seed": args.seed, "points": {}}
    for ns in cfg["qaoa_sep"]:
        name = f"qaoa{n}_sep{ns}"
        G, left, sep = two_block_graph(nh, ns, seed=args.seed)
        gam, bet, ana = qaoa_p1_optimal_angles(G)
        full = qaoa_p1(G, gam, bet)
        prob = gate_cut(full, left)
        a, b = sep[0]
        obs = [obs_cut_fraction(G), obs_zz(a, b), obs_z(a)]
        monos = sorted({tuple(sorted(m)) for o in obs for _, m in o.terms})
        t0 = time.perf_counter(); p = be.probabilities(full); t_sv = time.perf_counter() - t0
        mom = full_circuit_moments(p, n, monos)
        del p
        exact = {o.name: observable_exact(o, mom) for o in obs}
        ce = CutEstimator(prob, obs)
        d = ce.draw(R * N, np.random.default_rng(stable_seed(args.seed, name, "draw")))
        rq = ce.requests(d, 1, stable_seed(args.seed, name, "shots"))
        t0 = time.perf_counter(); ce.enumerate(rq); t_tree = time.perf_counter() - t0
        ex = ce.exact()
        pd = ce.per_draw(d, rq, np.random.default_rng(stable_seed(args.seed, name, "xi")))
        res = device(args, name, "uncut").run(full, shots=R * N)
        bits = counts_to_bits(res.counts, np.random.default_rng(stable_seed(args.seed, name, "uncut-shuffle")))
        rec = {"n_sep": ns, "separator": sep, "edges": G.number_of_edges(), "gamma_qaoa": gam, "beta_qaoa": bet,
               "rzz_angle": -gam, "gamma_per_cut": gamma_rzz(gam), "Gamma": prob.gamma, "Gamma2": prob.gamma ** 2,
               "expected_cut_analytic": ana, "exact": exact, "fragment_qubits": prob.sizes,
               "time": {"full_statevector_s": t_sv, "cut_tree_with_sampling_s": t_tree}, "obs": {}}
        if cfg["maxcut_bruteforce"]:
            cmax, tbf = maxcut_bruteforce(G, n)
            rec["maxcut_exact"] = cmax
            rec["maxcut_bruteforce_s"] = tbf
            rec["qaoa_ratio"] = exact["cut_fraction"] * G.number_of_edges() / cmax
        for o in obs:
            e = exact[o.name]
            cut = block_stats(pd[o.name]["est"], R, e, seed=stable_seed(name, o.name))
            unc = block_stats(observable_per_shot(o, bits), R, e, seed=stable_seed(name, o.name, "u"))
            r = {"exact": e, "decomposition_err": abs(ex[o.name]["cut_exact"] - e), "cut": cut, "uncut": unc,
                 "var_theory": ex[o.name].get("var_theory_S1"),
                 "overhead_measured": cut["var_per_draw"] / unc["var_per_draw"], "controls": {}}
            for cn in ("control_no_meas_sign", "control_no_sign", "control_random_sign"):
                st = block_stats(pd[o.name][cn], R, e, seed=stable_seed(name, o.name, cn))
                r["controls"][cn] = {"exact_bias": ex[o.name][cn] - e, "sampled_bias": st["bias"],
                                     "sampled_bias_ci": st["bias_ci"]}
            rec["obs"][o.name] = r
        out["points"][str(ns)] = rec
        cf = rec["obs"]["cut_fraction"]
        log(f"[D] {name}: γ_qaoa={gam:.3f} β={bet:.3f} γ_cut={gamma_rzz(gam):.3f} Γ={prob.gamma:.2f} "
            f"cut frac exact {cf['exact']:.4f} (analytic {ana / G.number_of_edges():.4f}) decomp err {cf['decomposition_err']:.1e} "
            f"bias {cf['cut']['bias']:+.4f} [{cf['cut']['bias_ci'][0]:+.4f},{cf['cut']['bias_ci'][1]:+.4f}] "
            f"var {cf['cut']['var_per_draw']:.3f} vs uncut {cf['uncut']['var_per_draw']:.4f}; shots(SE .02) "
            f"{cf['cut']['shots_for_se_0.02']:.0f} vs {cf['uncut']['shots_for_se_0.02']:.0f}"
            + (f"; maxcut {rec['maxcut_exact']} ({rec['maxcut_bruteforce_s']:.1f}s), ratio {rec['qaoa_ratio']:.3f}" if "maxcut_exact" in rec else ""))
    return out


# ======================================================================== E
def section_wire(args, cfg, be, log) -> dict:
    R, N = cfg["R"], cfg["N"]
    n = cfg["wire_n"]
    a, b = n // 2 - 1, n // 2
    out = {"n": n, "points": {}}
    for th in cfg["theta_h"]:
        recs = {}
        for kind in ("gate", "wire"):
            name = f"{kind}{n}_th{th}_k1"
            full = kicked_ising_chain(n, 1, th)
            prob = gate_cut(full, list(range(n // 2))) if kind == "gate" else wire_cut_chain_k1(n, th)
            obs = [obs_z(a), obs_z(b), obs_zz(a, b), obs_magnetisation(n)]
            monos = sorted({tuple(sorted(m)) for o in obs for _, m in o.terms})
            mom = full_circuit_moments(be.probabilities(full), n, monos)
            exact = {o.name: observable_exact(o, mom) for o in obs}
            ce = CutEstimator(prob, obs)
            d = ce.draw(R * N, np.random.default_rng(stable_seed(args.seed, name, "draw")))
            rq = ce.requests(d, 1, stable_seed(args.seed, name, "shots"))
            ce.enumerate(rq)
            ex = ce.exact()
            pd = ce.per_draw(d, rq)
            r = {"Gamma": prob.gamma, "n_terms": len(prob.qpds[0].terms), "fragment_qubits": prob.sizes,
                 "sub_experiments": {s: ce.frag[s].n_patterns for s in ("L", "R")}, "obs": {}}
            for o in obs:
                st = block_stats(pd[o.name]["est"], R, exact[o.name], seed=stable_seed(name, o.name))
                r["obs"][o.name] = {"exact": exact[o.name], "decomposition_err": abs(ex[o.name]["cut_exact"] - exact[o.name]),
                                    "var_per_draw": st["var_per_draw"], "var_ci": st["var_ci"],
                                    "var_theory": ex[o.name].get("var_theory_S1"), "bias": st["bias"],
                                    "bias_ci": st["bias_ci"], "shots_for_se_0.02": st["shots_for_se_0.02"]}
            recs[kind] = r
        recs["var_ratio_wire_over_gate"] = {o: recs["wire"]["obs"][o]["var_per_draw"] / recs["gate"]["obs"][o]["var_per_draw"]
                                            for o in recs["gate"]["obs"]}
        out["points"][str(th)] = recs
        log(f"[E] θ_h={th}: per-shot var gate (γ=3) vs wire (γ=4): " + ", ".join(
            f"{o} {recs['gate']['obs'][o]['var_per_draw']:.2f}/{recs['wire']['obs'][o]['var_per_draw']:.2f}" for o in recs["gate"]["obs"])
            + f"; decomp err wire {max(v['decomposition_err'] for v in recs['wire']['obs'].values()):.1e}")
    return out


# ======================================================================== F
def section_aer_device(args, cfg, be, log) -> dict:
    R, N = cfg["R"], cfg["N"]
    n, th = cfg["aer_n"], max(cfg["theta_h"])
    a, b = n // 2 - 1, n // 2
    out = {"n": n, "theta_h": th, "points": {}}
    for k in cfg["aer_k"]:
        name = f"aerdev{n}_k{k}"
        full = kicked_ising_chain(n, k, th)
        prob = gate_cut(full, list(range(n // 2)))
        obs = [obs_z(a), obs_zz(a, b), obs_magnetisation(n)]
        monos = sorted({tuple(sorted(m)) for o in obs for _, m in o.terms})
        mom = full_circuit_moments(be.probabilities(full), n, monos)
        exact = {o.name: observable_exact(o, mom) for o in obs}
        ce = CutEstimator(prob, obs)
        d = ce.draw(R * N, np.random.default_rng(stable_seed(args.seed, name, "draw")))
        rq_t = ce.requests(d, 1, stable_seed(args.seed, name, "tree"))
        t0 = time.perf_counter(); ce.enumerate(rq_t); t_tree = time.perf_counter() - t0
        rq_a = ce.requests(d, 1, stable_seed(args.seed, name, "aer"))
        info = {}
        for s in ("L", "R"):
            info[s] = ce.frag[s].aer_samples(lambda flat, s=s: device(args, name, s, flat), rq_a[s])
        pd_t, pd_a = ce.per_draw(d, rq_t), ce.per_draw(d, rq_a)
        rec = {"k": k, "Gamma2": prob.gamma ** 2, "aer": {s: info[s] for s in info},
               "time": {"tree_s": t_tree, "aer_s": sum(v["time_s"] for v in info.values())}, "obs": {}}
        for o in obs:
            st_t = block_stats(pd_t[o.name]["est"], R, exact[o.name], seed=stable_seed(name, o.name, "t"))
            st_a = block_stats(pd_a[o.name]["est"], R, exact[o.name], seed=stable_seed(name, o.name, "a"))
            z = (st_a["bias"] - st_t["bias"]) / math.hypot(st_a["se_mean_of_reps"], st_t["se_mean_of_reps"])
            rec["obs"][o.name] = {"exact": exact[o.name], "tree": st_t, "aer": st_a, "z_mean_diff": z,
                                  "var_ratio_aer_over_tree": st_a["var_per_draw"] / st_t["var_per_draw"]}
        out["points"][str(k)] = rec
        log(f"[F] {name}: aer {rec['time']['aer_s']:.1f}s ({info['L']['circuits']}+{info['R']['circuits']} circuits, ≤ "
            f"{max(v['max_qubits_deferred'] for v in info.values())} qubits deferred) vs tree {t_tree:.2f}s; "
            + ", ".join(f"{o}: z={rec['obs'][o]['z_mean_diff']:+.2f}, var ratio {rec['obs'][o]['var_ratio_aer_over_tree']:.3f}" for o in rec["obs"]))
    return out


# ======================================================================== G
def headline(cfg, m) -> dict:
    ch = m["chain"]
    nmax = max(cfg["chain_n"])
    th = max(cfg["theta_h"])
    dec = [r["decomposition_err"] for p in ch["points"].values() for r in p["obs"].values()]
    dec += [r["decomposition_err"] for p in m["qaoa"]["points"].values() for r in p["obs"].values()]
    cover, total = 0, 0
    for p in list(ch["points"].values()) + list(m["qaoa"]["points"].values()):
        for r in p["obs"].values():
            lo, hi = r["cut"]["bias_ci"]
            total += 1; cover += int(lo <= 0 <= hi)
    zsc = np.array([r["cut"]["bias"] / r["cut"]["se_mean_of_reps"]
                    for p in list(ch["points"].values()) + list(m["qaoa"]["points"].values()) for r in p["obs"].values()])
    a, b = nmax // 2 - 1, nmax // 2
    zz = f"Z{a}Z{b}"
    fits = {skey: {"two_ln_gamma": f["two_ln_gamma"], "slope_ZZ": f["obs"][zz]["slope"], "slope_M": f["obs"]["M"]["slope"],
                   "gamma_eff_ZZ": f["obs"][zz]["gamma_eff"], "gamma_eff_M": f["obs"]["M"]["gamma_eff"]}
            for skey, f in ch["fits"].items() if skey.startswith(f"{nmax}|{th}|")}
    budget = {skey: {"k_max_bound": b_["k_max_bound"],
                     "k_max_measured_ZZ": b_["obs"][zz]["k_max_measured_within_budget"],
                     "k_max_measured_M": b_["obs"]["M"]["k_max_measured_within_budget"]}
              for skey, b_ in ch["budget"].items() if skey.startswith(f"{nmax}|{th}|")}
    kmax = max(cfg["k_list"])
    pk = ch["points"][f"{nmax}|{th}|{fkey(-math.pi / 2)}|{kmax}"]
    ctrl = {}
    for cn in ("control_no_meas_sign", "control_no_sign", "control_random_sign"):
        ctrl[cn] = {k: max(abs(ch["points"][f"{nmax}|{th}|{fkey(-math.pi / 2)}|{k}"]["obs"][o]["controls"][cn]["exact_bias"])
                           for o in ("M", zz)) for k in cfg["k_list"]}
    alloc = m["allocation"]["points"]
    best_alloc = {}
    for k, rec in alloc.items():
        s1 = rec["sampled"]["1"][f"Z{cfg['alloc_n'] // 2 - 1}Z{cfg['alloc_n'] // 2}"]["var_per_shot"]
        opts = {f"S={S}": rec["sampled"][str(S)][f"Z{cfg['alloc_n'] // 2 - 1}Z{cfg['alloc_n'] // 2}"]["var_per_shot"] for S in cfg["alloc_S"]}
        opts["exhaustive"] = rec["exhaustive"][f"Z{cfg['alloc_n'] // 2 - 1}Z{cfg['alloc_n'] // 2}"]["var_per_shot"]
        best = min(opts, key=opts.get)
        best_alloc[k] = {"best": best, "gain_over_S1": s1 / opts[best], "Gamma2": rec["Gamma2"]}
    za = f"Z{cfg['alloc_n'] // 2 - 1}Z{cfg['alloc_n'] // 2}"
    exh_budget = {}
    for oname in (za, "M"):
        ks_ok = [int(k) for k, rec in alloc.items() if rec["exhaustive"][oname]["shots_for_se_0.02"] <= BUDGET]
        s1_ok = [int(k) for k, rec in alloc.items() if rec["sampled"]["1"][oname]["var_per_shot"] / SE_TARGET ** 2 <= BUDGET]
        exh_budget[oname] = {"k_max_exhaustive": max(ks_ok) if ks_ok else 0, "k_max_sampled_S1": max(s1_ok) if s1_ok else 0}
    return {"max_decomposition_err": max(dec), "bias_ci_covers_zero": f"{cover}/{total}",
            "bias_z_scores": {"n": int(len(zsc)), "mean": float(zsc.mean()), "sd": float(zsc.std(ddof=1)),
                              "frac_abs_gt_1.96": float((np.abs(zsc) > 1.96).mean())},
            "allocation_budget": exh_budget,
            "fits_nmax_thmax": fits, "budget_nmax_thmax": budget,
            "kmax_point": {"k": kmax, "full_statevector_s": pk["time"]["full_statevector_s"],
                           "cut_exact_enumeration_s": pk["time"].get("cut_exact_enumeration_s"),
                           "mps_exact_s": pk.get("mps", {}).get(str(2 ** kmax), {}).get("time_s"),
                           "shots_for_se_0.02_ZZ": pk["obs"][zz]["cut"]["shots_for_se_0.02"],
                           "uncut_shots_for_se_0.02_ZZ": pk["obs"][zz]["uncut"]["shots_for_se_0.02"]},
            "controls_max_abs_exact_bias": ctrl, "allocation_best": best_alloc}


def main():
    def extra(p):
        p.add_argument("--replot", action="store_true", help="redraw figures from <out>/results.json")
    args = parse_args("Gate cutting at laptop scale: measured sampling overhead vs the QPD bound", extra)
    out = Path(args.out)
    if args.replot:
        make_figures(json.loads((out / "results.json").read_text()), out)
        return
    t0 = time.perf_counter()
    cfg = config(args.quick)
    cfg.update({"se_target": SE_TARGET, "shot_budget": BUDGET, "quick": args.quick})
    log = Log(out / "run.log")
    be = get_backend(args.backend or "aer", seed=args.seed)
    log(f"backend {be.name}, seed {args.seed}, quick={args.quick}")
    m = {}
    m["qpd"] = section_qpd(log)
    m["chain"] = section_chain(args, cfg, be, log)
    m["allocation"] = section_allocation(args, cfg, be, log)
    m["qaoa"] = section_qaoa(args, cfg, be, log)
    m["wire"] = section_wire(args, cfg, be, log)
    m["aer_device"] = section_aer_device(args, cfg, be, log)
    m["headline"] = headline(cfg, m)
    log("headline", json.dumps(m["headline"], default=float))
    payload = write_results(out, cfg, m, be.name, args.seed, t0)
    make_figures(payload, out)
    log(f"wall clock {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
