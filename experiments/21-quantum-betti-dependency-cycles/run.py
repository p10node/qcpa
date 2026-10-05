"""Quantum Betti-number estimation (LGZ) for cycle detection in software dependency graphs.

See README.md. `uv run python run.py --quick` / `uv run python run.py`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from qcore import Circuit, get_backend
from qcore.stats import bootstrap_ci

from qbetti.common import parse_args, write_results
from qbetti import lgz, plots
from qbetti import stochastic as st
from qbetti.classical import (cycle_diagnostics, degree_preserving_control,
                              euler_identity_holds, exact_betti_timed)
from qbetti.complex import clique_complex
from qbetti.graphs import all_instances, quick_instances

TOL = 1e-8


def register_consistency_check(backend, n: int = 4, m: int = 3, simplex=(0, 2)) -> dict:
    """The one place qcore's backend API is used (as in experiment 19): the QPE input state
    --- X gates preparing a k-simplex on the register, Hadamards on the m ancillas --- is built
    both as a qcore Circuit and by the numpy construction used inside qpe_ancilla_probs."""
    c = Circuit(m + n)
    for v in simplex:
        c.x(m + v)              # qubit 0 = MSB = ancilla 0, register qubits are m..m+n-1
    for a in range(m):
        c.h(a)
    ref = backend.statevector(c)

    D = 1 << n
    psi = np.zeros((1, 1 << m, D), dtype=complex)
    psi[0, 0, lgz.state_index(simplex, n)] = 1.0
    psi = psi.reshape((1,) + (2,) * m + (D,))
    Hm = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    for a in range(m):
        psi = lgz._apply_1q(psi, 1 + a, Hm)
    ours = np.ascontiguousarray(psi).reshape(-1)
    return {"backend": backend.name, "n": n, "m": m, "simplex": list(simplex),
            "max_abs_diff": float(np.abs(ref - ours).max())}


def full_register_check(inst, k: int, m: int) -> dict:
    """Run the same QPE on the full 2^n simplex register (dense 2^n x 2^n Dirac operator) and on
    the weight-(k+1) block, and compare. Justifies using the block everywhere else."""
    cx = clique_complex(inst.graph)
    t0 = time.perf_counter()
    B = lgz.dirac_operator(cx)
    Lfull = lgz.full_laplacian(B)
    ms_build = (time.perf_counter() - t0) * 1e3
    idx = lgz.simplex_state_indices(cx, k)
    Lk = cx.laplacian(k)
    lam = lgz.spectral_bound(cx.n)
    blockwise_ok = bool(np.allclose(Lfull[np.ix_(idx, idx)], Lk, atol=1e-10))
    w = np.array([bin(i).count("1") for i in range(1 << cx.n)])
    off_weight = float(np.abs(Lfull[w[:, None] != w[None, :]]).max())
    t0 = time.perf_counter()
    p_full = lgz.zero_phase_probs(Lk, lam, m, embed=(idx, cx.n))
    t1 = time.perf_counter()
    p_blk = lgz.zero_phase_probs(Lk, lam, m)
    t2 = time.perf_counter()
    return {"graph": inst.name, "n": cx.n, "k": k, "m": m, "n_k": int(Lk.shape[0]),
            "register_dim": 1 << cx.n, "joint_amplitudes": (1 << cx.n) * (1 << m),
            "dirac_restriction_matches_classical_laplacian": blockwise_ok,
            "max_offweight_entry": off_weight,
            "max_abs_diff_full_vs_block": float(np.abs(p_full - p_blk).max()),
            "ms_build_dirac": round(ms_build, 1),
            "ms_full_register": round((t1 - t0) * 1e3, 1),
            "ms_weight_block": round((t2 - t1) * 1e3, 2)}


def main():
    args = parse_args(
        "LGZ quantum Betti estimation on software dependency graphs",
        lambda p: (p.add_argument("--ancillas", default="3,5,7"),
                   p.add_argument("--samples", default="64,256,1024"),
                   p.add_argument("--repeats", type=int, default=20),
                   p.add_argument("--controls", type=int, default=30),
                   p.add_argument("--kmax", type=int, default=2)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    if args.quick:
        insts = quick_instances(args.seed)
        ms, Ss = [3, 5], [64, 256]
        repeats, kmax, n_ctrl = min(args.repeats, 10), min(args.kmax, 2), min(args.controls, 10)
    else:
        insts = all_instances(args.seed)
        ms = [int(x) for x in args.ancillas.split(",")]
        Ss = [int(x) for x in args.samples.split(",")]
        repeats, kmax, n_ctrl = args.repeats, args.kmax, args.controls

    check = register_consistency_check(be)
    print(f"register/ancilla state vs qcore {be.name}: max|diff| = {check['max_abs_diff']:.2e}", flush=True)

    graph_rows, qpe_rows, stoch_rows = [], [], []
    for inst in insts:
        betti, ms_build, ms_rank, cx = exact_betti_timed(inst.graph, kmax=kmax)
        euler_ok, chi_faces, chi_betti = euler_identity_holds(cx)
        diag = cycle_diagnostics(inst.digraph, inst.graph)
        Lambda = lgz.spectral_bound(cx.n)
        ctrl = (degree_preserving_control(inst.graph, n_ctrl, args.seed, kmax=kmax)
                if inst.kind == "dependency" else None)
        spec: dict[str, dict] = {}
        for k in range(kmax + 1):
            if cx.count(k) == 0:
                continue
            Lk = cx.laplacian(k)
            info = lgz.spectrum_info(Lk, TOL)
            ev = np.linalg.eigvalsh(Lk)
            lam_min = info["lambda_min"]
            spec[str(k)] = {**info, "Lambda": Lambda,
                            "m_required": lgz.m_required(lam_min, Lambda),
                            "lambda_min_over_Lambda": (lam_min / Lambda) if lam_min else None}
            beta_k = info["kernel_dim"]
            assert beta_k == betti[k], (inst.name, k, beta_k, betti[k])
            nk = info["n_k"]

            # ---------------- LGZ / QPE arm -------------------------------------------------
            for m in ms:
                tq = time.perf_counter()
                p0 = lgz.zero_phase_probs(Lk, Lambda, m)
                ms_qpe = (time.perf_counter() - tq) * 1e3
                pbar = float(p0.mean())
                leak = lgz.leakage_bias(Lk, Lambda, m, TOL)
                # S needed so that the 95 % interval on beta_k is narrower than +-0.5
                s_half = (int(math.ceil((1.96 * nk) ** 2 * pbar * (1 - pbar) / 0.25))
                          if 0 < pbar < 1 else 1)
                for S in Ss:
                    ests = np.array([lgz.lgz_sample(p0, S, rng)["estimate"] for _ in range(repeats)])
                    mean, lo, hi = bootstrap_ci(ests, seed=args.seed)
                    qpe_rows.append({
                        "graph": inst.name, "kind": inst.kind, "n": cx.n, "k": k, "m": m, "S": S,
                        "beta": int(beta_k), "n_k": int(nk),
                        "mean_est": float(mean), "ci_lo": float(lo), "ci_hi": float(hi),
                        "mean_abs_err": float(np.abs(ests - beta_k).mean()),
                        "exact_est_inf_S": float(nk * pbar), "leakage": float(leak),
                        "p_zero_mean": pbar,
                        "m_required": spec[str(k)]["m_required"],
                        "resolves_gap": bool(spec[str(k)]["m_required"] is not None
                                             and m >= spec[str(k)]["m_required"]),
                        "n_controlled_u": lgz.controlled_u_calls(S, m),
                        "S_for_pm_half": int(s_half),
                        "ms_simulate_qpe": round(ms_qpe, 2)})

            # ---------------- stochastic rank estimator (NISQ-TDA-style / dequantised) -------
            lam_t = (lam_min / 2) if lam_min else Lambda / 2
            deg = st.degree_needed(ev, Lambda, lam_t, beta_k, tol=0.1)
            deg_used = deg if deg is not None else 2048
            bias = st.filter_on_eigenvalues(ev, Lambda, lam_t, deg_used) - beta_k
            for S in Ss:
                ts = time.perf_counter()
                reps = np.array([st.hutchinson_estimates(Lk, Lambda, lam_t, deg_used, S, rng).mean()
                                 for _ in range(repeats)])
                ms_st = (time.perf_counter() - ts) * 1e3 / repeats
                stoch_rows.append({
                    "graph": inst.name, "k": k, "beta": int(beta_k), "n_k": int(nk),
                    "degree": int(deg_used), "degree_resolved": deg is not None, "S": S,
                    "mean_est": float(reps.mean()), "filter_bias": float(bias),
                    "sampling_std": float(reps.std(ddof=1)),
                    "mean_abs_err": float(np.abs(reps - beta_k).mean()),
                    "matvecs": int(S * deg_used),
                    "ms_simulate": round(ms_st, 3),
                    "sqrt_degree_bound": int(math.ceil(math.pi / 2 * math.sqrt(Lambda / lam_t)))})

        graph_rows.append({
            "graph": inst.name, "kind": inst.kind, "n": cx.n, "edges": inst.m,
            "labels": list(inst.labels), "note": inst.note,
            "betti": [int(b) for b in betti], "expected": list(inst.expected) if inst.expected else None,
            "n_simplices": cx.face_counts, "complex_dim": cx.dim,
            "euler_ok": bool(euler_ok), "chi_faces": chi_faces, "chi_betti": chi_betti,
            "diagnostics": diag, "spectrum": spec, "control": ctrl,
            "ms_build_complex": round(ms_build, 4), "ms_exact_ranks": round(ms_rank, 4)})
        print(f"{inst.name:24s} n={cx.n:2d} beta={betti} n_k={cx.face_counts} "
              f"cyc={diag['n_cycle_basis']} scc>1={diag['n_scc_nontrivial']} "
              f"lam_min(k=1)={spec.get('1', {}).get('lambda_min')}", flush=True)

    deps = [g for g in graph_rows if g["kind"] == "dependency"] or graph_rows
    big = max(deps, key=lambda g: (g["n"], g["edges"]))
    big_inst = [i for i in insts if i.name == big["graph"]][0]
    fr = full_register_check(big_inst, k=1, m=max(ms))
    print(f"full 2^{fr['n']} register QPE ({fr['joint_amplitudes']} amplitudes): "
          f"max|diff| vs weight block = {fr['max_abs_diff_full_vs_block']:.2e} "
          f"({fr['ms_full_register']} ms vs {fr['ms_weight_block']} ms)", flush=True)

    # ------------------------------------------------------------------ aggregates
    def agg(k, m, S):
        rs = [r for r in qpe_rows if r["k"] == k and r["m"] == m and r["S"] == S]
        return {"mean_abs_err": float(np.mean([r["mean_abs_err"] for r in rs])),
                "max_abs_err": float(np.max([r["mean_abs_err"] for r in rs])),
                "mean_bias_inf_S": float(np.mean([abs(r["exact_est_inf_S"] - r["beta"]) for r in rs])),
                "max_bias_inf_S": float(np.max([abs(r["exact_est_inf_S"] - r["beta"]) for r in rs])),
                "frac_resolving_gap": float(np.mean([r["resolves_gap"] for r in rs])),
                "n_controlled_u": int(lgz.controlled_u_calls(S, m)),
                "mean_ms_simulate": float(np.mean([r["ms_simulate_qpe"] for r in rs])),
                "graphs": len(rs)}

    def k1(field, fn=np.mean):
        return float(fn([g["spectrum"]["1"][field] for g in graph_rows
                         if "1" in g["spectrum"] and g["spectrum"]["1"][field] is not None]))

    summary = {
        "n_graphs": len(graph_rows),
        "n_dependency_graphs": sum(1 for g in graph_rows if g["kind"] == "dependency"),
        "validation_all_correct": all(g["expected"] is None or g["betti"][:3] == g["expected"]
                                      for g in graph_rows),
        "euler_all_ok": all(g["euler_ok"] for g in graph_rows),
        "exact_rank_ms": {"mean": float(np.mean([g["ms_exact_ranks"] for g in graph_rows])),
                          "max": float(np.max([g["ms_exact_ranks"] for g in graph_rows])),
                          "build_mean": float(np.mean([g["ms_build_complex"] for g in graph_rows]))},
        "qpe_k1": {f"m{m}_S{S}": agg(1, m, S) for m in ms for S in Ss},
        "qpe_k0": {f"m{m}_S{S}": agg(0, m, S) for m in ms for S in Ss},
        "m_required_k1": {"min": int(k1("m_required", np.min)), "max": int(k1("m_required", np.max)),
                          "mean": k1("m_required")},
        "lambda_min_k1": {"min": k1("lambda_min", np.min), "max": k1("lambda_min", np.max),
                          "mean": k1("lambda_min")},
        "S_for_pm_half_k1": {f"m{m}": {
            "median": int(np.median([r["S_for_pm_half"] for r in qpe_rows
                                     if r["k"] == 1 and r["m"] == m and r["S"] == Ss[-1]])),
            "max": int(np.max([r["S_for_pm_half"] for r in qpe_rows
                               if r["k"] == 1 and r["m"] == m and r["S"] == Ss[-1]]))} for m in ms},
        "stochastic_k1": {f"S{S}": {
            "mean_abs_err": float(np.mean([r["mean_abs_err"] for r in stoch_rows
                                           if r["k"] == 1 and r["S"] == S])),
            "mean_filter_bias": float(np.mean([abs(r["filter_bias"]) for r in stoch_rows
                                               if r["k"] == 1 and r["S"] == S])),
            "mean_degree": float(np.mean([r["degree"] for r in stoch_rows if r["k"] == 1 and r["S"] == S])),
            "max_degree": int(np.max([r["degree"] for r in stoch_rows if r["k"] == 1 and r["S"] == S])),
            "mean_matvecs": float(np.mean([r["matvecs"] for r in stoch_rows if r["k"] == 1 and r["S"] == S])),
            "mean_ms_simulate": float(np.mean([r["ms_simulate"] for r in stoch_rows
                                               if r["k"] == 1 and r["S"] == S])),
        } for S in Ss},
        "interpretation": [{"graph": g["graph"], "n": g["n"], "edges": g["edges"],
                            "beta0": g["betti"][0], "beta1": g["betti"][1], "beta2": g["betti"][2],
                            "cycle_basis": g["diagnostics"]["n_cycle_basis"],
                            "scc_nontrivial": g["diagnostics"]["n_scc_nontrivial"],
                            "directed_2cycles": g["diagnostics"]["n_directed_2cycles"],
                            "triangles": g["diagnostics"]["n_triangles"],
                            "control_rewired_beta1": (g["control"]["rewired"]["beta_mean"][1]
                                                      if g["control"] else None),
                            "control_gnm_beta1": (g["control"]["gnm"]["beta_mean"][1]
                                                  if g["control"] else None)}
                           for g in graph_rows if g["kind"] == "dependency"],
    }
    dep = [g for g in graph_rows if g["kind"] == "dependency"]
    summary["beta1_equals_cycle_basis_fraction"] = float(
        np.mean([g["betti"][1] == g["diagnostics"]["n_cycle_basis"] for g in dep]))
    summary["mean_cycles_filled_by_triangles"] = float(
        np.mean([g["diagnostics"]["n_cycle_basis"] - g["betti"][1] for g in dep]))
    b1 = np.array([g["betti"][1] for g in dep], float)
    cb = np.array([g["diagnostics"]["n_cycle_basis"] for g in dep], float)
    summary["beta1_vs_cycle_basis_pearson"] = float(np.corrcoef(b1, cb)[0, 1])
    outside, zs = [], []
    for g in dep:
        r = g["control"]["rewired"]
        inside = r["beta1_min"] <= g["betti"][1] <= r["beta1_max"]
        z = ((g["betti"][1] - r["beta_mean"][1]) / r["beta_std"][1]) if r["beta_std"][1] > 0 else float("inf")
        g["control"]["beta1_inside_rewired_range"] = bool(inside)
        g["control"]["beta1_z_vs_rewired"] = float(z)
        outside.append(not inside)
        zs.append(z)
    summary["control_beta1"] = {
        "n_dependency_graphs": len(dep),
        "n_outside_rewired_range": int(sum(outside)),
        "mean_abs_z_vs_rewired": float(np.mean([abs(z) for z in zs if np.isfinite(z)])),
        "max_z_vs_rewired": float(np.max([z for z in zs if np.isfinite(z)]))}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    plots.fig_error_vs_samples(qpe_rows, out / "beta1_error_vs_samples.png", k=1, stoch_rows=stoch_rows)
    plots.fig_gap_and_ancillas(graph_rows, out / "spectral_gap_and_ancillas.png")
    plots.fig_gallery(insts, graph_rows, out / "dependency_graph_gallery.png")

    write_results(args.out,
                  {"instances": [i.name for i in insts], "ancillas": ms, "samples": Ss,
                   "repeats": repeats, "kmax": kmax, "controls": n_ctrl, "quick": bool(args.quick),
                   "Lambda_rule": "n + 1 (> lambda_max of any combinatorial Laplacian on n vertices)",
                   "t": "2*pi/Lambda", "filter_threshold": "lambda_min / 2",
                   "filter_degree_tolerance": 0.1},
                  {"summary": summary, "consistency": check, "full_register_check": fr,
                   "graphs": graph_rows},
                  be.name, args.seed, t0,
                  extra={"qpe": qpe_rows, "stochastic": stoch_rows})


if __name__ == "__main__":
    main()
