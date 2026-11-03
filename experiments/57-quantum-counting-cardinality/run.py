"""Quantum counting vs HyperLogLog and sampling for cardinality / selectivity estimation.
See README section 7.  `uv run python run.py [--quick] [--backend aer] [--seed 0] [--out results]`"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend

from quantum_counting import figures as F
from quantum_counting.common import Log, parse_args, write_results
from quantum_counting.study import (SLOPE_ARMS, cost_study, crossover_for, hll_study, pooled_slopes, qpe_bias_study,
                                    qpe_tail_study, scaling_instance, slopes_for, timing_study, verify_circuits)

FULL = {
    "verify_oracle_n": 8, "verify_oracle_Ms": [1, 5, 37, 128, 255],
    "verify_grover_n": 10, "verify_grover_Ms": [5, 37], "verify_grover_k": 4,
    "verify_eig": [[4, "range", 3], [5, "hash", 7], [5, "lookup", 4]],
    "verify_qpe": [[6, 6, "range", 13], [6, 6, "hash", 13], [6, 6, "lookup", 13], [7, 7, "hash", 9], [8, 8, "hash", 11]],
    "verify_shots": [6, 6, "hash", 13, 4000],
    "ns": [12, 14],
    "Ms": {"12": [1, 4, 16, 64, 256, 1024, 2048], "14": [1, 4, 16, 64, 256, 1024, 4096, 8192]},
    "t_extra": 2, "qpe_reps": 5,
    "R": 400, "R_mlae": 200, "R_iqae": 400, "n_boot": 1000, "n_boot_slope": 300,
    "mlae_shots": 32, "mlae_J": {12: 10, 14: 11},
    "iqae_eps_rel": [0.5, 0.2, 0.1, 0.05, 0.02, 0.01], "iqae_shots": 64,
    "classical_grid": 80, "slope_cap": 0.25, "eps_list": [0.1, 0.01],
    "bias_n": 12, "bias_ts": [6, 8, 10, 12], "bias_near": 64, "bias_step_half": 8,
    "tail_ts": list(range(4, 15)), "tail_bands": [1, 16, 256], "tail_width": 32, "tail_fit_from_t": 8,
    "hll_ps": [4, 5, 6, 7, 8, 9, 10, 11, 12], "hll_R": 200, "hll_D_large": 100000, "hll_dup": 2.0,
    "hll_bias_ps": [8, 10], "hll_R_grid": 200,
    "hll_D_grid": [1, 3, 10, 30, 100, 300, 600, 1000, 1500, 2000, 2560, 3000, 4000, 6000, 10000, 30000, 100000],
    "cost_ns": [8, 12, 14],
    "cost_Ms": {"8": [1, 4, 16, 64, 127, 128], "12": [1, 4, 16, 64, 256, 1024, 2047, 2048],
                "14": [1, 4, 16, 64, 256, 1024, 4096, 8191, 8192]},
    "cost_qpe_build": [12, 8], "cost_eps": 0.1,
}

QUICK = {
    **FULL,
    "verify_oracle_n": 5, "verify_oracle_Ms": [1, 7, 16],
    "verify_grover_n": 6, "verify_grover_Ms": [5], "verify_grover_k": 3,
    "verify_eig": [[4, "range", 3]],
    "verify_qpe": [[4, 4, "range", 3], [5, 5, "hash", 7]],
    "verify_shots": [4, 4, "hash", 5, 2000],
    "ns": [8], "Ms": {"8": [1, 4, 16, 64, 128]},
    "R": 100, "R_mlae": 60, "R_iqae": 60, "n_boot": 200, "n_boot_slope": 60,
    "mlae_J": {8: 7}, "iqae_eps_rel": [0.5, 0.2, 0.1, 0.05], "classical_grid": 30,
    "bias_n": 8, "bias_ts": [4, 6, 8], "bias_near": 16, "bias_step_half": 4,
    "tail_ts": list(range(3, 11)), "tail_bands": [4, 16], "tail_width": 8, "tail_fit_from_t": 6,
    "hll_ps": [4, 6, 8, 10], "hll_R": 20, "hll_D_large": 10000, "hll_bias_ps": [8], "hll_R_grid": 20,
    "hll_D_grid": [1, 10, 100, 300, 640, 1000, 3000, 10000],
    "cost_ns": [8], "cost_Ms": {"8": [1, 4, 16, 64, 127, 128]}, "cost_qpe_build": [8, 4],
}


def main():
    args = parse_args("Quantum counting vs HyperLogLog / sampling at equal query budgets")
    t0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    cfg = QUICK if args.quick else FULL
    be = get_backend(args.backend, seed=args.seed)
    log(f"experiment 57 quantum counting | backend={be.name} seed={args.seed} quick={args.quick}")
    metrics: dict = {}

    log.stamp("[0] circuit-level verification (qcore IR on the backend)")
    metrics["verification"] = verify_circuits(be, cfg, args.seed, args.backend, log)

    log.stamp("[1] equal-budget scaling study")
    curves, keeps = [], []
    for n in cfg["ns"]:
        for M in cfg["Ms"][str(n)]:
            ts = time.perf_counter()
            cv, kp = scaling_instance(n, M, cfg, args.seed)
            assert cv["exact_scan_count"] == M and cv["white_box_binary_search"]["count"] == M
            curves.append(cv); keeps.append(kp)
            q5 = [p for p in cv["arms"]["qpe5"]]
            log(f"  n={n} M={M:5d}: scan={cv['exact_scan_count']} (Q={cv['N']}), binary search exact in "
                f"{cv['white_box_binary_search']['evaluations']} evals; QPE5 med err at Q={q5[-1]['Q']:.0f}: "
                f"{q5[-1]['median']:.2e}; MLAE last med {cv['arms']['mlae'][-1]['median']:.2e} "
                f"({time.perf_counter() - ts:.1f} s)")

    log.stamp("[2] slopes and crossover")
    slopes = {f"n{c['n']}_M{c['M']}": slopes_for(c, k, cfg["slope_cap"]) for c, k in zip(curves, keeps)}
    pooled = {}
    for n in cfg["ns"]:
        idx = [i for i, c in enumerate(curves) if c["n"] == n]
        pooled[f"n{n}"] = pooled_slopes([curves[i] for i in idx], [keeps[i] for i in idx], cfg["slope_cap"])
        for arm in SLOPE_ARMS:
            pm, pr = pooled[f"n{n}"][arm]["median"], pooled[f"n{n}"][arm]["rms"]
            log(f"  n={n} pooled slope {arm:9s}: median {pm['slope']:+.3f} {pm.get('ci')}  rms {pr['slope']:+.3f} {pr.get('ci')}")
    crossovers = {f"n{c['n']}_M{c['M']}": crossover_for(c, cfg["eps_list"]) for c in curves}
    for key, cx in crossovers.items():
        a = cx["arms"]
        log(f"  {key}: Q(0.1) qpe5={a['qpe5']['Q_needed_0.1']} mlae={a['mlae']['Q_needed_0.1']} iqae={a['iqae']['Q_needed_0.1']} "
            f"wor={a['samp_wor']['Q_needed_0.1']} wr={a['samp_wr']['Q_needed_0.1']} | win qpe5 {a['qpe5']['win_window']} mlae {a['mlae']['win_window']}")
    metrics["slopes_pooled"] = pooled
    metrics["slopes_per_instance"] = slopes
    metrics["crossover"] = crossovers
    metrics["controls"] = {k: {"random_mhat_median": c["ctrl_random_mhat"]["median"],
                               "random_mhat_median_ci": c["ctrl_random_mhat"]["median_ci"],
                               "random_phase5_best_median": min(p["median"] for p in c["arms"]["ctrl_phase5"]),
                               "mlae_coin_best_median": min(p["median"] for p in c["arms"]["ctrl_mlae_coin"]),
                               "qpe5_best_median": min(p["median"] for p in c["arms"]["qpe5"])}
                           for k, c in zip(crossovers, curves)}
    metrics["iqae_coverage"] = {k: [p["ci_coverage"] for p in c["arms"]["iqae"]] for k, c in zip(crossovers, curves)}

    log.stamp("[3] QPE estimator bias near M/N = 0 and 1/2 (exact distributions)")
    bias = qpe_bias_study(cfg["bias_n"], cfg["bias_ts"], cfg["bias_near"], cfg["bias_step_half"])
    metrics["qpe_bias"] = bias
    for t, rows in bias["t"].items():
        r1 = next(r for r in rows if r["M"] == 1)
        rh = next(r for r in rows if r["M"] == bias["N"] // 2)
        log(f"  t={t}: E[M_hat] at M=1 = {r1['mean']:.2f} (median {r1['median']:.3f}); at M=N/2 bias {rh['bias']:.2e}")
    log(f"  min BHMT coverage over all (t, M) = {bias['min_bhmt_coverage']:.3f} (guarantee {bias['bhmt_guarantee']:.3f})")

    tail = qpe_tail_study(cfg["bias_n"], cfg["tail_ts"], cfg["tail_bands"], cfg["tail_width"], cfg["qpe_reps"],
                          cfg["tail_fit_from_t"])
    metrics["qpe_tails"] = tail
    for b in tail["bands"]:
        log(f"  exact band M = {b['M_from']}..{b['M_to']} (N = {tail['N']}): RMS slope 1 readout {b['slope_rms1']['slope']:+.3f}, "
            f"median of {tail['reps']} {b['slope_rmsr']['slope']:+.3f}; at Q = {b['Q1'][-1]} RMS {b['rms1'][-1]:.3f} vs sampling {b['samp_wr_rms_at_Q1'][-1]:.3f}")

    log.stamp("[4] HyperLogLog")
    table_n = cfg["ns"][-1]
    h = hll_study(cfg, args.seed, table_n, cfg["Ms"][str(table_n)])
    metrics["hll"] = h
    for p, m, r in zip(h["ps"], h["m"], h["large_set"]["by_estimator"]["ertl"]):
        log(f"  m={m:5d}: Ertl rel RMSE {r['rmse']:.4f} {r['rmse_ci']} bias {r['bias']:+.4f} {r['bias_ci']} theory {1.04 / np.sqrt(m):.4f}")

    log.stamp("[5] timing and circuit costs")
    timing = timing_study(cfg["ns"], args.seed)
    metrics["classical_timing"] = timing
    costs = cost_study(cfg, args.seed, crossovers, timing)
    metrics["costs"] = costs
    log(f"  QPE build check n={costs['qpe_check']['n']} t={costs['qpe_check']['t']}: formula matches build = {costs['qpe_check']['match']}")
    for d in costs["deepest"]:
        log(f"  deepest QPE n={d['n']} t={d['qpe_t']}: {d['qpe']['n_qubits']} qubits, {d['qpe']['cx_equiv']:.3e} CX-equiv, depth <= {d['qpe']['depth_upper']:.3e}")
    for r in costs["per_estimate"]:
        b = r["best_arm_by_gates"]
        a = r["arms"][b] if b else {}
        log(f"  n={r['n']} M={r['M']}: cheapest quantum {b} Q={a.get('queries')} CX={a.get('cx_equiv_hash')} "
            f"| sampling evals {r['classical_wor_evals']} | break-even gate {a.get('break_even_gate_time_s_vs_scan')} s, "
            f"layer {a.get('break_even_layer_time_s_vs_scan')} s vs a {r['exact_scan_time_s']:.2e} s scan")

    log.stamp("[6] figures")
    n_fig = cfg["ns"][0]
    Ms_fig = [m for m in cfg["Ms"][str(n_fig)] if m in (1, 16, 256, 1024)] or cfg["Ms"][str(n_fig)][:4]
    F.fig_error_vs_queries(curves, out / "error_vs_queries.png", n_fig, Ms_fig)
    mid = next(c for c in curves if c["n"] == n_fig and c["M"] == 16)
    F.fig_median_vs_rms(mid, tail, out / "median_vs_rms.png")
    F.fig_crossover(crossovers, out / "crossover.png", 0.1)
    F.fig_qpe_bias(bias, out / "qpe_bias.png")
    F.fig_hll(h, out / "hll.png")
    F.fig_costs(costs, out / "gate_costs.png")

    config = {k: v for k, v in cfg.items()}
    config["quick"] = args.quick
    config["mlae_J"] = {str(k): v for k, v in cfg["mlae_J"].items()}
    payload = write_results(out, config, metrics, be.name, args.seed, t0, extra={"curves": curves})
    log.stamp(f"done; wall clock {payload['wall_clock_s']} s")
    log.save()


if __name__ == "__main__":
    main()
