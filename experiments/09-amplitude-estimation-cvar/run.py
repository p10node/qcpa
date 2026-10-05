"""Iterative QAE for tail risk: query scaling, small-amplitude bias, VaR/CVaR. See README."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from qcore import get_backend

from qae_cvar.common import parse_args, write_results
from qae_cvar.data import LOSS_MODELS, make_loss_grid, reweight_tail
from qae_cvar.iqae import iqae
from qae_cvar.mlae import mlae
from qae_cvar.montecarlo import hoeffding_samples_needed, mc_from_sampler, mc_var_cvar
from qae_cvar.oracle import apply_power, build_tail_operator, grover_operator, make_layout
from qae_cvar.risk import exact_var_cvar, quantum_var_cvar
from qae_cvar.sampling import DirectSampler, ExactShotSampler

K_MAX = 64
SHOTS_PER_ROUND = 100
ALPHA = 0.05
C_PAYOFF = 0.25
LEVEL = 0.95
REF_MODEL, REF_M, REF_THRESHOLD, REF_A = "lognormal", 3, 5, 0.05
MLAE_SCHEDULE = (0, 1, 2, 4, 8, 16, 32, 64)


def config_for(quick: bool) -> dict:
    if quick:
        return dict(models=["lognormal", "student_t"], m_values=[3],
                    eps_scaling=[0.05, 0.02], reps_scaling=20,
                    mc_samples=[100, 1000, 10000],
                    mlae_schedules=[MLAE_SCHEDULE[:i] for i in range(1, 6)],
                    bias_a=[0.2, 0.02], bias_eps=[0.05, 0.02], bias_reps=30,
                    epsilon_risk=0.02, epsilon_cvar=0.03, mc_risk_reps=20)
    return dict(models=["lognormal", "student_t"], m_values=[3, 4, 5],
                eps_scaling=[0.1, 0.05, 0.02, 0.01, 0.005, 0.003, 0.002], reps_scaling=400,
                mc_samples=[50, 150, 500, 1500, 5000, 15000, 50000, 150000, 500000],
                mlae_schedules=[MLAE_SCHEDULE[:i] for i in range(1, 9)],
                bias_a=[0.2, 0.05, 0.01, 0.002], bias_eps=[0.05, 0.02, 0.01, 0.005], bias_reps=200,
                epsilon_risk=0.01, epsilon_cvar=0.01, mc_risk_reps=100)


def reference_operator(a: float):
    """A / Q for a lognormal m=3 grid whose tail above REF_THRESHOLD carries exactly mass `a`."""
    grid = make_loss_grid(REF_MODEL, REF_M)
    pmf = reweight_tail(grid.pmf, REF_THRESHOLD, a)
    lay = make_layout(REF_M)
    A = build_tail_operator(pmf, REF_THRESHOLD, lay)
    Q = grover_operator(A, lay.tail, lay)
    return A, Q, lay


def rmse(x, truth):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean((x - truth) ** 2)))


def sanitize(obj):
    """JSON has no NaN/Infinity: map non-finite floats to null so results.json stays standard."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def loglog_slope(q, e):
    q, e = np.asarray(q, dtype=float), np.asarray(e, dtype=float)
    ok = (q > 0) & (e > 0)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    s, b = np.polyfit(np.log10(q[ok]), np.log10(e[ok]), 1)
    pred = s * np.log10(q[ok]) + b
    ss_res = float(np.sum((np.log10(e[ok]) - pred) ** 2))
    ss_tot = float(np.sum((np.log10(e[ok]) - np.mean(np.log10(e[ok]))) ** 2))
    return float(s), (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


# --------------------------------------------------------------------------- 0. backend check
def backend_fidelity_check(backend) -> dict:
    """The study samples from exact circuit probabilities (ExactShotSampler); verify against the
    literal execution model backend.run(A;Q^k;measure) on the same circuits."""
    A, Q, lay = reference_operator(REF_A)
    direct = DirectSampler(backend, A, Q, lay.tail, k_max=K_MAX)
    exact = ExactShotSampler(backend, A, Q, lay.tail, k_max=K_MAX)
    shots = 40000
    devs = []
    for k in (0, 1, 3):
        p = exact.good_probability(k)
        f = direct.sample(k, shots) / shots
        devs.append({"k": k, "p_exact": p, "freq_backend_run": f, "abs_dev": abs(f - p),
                     "binomial_sigma": float(np.sqrt(max(p * (1 - p), 1e-12) / shots))})
    return {"shots": shots, "checks": devs, "max_abs_dev": max(d["abs_dev"] for d in devs),
            "max_dev_in_sigma": max(d["abs_dev"] / d["binomial_sigma"] for d in devs)}


# --------------------------------------------------------------------------- A. query scaling
def query_scaling(backend, cfg) -> dict:
    a = REF_A
    A, Q, lay = reference_operator(a)
    sampler = ExactShotSampler(backend, A, Q, lay.tail, k_max=K_MAX)
    reps = cfg["reps_scaling"]
    out = {"amplitude": a, "reps": reps, "monte_carlo": [], "iqae": [], "mlae": []}

    for n in cfg["mc_samples"]:
        est = [mc_from_sampler(sampler, n).estimate for _ in range(reps)]
        out["monte_carlo"].append({"n_samples": n, "queries": float(n), "rmse": rmse(est, a),
                                   "bias": float(np.mean(est) - a),
                                   "hoeffding_n_for_eps": hoeffding_samples_needed(rmse(est, a), ALPHA)})
        print(f"  MC   N={n:>7} q={n:>7} rmse={out['monte_carlo'][-1]['rmse']:.5f}", flush=True)

    for eps in cfg["eps_scaling"]:
        rs = [iqae(sampler, eps, alpha=ALPHA, shots_per_round=SHOTS_PER_ROUND, k_max=K_MAX)
              for _ in range(reps)]
        est = [r.estimate for r in rs]
        cor = [r.estimate_corrected for r in rs]
        cov = float(np.mean([r.ci_lo <= a <= r.ci_hi for r in rs]))
        out["iqae"].append({"epsilon": eps, "queries": float(np.mean([r.n_oracle_queries for r in rs])),
                            "rmse": rmse(est, a), "rmse_corrected": rmse(cor, a),
                            "bias": float(np.mean(est) - a), "coverage": cov,
                            "mean_rounds": float(np.mean([r.n_rounds for r in rs])),
                            "max_k": int(max(r.max_k for r in rs)),
                            "converged_frac": float(np.mean([r.converged for r in rs]))})
        print(f"  IQAE eps={eps:<6} q={out['iqae'][-1]['queries']:>9.0f} rmse={out['iqae'][-1]['rmse']:.5f} "
              f"cov={cov:.2f} maxk={out['iqae'][-1]['max_k']}", flush=True)

    for sch in cfg["mlae_schedules"]:
        rs = [mlae(sampler, schedule=sch, shots=SHOTS_PER_ROUND) for _ in range(reps)]
        est = [r.estimate for r in rs]
        out["mlae"].append({"schedule": list(sch), "queries": float(np.mean([r.n_oracle_queries for r in rs])),
                            "rmse": rmse(est, a), "median_abs_err": float(np.median(np.abs(np.array(est) - a))),
                            "bias": float(np.mean(est) - a),
                            "fisher_sigma": float(np.mean([r.fisher_sigma for r in rs]))})
        print(f"  MLAE k<={sch[-1]:<3} q={out['mlae'][-1]['queries']:>9.0f} rmse={out['mlae'][-1]['rmse']:.5f}", flush=True)

    for key in ("monte_carlo", "iqae", "mlae"):
        s, r2 = loglog_slope([r["queries"] for r in out[key]], [r["rmse"] for r in out[key]])
        out[f"slope_{key}"] = s
        out[f"r2_{key}"] = r2
        tail = out[key][len(out[key]) // 2:]
        out[f"slope_{key}_tail"] = loglog_slope([r["queries"] for r in tail], [r["rmse"] for r in tail])[0]
    return out


# --------------------------------------------------------------------------- B. small-amplitude bias
def bias_study(backend, cfg) -> dict:
    reps = cfg["bias_reps"]
    rows = []
    for a in cfg["bias_a"]:
        A, Q, lay = reference_operator(a)
        sampler = ExactShotSampler(backend, A, Q, lay.tail, k_max=K_MAX)
        for eps in cfg["bias_eps"]:
            rs = [iqae(sampler, eps, alpha=ALPHA, shots_per_round=SHOTS_PER_ROUND, k_max=K_MAX)
                  for _ in range(reps)]
            raw = np.array([r.estimate for r in rs])
            cor = np.array([r.estimate_corrected for r in rs])
            rows.append({
                "a": a, "epsilon": eps, "reps": reps,
                "bias_raw": float(raw.mean() - a), "sem_raw": float(raw.std(ddof=1) / np.sqrt(reps)),
                "bias_corrected": float(cor.mean() - a), "sem_corrected": float(cor.std(ddof=1) / np.sqrt(reps)),
                "rel_bias_raw": float((raw.mean() - a) / a), "rel_bias_corrected": float((cor.mean() - a) / a),
                "rmse_raw": rmse(raw, a), "rmse_corrected": rmse(cor, a),
                "coverage": float(np.mean([r.ci_lo <= a <= r.ci_hi for r in rs])),
                "queries": float(np.mean([r.n_oracle_queries for r in rs])),
                "max_k": int(max(r.max_k for r in rs)),
            })
            print(f"  a={a:<7} eps={eps:<6} bias={rows[-1]['bias_raw']:+.5f}+-{rows[-1]['sem_raw']:.5f} "
                  f"corrected={rows[-1]['bias_corrected']:+.5f}+-{rows[-1]['sem_corrected']:.5f}", flush=True)
    return {"rows": rows}


# --------------------------------------------------------------------------- C. VaR / CVaR
def risk_study(backend, cfg, seed: int) -> dict:
    rows = []
    for model in cfg["models"]:
        for m in cfg["m_values"]:
            grid = make_loss_grid(model, m)
            ex = exact_var_cvar(grid, LEVEL)
            q = quantum_var_cvar(backend, grid, LEVEL, epsilon=cfg["epsilon_risk"],
                                 epsilon_cvar=cfg["epsilon_cvar"], alpha=ALPHA,
                                 shots_per_round=SHOTS_PER_ROUND, c=C_PAYOFF, k_max=K_MAX)
            # classical MC at the *same* oracle budget
            rng = np.random.default_rng(seed + 991)
            vals = np.asarray(grid.value(np.arange(grid.n_bins)))
            n_mc = int(q["n_oracle_queries"])
            mc = [mc_var_cvar(grid.pmf, vals, LEVEL, n_mc, rng) for _ in range(cfg["mc_risk_reps"])]
            mc_var = np.array([v for v, _ in mc]); mc_cvar = np.array([c for _, c in mc])
            rows.append({
                "model": model, "m": m, "n_qubits": q["n_qubits"], "n_bins": grid.n_bins,
                "var_exact": ex.var, "var_index_exact": ex.var_index, "cvar_exact": ex.cvar,
                "tail_prob_exact": ex.tail_prob,
                "var_qae": q["var"], "var_index_qae": q["var_index"],
                "cvar_qae": q["cvar"], "cvar_ci": q["cvar_ci"],
                "cvar_operator_exact": q["cvar_operator_exact"],
                "cvar_abs_err": abs(q["cvar"] - ex.cvar),
                "cvar_linearisation_err": q["cvar_operator_exact"] - ex.cvar,
                "tail_prob_qae": q["tail_prob"], "tail_prob_ci": q["tail_prob_ci"],
                "queries": q["n_oracle_queries"], "max_k_payoff": q["max_k_payoff"],
                "epsilon_g": q["epsilon_g"], "epsilon_p1": q["epsilon_p1"],
                "var_index_correct": bool(q["var_index"] == ex.var_index),
                "ci_covers": bool(q["cvar_ci"][0] <= ex.cvar <= q["cvar_ci"][1]),
                "mc_same_budget_n": n_mc,
                "mc_var_rmse": rmse(mc_var, ex.var), "mc_cvar_rmse": rmse(mc_cvar, ex.cvar),
                "mc_cvar_bias": float(mc_cvar.mean() - ex.cvar),
                "bisection": q["bisection"],
            })
            r = rows[-1]
            print(f"  {model:<10} m={m} VaR {r['var_qae']:.4f}/{r['var_exact']:.4f} "
                  f"CVaR {r['cvar_qae']:.4f}/{r['cvar_exact']:.4f} err={r['cvar_abs_err']:.4f} "
                  f"q={r['queries']:>8} MC@same-budget rmse={r['mc_cvar_rmse']:.4f}", flush=True)
    return {"rows": rows}


# --------------------------------------------------------------------------- figures
def figures(out_dir: Path, scaling: dict, bias: dict, risk: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (a) error vs oracle queries
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    style = {"monte_carlo": ("o-", "tab:gray", "Monte Carlo (k = 0)"),
             "iqae": ("s-", "tab:blue", "IQAE"), "mlae": ("^-", "tab:red", "MLAE (LIS schedule)")}
    for key, (mk, col, lab) in style.items():
        q = np.array([r["queries"] for r in scaling[key]])
        e = np.array([r["rmse"] for r in scaling[key]])
        ax.plot(q, e, mk, color=col, ms=5, label=f"{lab}  (slope {scaling['slope_' + key]:+.2f})")
        s, b = np.polyfit(np.log10(q), np.log10(e), 1)
        qq = np.array([q.min(), q.max()])
        ax.plot(qq, 10 ** (b + s * np.log10(qq)), ":", color=col, lw=1, alpha=.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total oracle queries  $\\sum_i N_i (2k_i + 1)$")
    ax.set_ylabel(f"RMSE of $\\hat a$   (a = {scaling['amplitude']}, {scaling['reps']} reps)")
    ax.set_title("Amplitude-estimation error vs oracle budget")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "query_scaling.png", dpi=150); plt.close(fig)

    # (b) bias vs true amplitude, with and without the Jeffreys correction
    rows = bias["rows"]
    eps_vals = sorted({r["epsilon"] for r in rows}, reverse=True)
    a_vals = sorted({r["a"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
    cmap = plt.get_cmap("viridis")
    for j, eps in enumerate(eps_vals):
        sel = sorted([r for r in rows if r["epsilon"] == eps], key=lambda r: r["a"])
        a = np.array([r["a"] for r in sel])
        col = cmap(0.10 + 0.72 * j / max(len(eps_vals) - 1, 1))
        for ax, key, mk, ls in ((axes[0], "raw", "o", "-"), (axes[1], "corrected", "s", "--")):
            b = np.array([r[f"bias_{key}"] for r in sel])
            e = np.array([r[f"sem_{key}"] for r in sel])
            ax.errorbar(a, b, yerr=e, marker=mk, color=col, ls=ls, ms=5, capsize=3,
                        label=f"$\\epsilon$ = {eps}")
        for key, mk, ls in (("raw", "o", "-"), ("corrected", "s", "--")):
            axes[2].plot(a, np.abs([r[f"rel_bias_{key}"] for r in sel]), marker=mk, ls=ls, ms=5,
                         color=col, label=f"$\\epsilon$ = {eps}, {'midpoint' if key == 'raw' else 'Jeffreys'}")
    lim = 1.25 * max(max(abs(r["bias_raw"]) for r in rows), max(abs(r["bias_corrected"]) for r in rows))
    for ax, name in zip(axes[:2], ["uncorrected (interval midpoint)", "Jeffreys posterior mean"]):
        ax.axhline(0, color="k", lw=.8)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("bias  $E[\\hat a] - a$")
        ax.set_title(name, fontsize=10)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("$|$relative bias$|$   $|E[\\hat a] - a| \\, / \\, a$")
    axes[2].set_title("relative bias (both estimators)", fontsize=10)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("true amplitude $a$")
        ax.set_xticks(a_vals); ax.set_xticklabels([f"{v:g}" for v in a_vals])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    axes[2].legend(fontsize=6, ncol=2, loc="lower left", framealpha=.9)
    fig.suptitle(f"IQAE small-amplitude bias ({rows[0]['reps']} repetitions per point, "
                 f"lognormal m = {REF_M})", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "bias_vs_amplitude.png", dpi=150); plt.close(fig)

    # (c) VaR / CVaR vs exact
    rows = risk["rows"]
    labels = [f"{r['model'].replace('_', '-')}\nm={r['m']}" for r in rows]
    x = np.arange(len(rows))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    ax.plot(x - .16, [r["var_exact"] for r in rows], "_", color="k", ms=16, mew=2.2,
            label="exact from pmf")
    ax.plot(x + .16, [r["cvar_exact"] for r in rows], "_", color="k", ms=16, mew=2.2)
    ax.plot(x - .16, [r["var_qae"] for r in rows], "o", color="tab:blue", ms=7, mfc="none", mew=1.7,
            label="VaR$_{0.95}$ (IQAE bisection)")
    err = np.abs(np.array([[r["cvar_qae"] - r["cvar_ci"][0] for r in rows],
                           [r["cvar_ci"][1] - r["cvar_qae"] for r in rows]]))
    ax.errorbar(x + .16, [r["cvar_qae"] for r in rows], yerr=err, fmt="s", color="tab:red", ms=6,
                capsize=4, label="CVaR$_{0.95}$ (payoff QAE, 95 % CI)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_xlim(-.6, len(rows) - .4)
    ax.set_ylabel("loss value"); ax.set_title("VaR / CVaR at level 0.95", fontsize=10)
    ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)

    ax2.axhline(0, color="k", lw=.8)
    ax2.errorbar(x, [r["cvar_qae"] - r["cvar_exact"] for r in rows],
                 yerr=err, fmt="s", color="tab:red", ms=6, capsize=4, label="CVaR QAE $-$ exact")
    ax2.plot(x, [r["cvar_operator_exact"] - r["cvar_exact"] for r in rows], "x", color="tab:green",
             ms=8, mew=2, label="payoff-linearisation bias (infinite shots)")
    mc = np.array([r["mc_cvar_rmse"] for r in rows])
    ax2.fill_between(np.r_[-.6, x, len(rows) - .4], -np.r_[mc[0], mc, mc[-1]], np.r_[mc[0], mc, mc[-1]],
                     color="tab:gray", alpha=.22,
                     label="classical MC RMSE at the same oracle budget")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8); ax2.set_xlim(-.6, len(rows) - .4)
    ax2.set_ylabel("CVaR error (loss units)")
    ax2.set_title("CVaR error budget vs classical MC at equal queries", fontsize=10)
    ax2.grid(alpha=.3, axis="y"); ax2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "var_cvar.png", dpi=150); plt.close(fig)


def write_csv(out_dir: Path, scaling: dict) -> None:
    lines = ["method,setting,queries,rmse"]
    for r in scaling["monte_carlo"]:
        lines.append(f"monte_carlo,N={r['n_samples']},{r['queries']:.0f},{r['rmse']:.8f}")
    for r in scaling["iqae"]:
        lines.append(f"iqae,eps={r['epsilon']},{r['queries']:.0f},{r['rmse']:.8f}")
    for r in scaling["mlae"]:
        lines.append(f"mlae,kmax={r['schedule'][-1]},{r['queries']:.0f},{r['rmse']:.8f}")
    (out_dir / "query_scaling.csv").write_text("\n".join(lines) + "\n")


def main():
    args = parse_args("Iterative QAE for VaR/CVaR: query scaling, bias, risk figures")
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    cfg = config_for(args.quick)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    print("[0] backend fidelity check", flush=True)
    check = backend_fidelity_check(be)
    print(f"  max |freq - p| = {check['max_abs_dev']:.5f} ({check['max_dev_in_sigma']:.2f} sigma)", flush=True)

    print("[A] query scaling", flush=True)
    scaling = query_scaling(be, cfg)
    print(f"  slopes: MC {scaling['slope_monte_carlo']:+.3f}  IQAE {scaling['slope_iqae']:+.3f}  "
          f"MLAE {scaling['slope_mlae']:+.3f}", flush=True)

    print("[B] small-amplitude bias", flush=True)
    bias = bias_study(be, cfg)

    print("[C] VaR / CVaR", flush=True)
    risk = risk_study(be, cfg, args.seed)

    figures(out_dir, scaling, bias, risk)
    write_csv(out_dir, scaling)

    metrics = {
        "slopes": {"monte_carlo": scaling["slope_monte_carlo"], "iqae": scaling["slope_iqae"],
                   "mlae": scaling["slope_mlae"],
                   "monte_carlo_tail": scaling["slope_monte_carlo_tail"],
                   "iqae_tail": scaling["slope_iqae_tail"], "mlae_tail": scaling["slope_mlae_tail"],
                   "r2": {"monte_carlo": scaling["r2_monte_carlo"], "iqae": scaling["r2_iqae"],
                          "mlae": scaling["r2_mlae"]}},
        "queries_to_rmse_1e-3": {
            k: next((r["queries"] for r in scaling[k] if r["rmse"] <= 1e-3), None)
            for k in ("monte_carlo", "iqae", "mlae")},
        "bias_summary": [{k: r[k] for k in ("a", "epsilon", "bias_raw", "sem_raw",
                                            "bias_corrected", "sem_corrected", "coverage")}
                         for r in bias["rows"]],
        "risk_summary": [{k: r[k] for k in ("model", "m", "n_qubits", "var_exact", "var_qae",
                                            "cvar_exact", "cvar_qae", "cvar_ci", "cvar_abs_err",
                                            "cvar_operator_exact", "queries", "mc_cvar_rmse",
                                            "var_index_correct", "ci_covers")}
                         for r in risk["rows"]],
        "backend_max_abs_dev": check["max_abs_dev"],
    }
    write_results(out_dir, {
        "k_max": K_MAX, "shots_per_round": SHOTS_PER_ROUND, "alpha": ALPHA, "level": LEVEL,
        "payoff_c": C_PAYOFF, "reference": {"model": REF_MODEL, "m": REF_M,
                                            "threshold": REF_THRESHOLD, "amplitude": REF_A},
        "quick": args.quick, **{k: v for k, v in cfg.items() if k != "mlae_schedules"},
        "mlae_schedules": [list(s) for s in cfg["mlae_schedules"]],
    }, sanitize(metrics), be.name, args.seed, t0,
        extra=sanitize({"query_scaling": scaling, "bias": bias, "risk": risk, "backend_check": check}))


if __name__ == "__main__":
    main()
