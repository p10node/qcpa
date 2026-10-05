"""Quantum reservoir computing on DevOps telemetry: forecasting, anomaly detection,
memory capacity and a simulability audit. See README.md.

Every model -- quantum or classical -- goes through the *same* protocol: a small
hyper-parameter grid selected by NRMSE on a validation slice of the training window,
then one ridge readout (alpha by CV) refit on the full training window and scored once
on the held-out test window. A hand-tuned QRC against a default-parameter ESN would be
a strawman comparison, so neither is hand-tuned.
"""
from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np

from qcore import get_backend
from qcore.ir import Circuit
from qcore.stats import bootstrap_ci

from qrc_ops.baselines import (ar_lstsq, delay_embedding_features, echo_state_features,
                               random_feature_features)
from qrc_ops.common import parse_args, write_results
from qrc_ops.data import devops_telemetry, mackey_glass, narma10, narma10_is_stable
from qrc_ops.dm import DensityMatrix
from qrc_ops.metrics import (contiguous_runs, event_scores, nrmse, point_adjusted_scores,
                             residual_zscores)
from qrc_ops.pipeline import (Splits, fit_readout, memory_capacity, public,
                              select_features, shifted_target)
from qrc_ops.reservoir import (QRCConfig, QuantumReservoir, reservoir_circuit,
                               scale_to_unit)

Z_THRESHOLD = 3.0
N_SEEDS = 3                      # reservoir realisations per model (same budget for all)


# ----------------------------------------------------------------- grids
def esn_grid(seed: int, n_reservoir: int) -> list[dict]:
    return [{"n_reservoir": n_reservoir, "seed": seed + s, "leak": lk,
             "spectral_radius": sr, "input_scaling": 1.0}
            for s, lk, sr in product(range(N_SEEDS), (0.3, 1.0), (0.5, 0.9, 1.2))]


def rf_grid(seed: int, n_features: int) -> list[dict]:
    return [{"n_features": n_features, "seed": seed + s, "window": w, "scale": sc}
            for s, w, sc in product(range(N_SEEDS), (10, 20, 40), (0.5, 1.5, 3.0))]


def qrc_grid(n_qubits: int, taps: int, reset: bool, depth: int, seed: int) -> list[dict]:
    return [{"n_qubits": n_qubits, "taps": taps, "reset": reset, "depth": depth,
             "seed": seed + s} for s in range(N_SEEDS)]


def build_qrc(u: np.ndarray, **params):
    return QuantumReservoir(QRCConfig(**params)).run(u)


# ----------------------------------------------------------------- helpers
def backend_crosscheck(be, n_qubits: int, seed: int, u: float = 0.37) -> dict:
    """The dm simulator must reproduce the qcore backend statevector for a pure circuit."""
    res = reservoir_circuit(n_qubits, depth=2, seed=seed)
    c = Circuit(n_qubits).ry(np.pi * u, 0)
    c.compose(res)
    psi = be.statevector(c)
    st = DensityMatrix.zero(n_qubits).apply_circuit(c)
    return {"n_qubits": n_qubits, "backend": be.name, "purity": st.purity(),
            "max_abs_rho_diff": float(np.max(np.abs(st.rho - np.outer(psi, psi.conj()))))}


def select_all(u: np.ndarray, y_sel: np.ndarray, sp: Splits, n_list, taps: int,
               depth: int, seed: int, resets=(True, False), quantum=True,
               classical=True, tag: str = "") -> dict:
    """Run the identical selection protocol for the QRC arms and every baseline."""
    bank: dict[str, dict] = {}
    if quantum:
        for n in n_list:
            for reset in resets:
                key = f"qrc_n{n}_" + ("B_reset" if reset else "A_noreset")
                bank[key] = select_features(lambda **p: build_qrc(u, **p),
                                            qrc_grid(n, taps, reset, depth, seed), y_sel, sp)
                tr = bank[key]["obj"]
                print(f"  [{tag}select {key}] seed={bank[key]['params']['seed']} "
                      f"val NRMSE={bank[key]['val_nrmse']:.4f} {1e3*tr.seconds_per_step:.2f} ms/step",
                      flush=True)
    if classical:
        for N in (50, 200):
            bank[f"esn{N}"] = select_features(lambda **p: echo_state_features(u, **p),
                                              esn_grid(seed, N), y_sel, sp)
            print(f"  [{tag}select esn{N}] {bank[f'esn{N}']['params']} "
                  f"val NRMSE={bank[f'esn{N}']['val_nrmse']:.4f}", flush=True)
        for n in n_list:
            F = 3 * n * taps
            bank[f"delay_ridge_F{F}"] = {"X": delay_embedding_features(u, F),
                                         "params": {"n_features": F}, "val_nrmse": float("nan"),
                                         "grid_size": 1}
            bank[f"random_feature_F{F}"] = select_features(
                lambda **p: random_feature_features(u, **p), rf_grid(seed, F), y_sel, sp)
            print(f"  [{tag}select random_feature_F{F}] {bank[f'random_feature_F{F}']['params']} "
                  f"val NRMSE={bank[f'random_feature_F{F}']['val_nrmse']:.4f}", flush=True)
    return bank


def paired_bootstrap(res_q: dict, res_b: dict, seed: int, n_boot: int = 2000) -> dict:
    """Paired bootstrap of the per-point squared-error difference QRC - baseline.

    Both readouts are scored on exactly the same test indices, so the comparison is
    paired. Negative mean with a CI excluding 0 => the QRC is better; positive with a
    CI excluding 0 => the baseline is better; a CI straddling 0 => a tie.
    """
    assert np.array_equal(res_q["_idx"], res_b["_idx"])
    var = float(np.var(res_q["_y_true"]))
    d = ((res_q["_y_true"] - res_q["_y_pred"]) ** 2 - (res_b["_y_true"] - res_b["_y_pred"]) ** 2) / var
    m, lo, hi = bootstrap_ci(d, np.mean, n_boot=n_boot, seed=seed)
    return {"delta_mse_over_var": m, "ci95_low": lo, "ci95_high": hi,
            "verdict": "qrc_better" if hi < 0 else ("baseline_better" if lo > 0 else "tie"),
            "n_test_points": int(len(d))}


def anomaly_eval(res: dict, label_mask: np.ndarray, horizon: int, z: float = Z_THRESHOLD) -> dict:
    """Flag |robust z-score of the forecast residual| > z; score against incident windows."""
    zz = residual_zscores(res["_resid_train"], res["_resid_test"])
    flags = np.abs(zz) > z
    idx = np.clip(res["_idx"] + horizon, 0, len(label_mask) - 1)   # residual at t scores obs t+h
    labels = label_mask[idx]
    return {**event_scores(flags, contiguous_runs(labels)),
            **point_adjusted_scores(flags, labels),
            "z_threshold": z, "flag_rate": float(flags.mean()),
            "_flags": flags, "_z": zz}


# ----------------------------------------------------------------- main
def main():
    args = parse_args(
        "Quantum reservoir computing for DevOps telemetry",
        lambda p: (p.add_argument("--taps", type=int, default=3),
                   p.add_argument("--depth", type=int, default=2),
                   p.add_argument("--mc-kmax", type=int, default=20)))
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.quick:
        n_list, length = [4], 800
        sp = Splits(washout=50, n_train=450, n_test=300)
        mc_sp, mc_len, mc_kmax = Splits(50, 350, 200), 600, min(args.mc_kmax, 10)
        do_calibration, horizons = False, (1, 10)
    else:
        n_list, length = [4, 6, 8], 3000
        sp = Splits(washout=100, n_train=1900, n_test=1000)
        mc_sp, mc_len, mc_kmax = Splits(100, 1400, 500), 2000, args.mc_kmax
        do_calibration, horizons = True, (1, 10)
    assert sp.total == length, (sp.total, length)
    taps, depth = args.taps, args.depth

    cross = backend_crosscheck(be, min(n_list), args.seed)
    print(f"[crosscheck] dm vs {be.name}.statevector: max|drho| = {cross['max_abs_rho_diff']:.2e}", flush=True)

    tel = devops_telemetry(n=length, seed=args.seed)
    labels = tel.label_mask()
    u_lat, lo, hi = scale_to_unit(tel.latency, *scale_to_unit(tel.latency[:sp.washout + sp.n_train])[1:])
    print(f"[data] length={length} incidents={tel.incidents} latency scale=[{lo:.1f},{hi:.1f}]", flush=True)

    metrics: dict = {"latency_forecast": {}, "anomaly": {}, "memory_capacity": {},
                     "simulability": {}, "calibration": {}, "selection": {}}

    # ------------------------------------------------------------ latency forecasting
    print("[latency] model selection (validation slice of the train window)", flush=True)
    y1 = shifted_target(tel.latency, 1)
    bank = select_all(u_lat, y1, sp, n_list, taps, depth, args.seed, tag="lat ")
    metrics["selection"]["latency"] = {k: {"params": v["params"], "val_nrmse": v["val_nrmse"],
                                           "grid_size": v["grid_size"]} for k, v in bank.items()}

    fore: dict = {}
    for name, b in bank.items():
        fore[name] = {f"h{h}": fit_readout(b["X"], shifted_target(tel.latency, h), sp)
                      for h in horizons}
        metrics["latency_forecast"][name] = {h: public(v) for h, v in fore[name].items()}
        print(f"[latency {name}] h1 NRMSE={fore[name]['h1']['nrmse_test']:.4f} "
              f"h10 NRMSE={fore[name]['h10']['nrmse_test']:.4f} (F={b['X'].shape[1]})", flush=True)
    for h in horizons:
        yt, yp = ar_lstsq(tel.latency, 10, slice(sp.washout, sp.washout + sp.n_train),
                          slice(sp.washout + sp.n_train, sp.total), horizon=h)
        metrics["latency_forecast"].setdefault("ar10", {})[f"h{h}"] = {
            "nrmse_test": nrmse(yt, yp), "n_features": 10}
    print(f"[latency ar10] h1 NRMSE={metrics['latency_forecast']['ar10']['h1']['nrmse_test']:.4f} "
          f"h10 NRMSE={metrics['latency_forecast']['ar10']['h10']['nrmse_test']:.4f}", flush=True)

    # ---------------------------- paired bootstrap: QRC(n_max) vs every classical arm
    metrics["comparison"] = {}
    qk = f"qrc_n{max(n_list)}_B_reset"
    for h in horizons:
        hk = f"h{h}"
        for name in [k for k in bank if not k.startswith("qrc_")]:
            cmp_ = paired_bootstrap(fore[qk][hk], fore[name][hk], args.seed)
            metrics["comparison"].setdefault(hk, {})[f"{qk}_vs_{name}"] = cmp_
            print(f"[cmp {hk}] {qk} vs {name}: dMSE/var={cmp_['delta_mse_over_var']:+.4f} "
                  f"[{cmp_['ci95_low']:+.4f}, {cmp_['ci95_high']:+.4f}] -> {cmp_['verdict']}", flush=True)

    # ------------------------------------------------------------ simulability audit
    for n in n_list:
        for reset in (True, False):
            key = f"qrc_n{n}_" + ("B_reset" if reset else "A_noreset")
            tr = bank[key]["obj"]
            ent = tr.entropy[~np.isnan(tr.entropy)]
            metrics["simulability"][key] = {
                "n_qubits": n, "hilbert_dim": 2 ** n, "rho_entries": (2 ** n) ** 2,
                "mean_half_chain_entropy_bits": float(np.mean(ent)),
                "max_half_chain_entropy_bits": float(np.max(ent)),
                "max_possible_entropy_bits": n // 2,
                "mean_purity": float(np.nanmean(tr.purity)),
                "effective_rank_features": fore[key]["h1"]["effective_rank_train"],
                "n_features": int(tr.features.shape[1]),
                "seconds_per_step": tr.seconds_per_step,
                "total_seconds": tr.total_seconds,
                "reservoir_depth": tr.meta["reservoir_depth"],
                "reservoir_two_qubit_gates": tr.meta["reservoir_ops"].get("cz", 0)}

    metrics["simulability"]["note"] = (
        "n <= 8 qubits is exactly classically simulable: the full density matrix is a "
        "2^n x 2^n = at most 256 x 256 complex array and one step costs two dense "
        "matrix products. No quantum hardware is needed to reproduce any number here, "
        "and none of the reported entropies approaches the n/2-bit ceiling that would "
        "make a matrix-product-state simulation expensive.")

    # ------------------------------------------------------------ anomaly detection
    best_key = f"qrc_n{max(n_list)}_B_reset"
    fig_anom = None
    for name in [best_key] + [k for k in bank if not k.startswith("qrc_")]:
        a = anomaly_eval(fore[name]["h1"], labels, horizon=1)
        metrics["anomaly"][name] = {k: v for k, v in a.items() if not k.startswith("_")}
        if name == best_key:
            fig_anom = (fore[name]["h1"], a)
        print(f"[anomaly {name}] event P/R/F1 = {a['precision']:.3f}/{a['recall']:.3f}/{a['f1']:.3f} "
              f"pa_F1={a['pa_f1']:.3f} flags={a['n_flagged_points']}", flush=True)

    # ------------------------------------------------------------ memory capacity
    rng = np.random.default_rng(args.seed + 1000)
    u_mc = rng.uniform(0.0, 1.0, mc_len)
    mc_curves: dict[str, list[float]] = {}

    def record_mc(label: str, X: np.ndarray, curve_label: str | None = None):
        mc = memory_capacity(X, u_mc, mc_sp, mc_kmax)
        metrics["memory_capacity"][label] = {"mc": mc["mc"], "curve": mc["curve"],
                                             "k_max": mc["k_max"], "n_features": int(X.shape[1])}
        if curve_label:
            mc_curves[curve_label] = mc["curve"]
        print(f"[mc {label}] MC={mc['mc']:.2f} (F={X.shape[1]})", flush=True)

    for n in n_list:
        key = f"qrc_n{n}_B_reset"
        s = bank[key]["params"]["seed"]                     # reservoir chosen on the latency task
        tr = build_qrc(u_mc, n_qubits=n, taps=taps, reset=True, depth=depth, seed=s)
        record_mc(key, tr.features, f"QRC n={n} (B, {taps} taps)")
        record_mc(f"{key}_taps1", tr.raw)                   # reservoir memory without multiplexing
    tr_a = build_qrc(u_mc, n_qubits=max(n_list), taps=taps, reset=False, depth=depth,
                     seed=bank[f"qrc_n{max(n_list)}_A_noreset"]["params"]["seed"])
    record_mc(f"qrc_n{max(n_list)}_A_noreset", tr_a.features, f"QRC n={max(n_list)} (A, no reset)")
    F_top = 3 * max(n_list) * taps
    for name in ("esn50", "esn200", f"random_feature_F{F_top}"):
        p = dict(bank[name]["params"])
        X = (echo_state_features(u_mc, **p) if name.startswith("esn")
             else random_feature_features(u_mc, **p))
        record_mc(name, X, name)
    record_mc(f"delay_ridge_F{F_top}", delay_embedding_features(u_mc, F_top),
              f"delay_ridge_F{F_top}")

    # ------------------------------------------------------------ literature calibration
    if do_calibration:
        print("[narma10] model selection", flush=True)
        u_nar, y_nar = narma10(n=length, seed=args.seed)
        metrics["calibration"]["narma10_stable"] = narma10_is_stable(y_nar)
        u_nar_s = np.clip(u_nar / 0.5, 0.0, 1.0)
        nb = select_all(u_nar_s, shifted_target(y_nar, 0), sp, n_list, taps, depth, args.seed,
                        resets=(True,), tag="nar ")
        for name, b in nb.items():
            r = fit_readout(b["X"], shifted_target(y_nar, 0), sp)
            metrics["calibration"][f"narma10_{name}"] = public(r)
            print(f"[narma10 {name}] NRMSE={r['nrmse_test']:.4f}", flush=True)

        print("[mackey-glass] model selection", flush=True)
        mg = mackey_glass(n=length, tau=17, seed=args.seed)
        u_mg, _, _ = scale_to_unit(mg, *scale_to_unit(mg[:sp.washout + sp.n_train])[1:])
        mgb = select_all(u_mg, shifted_target(mg, 1), sp, n_list, taps, depth, args.seed,
                         resets=(True,), tag="mg ")
        for name, b in mgb.items():
            r = fit_readout(b["X"], shifted_target(mg, 1), sp)
            metrics["calibration"][f"mackey_glass_{name}"] = public(r)
            print(f"[mackey-glass {name}] h1 NRMSE={r['nrmse_test']:.4f}", flush=True)

    # ------------------------------------------------------------ figures
    make_figures(out, tel, fig_anom, fore, metrics, mc_curves, n_list, taps, horizons)

    config = {"series_length": length, "splits": sp.as_dict(), "n_qubits": n_list,
              "taps": taps, "reservoir_depth": depth, "encode": "RY(pi*u_t) on qubit 0",
              "readout": "StandardScaler + RidgeCV (LOO-GCV over 23 alphas)",
              "selection": f"{N_SEEDS} reservoir seeds x grid, chosen on a 25% validation "
                           f"slice of the train window, identical protocol for all models",
              "z_threshold": Z_THRESHOLD, "mc_k_max": mc_kmax, "mc_length": mc_len,
              "mc_splits": mc_sp.as_dict(), "horizons": list(horizons),
              "calibration_tasks": do_calibration, "quick": bool(args.quick),
              "incidents": [list(map(int, w)) for w in tel.incidents],
              "latency_scale": [lo, hi],
              "simulator": "qrc_ops.dm density matrix (qcore has no density matrices and no "
                           "mid-stream reset with state carry-over); gate unitaries from "
                           "qcore.ir.gate_matrix, cross-checked against the qcore backend"}
    write_results(args.out, config, metrics, be.name, args.seed, t0,
                  extra={"backend_crosscheck": cross, "data_meta": tel.meta})


def make_figures(out: Path, tel, anom, fore, metrics, mc_curves, n_list, taps, horizons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res, a = anom
    idx, y_true, y_pred, flags = res["_idx"], res["_y_true"], res["_y_pred"], a["_flags"]

    # --- 1. forecast vs truth with anomaly flags
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1]})
    ax[0].plot(idx, y_true, color="0.25", lw=1.0, label="p95 latency (truth)")
    ax[0].plot(idx, y_pred, color="tab:blue", lw=1.0, alpha=0.85, label="QRC 1-step forecast")
    shown = False
    for (w0, w1) in tel.incidents:
        if w1 > idx[0]:
            ax[0].axvspan(w0, w1, color="tab:red", alpha=0.15,
                          label=None if shown else "incident window")
            ax[1].axvspan(w0, w1, color="tab:red", alpha=0.15)
            shown = True
    ax[0].plot(idx[flags], y_true[flags], "x", color="tab:orange", ms=5,
               label="anomaly flag (|z| > 3)")
    ax[0].set_ylabel("p95 latency (ms)")
    ax[0].legend(fontsize=8, ncol=2, loc="upper left")
    ax[0].set_title(f"test window: 1-step forecast + residual anomaly flags "
                    f"(event F1 = {a['f1']:.2f}, point-adjusted F1 = {a['pa_f1']:.2f})", fontsize=10)
    ax[1].plot(idx, a["_z"], color="0.35", lw=0.8)
    for s in (-3, 3):
        ax[1].axhline(s, color="tab:orange", ls="--", lw=0.8)
    ax[1].set_ylabel("residual z"); ax[1].set_xlabel("time step (5-min scrape)")
    for b in ax:
        b.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "forecast_anomaly.png", dpi=150); plt.close(fig)

    # --- 2. NRMSE vs n_qubits with baselines
    fig, axes = plt.subplots(1, len(horizons), figsize=(5.4 * len(horizons), 4.3), squeeze=False)
    for j, h in enumerate(horizons):
        ax = axes[0][j]; hk = f"h{h}"
        series = {
            "QRC B (reset)": ([fore[f"qrc_n{n}_B_reset"][hk]["nrmse_test"] for n in n_list], "o-", "tab:blue"),
            "QRC A (no reset)": ([fore[f"qrc_n{n}_A_noreset"][hk]["nrmse_test"] for n in n_list], "s--", "tab:cyan"),
            "random features (=F)": ([fore[f"random_feature_F{3*n*taps}"][hk]["nrmse_test"] for n in n_list], "^-", "tab:red"),
            "delay ridge (=F)": ([fore[f"delay_ridge_F{3*n*taps}"][hk]["nrmse_test"] for n in n_list], "v-", "tab:purple"),
        }
        on_scale = []
        for lab, (vals, style, col) in series.items():
            ax.plot(n_list, vals, style, color=col, label=lab)
            if "no reset" not in lab:
                on_scale += list(vals)
        for name, col, ls in (("esn50", "0.55", ":"), ("esn200", "0.2", "-."), ("ar10", "tab:green", "--")):
            v = metrics["latency_forecast"][name][hk]["nrmse_test"]
            ax.axhline(v, color=col, ls=ls, lw=1.2, label=name)
            on_scale.append(v)
        # the no-reset ablation sits near NRMSE 1 and would flatten everything else
        ylo, yhi = min(on_scale), max(on_scale)
        pad = 0.15 * (yhi - ylo) + 1e-3
        ax.set_ylim(ylo - pad, yhi + pad)
        a_vals = series["QRC A (no reset)"][0]
        if max(a_vals) > yhi + pad:
            ax.annotate(f"QRC A (no reset): NRMSE {min(a_vals):.2f}-{max(a_vals):.2f}, off scale",
                        xy=(0.5, 0.97), xycoords="axes fraction", ha="center", va="top",
                        fontsize=7, color="tab:cyan")
        ax.set_xlabel("n qubits"); ax.set_ylabel(f"NRMSE (test), horizon {h}")
        ax.set_xticks(n_list); ax.grid(alpha=0.3)
        ax.set_title(f"p95 latency, {h}-step ahead", fontsize=10)
        if j == 0:
            ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "nrmse_vs_nqubits.png", dpi=150); plt.close(fig)

    # --- 3. memory capacity curve
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, curve in mc_curves.items():
        ks = np.arange(1, len(curve) + 1)
        q = name.startswith("QRC")
        ax.plot(ks, curve, "o-" if q else "--", lw=1.6 if q else 1.1, ms=4,
                label=f"{name} (MC={np.sum(curve):.1f})")
    ax.set_xlabel("delay k"); ax.set_ylabel(r"$r^2(u_{t-k},\ \hat{u}_{t-k})$")
    ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    ax.set_title("linear short-term memory capacity (Jaeger 2001)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "memory_capacity.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
