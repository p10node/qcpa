"""Experiment 40 — laptop side of the dynamic-circuit GHZ experiment.

Builds exactly the circuits scripts/hardware_run_ibm.py submits by default (same path search, windows, plans) on the
calibration of --backend (default fake:fez), transpiles them through qcore.hwjob (dry-run table), and computes every
referee and prediction the device numbers will be compared with:
  1. exact: Stim stabilizer check of every plan (all generators +1 for random mid-circuit outcomes) and noiseless
     sampling through the same estimators (F = 1), plus the cost of that referee at sizes far beyond any device;
  2. Stim circuit-level noise model on the chosen qubits (noise.py): F_TG, F_pop, ⟨ZZ⟩, P_Z, ⟨X^⊗n⟩ per (n, protocol),
     raw and readout-mitigated; exact model expectations from Stim's detector error model; loss decomposition
     (readout-only, gate-only, idle-only, feed-forward-only = B − C);
  3. ablations: feed-forward latency, reuse without reset, end-ladder baseline, dynamical-decoupling ceiling
     (T2 → 2 T1), faster mid-circuit readout;
  4. homogeneous-chain extrapolation (fake_fez medians) to n = 1024 and the B-vs-A crossover sizes;
  5. the local noisy rehearsal through the harness (`scripts/hardware_run_ibm.py --backend fake:fez --submit`,
     Aer MPS + scheduled idle relaxation), compared with the Stim model on the same qubits.
Writes results/results.json, CSV tables and figures.

    uv run python run.py --quick          # < 2 min: Stim predictions n ≤ 32, tiny rehearsal (n = 8; 200 shots)
    uv run python run.py                  # full: n ≤ 100, extrapolation to 1024, rehearsal of the 30-circuit job
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import qcore                                                                            # noqa: E402
from qcore.hwjob import estimate_qpu_seconds, get_backend, transpile_items             # noqa: E402

from dynamic_entanglement.analysis import cz_depth                                     # noqa: E402
from dynamic_entanglement.circuits import PROTOCOLS, SHORT, make_plan, stim_check_stabilizers, without_frame  # noqa: E402
from dynamic_entanglement.job import JobConfig, build_items                            # noqa: E402
from dynamic_entanglement.noise import Calibration, plan_duration                       # noqa: E402
from dynamic_entanglement.predict import MECHANISMS, model_expectations, stim_predict, true_state_fidelity  # noqa: E402

NAME = "exp40-dynamic-ghz"
KEYS = ("F_TG", "F_pop", "zz_mean", "p_z", "x_all")


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- sections
def dry_run_table(items) -> list[dict]:
    rows = []
    for it in items:
        m = it.meta
        rows.append({"label": it.label, "n": m["n"], "protocol": m.get("protocol", m["kind"]), "basis": m.get("basis"),
                     "n_2q": it.n_2q, "cz_depth": cz_depth(it.isa), "depth_2q_harness": it.depth_2q, "swaps": it.swaps,
                     "qubits_used": len(m["window"]), "n_mid": m.get("n_mid", 0),
                     "if_else": it.ops.get("if_else", 0), "reset": it.ops.get("reset", 0),
                     "duration_us_harness": None if it.duration_s is None else round(it.duration_s * 1e6, 3),
                     "cost_factor": it.cost_factor})
    return rows


def exact_section(sizes, cfg, seed, scaling_sizes=(128, 1024, 4096)) -> dict:
    out = {"checks": {}, "noiseless_sampled": {}, "scaling": []}
    for n in sizes:
        for proto in PROTOCOLS:
            plan = make_plan(n, proto, reuse=cfg.reuse, ladder=cfg.ladder)
            ok = all(stim_check_stabilizers(plan)["ok"] for _ in range(5))
            out["checks"][f"{proto}_n{n}"] = ok
            r = stim_predict(plan, Calibration.uniform(n), 2000, seed + n, mitigate=False, n_boot=20,
                             **MECHANISMS["noiseless"])
            out["noiseless_sampled"][f"{proto}_n{n}"] = {k: r["raw"][k] for k in KEYS}
    for n in scaling_sizes:
        row = {"n": n}
        for proto in ("unitary", "dynamic"):
            plan = make_plan(n, proto, reuse=cfg.reuse)
            t0 = time.perf_counter()
            ok = stim_check_stabilizers(plan)["ok"]
            row[f"{proto}_ok"] = ok
            row[f"{proto}_s"] = round(time.perf_counter() - t0, 4)
        out["scaling"].append(row)
    out["all_ok"] = all(out["checks"].values()) and all(r["unitary_ok"] and r["dynamic_ok"] for r in out["scaling"])
    return out


def predictions(sizes, info, be, cfg, shots, seed, t_ff, mechanisms) -> dict:
    out = {}
    for n in sizes:
        win = info["windows"][str(n)]["qubits"]
        cal = Calibration.from_backend(be, win)
        for i, proto in enumerate(PROTOCOLS):
            plan = make_plan(n, proto, reuse=cfg.reuse, ladder=cfg.ladder)
            t0 = time.perf_counter()
            rec = {"n": n, "protocol": proto, "physical_qubits": win, "calibration": cal.summary(),
                   "duration_us": plan_duration(plan, cal, t_ff) * 1e6}
            for mech in mechanisms:                    # sampled (F_pop needs P_Z) only for the full model
                rec[mech] = {}
                if mech == "all":
                    r = stim_predict(plan, cal, shots, seed + 1000 * n + 10 * i, t_ff, mitigate=True, n_boot=200)
                    rec[mech] = {v: {k: r[v][k] for k in KEYS + ("F_pop_se", "F_TG_se", "x_all_se", "gme_certified_2se")}
                                 for v in ("raw", "mit")}
                rec[mech]["exact_model"] = model_expectations(plan, cal, t_ff, **MECHANISMS[mech])
                rec[mech]["exact_model"].pop("zz")
            rec["all"]["true_state"] = true_state_fidelity(plan, cal, shots, seed + 1000 * n + 10 * i + 5, t_ff)
            if proto == "dynamic":
                r = stim_predict(plan, cal, shots, seed + 1000 * n + 7, 0.0, mitigate=False, n_boot=200)
                rec["all_tff0"] = {"raw": {k: r["raw"][k] for k in KEYS + ("F_pop_se",)}}
            if proto == "deferred":                    # control: the same circuits with the mid-circuit outcomes ignored
                r = stim_predict(plan, cal, shots, seed + 1000 * n + 9, t_ff, mitigate=False, n_boot=200,
                                 analysis_plan=without_frame(plan))
                rec["control_no_frame"] = {"raw": {k: r["raw"][k] for k in KEYS + ("F_pop_se",)}}
            rec["stim_s"] = round(time.perf_counter() - t0, 2)
            out[f"{proto}_n{n}"] = rec
            a = rec["all"]["raw"]
            log(f"  {SHORT[proto]} {proto:9s} n={n:3d}: F_TG {a['F_TG']:7.3f}  F_pop {a['F_pop']:6.3f} ± {a['F_pop_se']:.3f}  "
                f"<ZZ> {a['zz_mean']:.3f}  P_Z {a['p_z']:.3f}  <X^n> {a['x_all']:6.3f}  | mitigated F_pop "
                f"{rec['all']['mit']['F_pop']:6.3f}  | state F {rec['all']['true_state']['F_state']:.3f}  | exact-model F_TG "
                f"{rec['all']['exact_model']['F_TG']:7.3f}  ({rec['stim_s']} s)")
    return out


def decomposition(pred) -> dict:
    """1 − F_TG (exact model) per mechanism: additive to first order, so the parts should sum to the total."""
    out = {}
    for lab, rec in pred.items():
        tot = 1 - rec["all"]["exact_model"]["F_TG"]
        parts = {m: 1 - rec[m]["exact_model"]["F_TG"] for m in ("readout_only", "gate_only", "idle_only") if m in rec}
        out[lab] = {"total_loss_F_TG": tot, **{f"loss_{k}": v for k, v in parts.items()},
                    "sum_of_parts": sum(parts.values()) if parts else None}
    for lab in list(out):
        if lab.startswith("dynamic_"):
            n = lab.split("_n")[1]
            d, c = pred[lab], pred.get(f"deferred_n{n}")
            if c:
                out[lab]["feedforward_only_F_TG"] = c["all"]["exact_model"]["F_TG"] - d["all"]["exact_model"]["F_TG"]
                out[lab]["feedforward_only_F_pop"] = c["all"]["raw"]["F_pop"] - d["all"]["raw"]["F_pop"]
                out[lab]["feedforward_only_F_pop_se"] = float(np.hypot(c["all"]["raw"]["F_pop_se"], d["all"]["raw"]["F_pop_se"]))
    return out


def ablations(sizes, info, be, cfg, t_ff) -> dict:
    out = {}
    for n in sizes:
        win = info["windows"][str(n)]["qubits"]
        cal = Calibration.from_backend(be, win)
        dd = dataclasses.replace(cal, t2=2 * cal.t1)                       # pure dephasing removed: a DD ceiling
        fast = dataclasses.replace(cal, t_meas=cal.t_meas / 3, t_reset=cal.t_reset / 3)
        rows = {}

        def ex(proto, c=cal, tff=t_ff, **kw):
            return model_expectations(make_plan(n, proto, **kw), c, tff)
        for proto in PROTOCOLS:
            rows[f"{proto}_baseline"] = ex(proto)
            rows[f"{proto}_dd_ceiling"] = ex(proto, dd)
            rows[f"{proto}_fast_readout_x3"] = ex(proto, fast) if proto != "unitary" else None
        rows["unitary_end_ladder"] = ex("unitary", ladder="end")
        rows["dynamic_reuse_frame"] = ex("dynamic", reuse="frame")
        rows["deferred_reuse_frame"] = ex("deferred", reuse="frame")
        for t in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            rows[f"dynamic_tff_{t:g}us"] = ex("dynamic", tff=t * 1e-6)
        out[str(n)] = {k: (None if v is None else {kk: v[kk] for kk in ("F_TG", "zz_mean", "x_all")}) for k, v in rows.items()}
    return out


def extrapolate(sizes, t_ff) -> dict:
    out = {}
    base = Calibration.uniform(4)
    for variant, kw in (("fez_median", {}), ("dd_ceiling", {"t2": 2 * float(base.t1[0])})):
        out[variant] = {}
        for n in sizes:
            cal = Calibration.uniform(n, **kw)
            out[variant][str(n)] = {}
            for proto in PROTOCOLS:
                plan = make_plan(n, proto)
                e = model_expectations(plan, cal, t_ff)
                e.pop("zz")
                e["duration_us"] = plan_duration(plan, cal, t_ff) * 1e6
                out[variant][str(n)][proto] = e
        for key in ("log_x_all", "zz_mean", "F_TG"):
            for a in ("dynamic", "deferred"):
                xs = [n for n in sizes if out[variant][str(n)][a][key] > out[variant][str(n)]["unitary"][key]]
                tail = [n for n in sizes if all(m in xs for m in sizes if m >= n)]
                out[variant][f"crossover_{a}_vs_unitary_{key}"] = min(tail) if tail else None
        # per-qubit coherence: −ln⟨X^⊗n⟩ / n at the largest size (decay constant)
        nmax = str(max(sizes))
        out[variant]["coherence_loss_per_qubit_at_nmax"] = {
            p: -out[variant][nmax][p]["log_x_all"] / int(nmax) for p in PROTOCOLS}
    return out


def run_rehearsal(out_dir: Path, shots: int, sizes, seed: int, quick: bool, extra=()) -> Path | None:
    cmd = [sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez", "--submit",
           "--shots", str(shots), "--seed", str(seed), "--out", str(out_dir), "--sizes", *map(str, sizes),
           "--n-boot", "300" if not quick else "100", "--stim-shots", "10000" if not quick else "2000", *extra]
    log(f"[{NAME}] rehearsal: {' '.join(cmd[1:])}")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "rehearsal.log").open("w") as fh:                  # streamed, so progress is visible
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True)
    log(f"[{NAME}] rehearsal finished in {time.perf_counter() - t0:.0f} s (exit {r.returncode})")
    p = out_dir / f"{NAME}_fake_fez_local.json"
    return p if r.returncode == 0 and p.exists() else None


def run_dry(out_dir: Path) -> Path | None:
    cmd = [sys.executable, str(ROOT / "scripts" / "hardware_run_ibm.py"), "--backend", "fake:fez", "--out", str(out_dir)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    p = out_dir / f"{NAME}_dry_run.json"
    return p if r.returncode == 0 and p.exists() else None


def compare_rehearsal(rec: dict) -> dict:
    """Rehearsal (Aer MPS, fake-backend noise incl. scheduled idle relaxation, no feed-forward latency) vs the Stim
    model on the same qubits: for A and C the model with t_ff, for B the model with t_ff = 0 (Aer has no latency)."""
    out = {}
    for lab, row in rec["metrics"]["per_circuit_pair"].items():
        m = row["measured"]["raw"]
        model = row.get("stim_model_tff0") if row["protocol"] == "dynamic" else row["stim_model"]["raw"]
        se_m = row["stim_model"]["raw"]["F_pop_se"]
        o = {"n": row["n"], "protocol": row["protocol"], "shots": row["shots"][0]}
        for k in ("F_pop", "x_all", "zz_mean", "p_z", "F_TG"):
            o[f"rehearsal_{k}"] = m[k]
            o[f"model_{k}"] = model[k]
        o["rehearsal_F_pop_se"] = m["F_pop_se"]
        o["z_F_pop"] = (m["F_pop"] - model["F_pop"]) / float(np.hypot(m["F_pop_se"], se_m))
        o["rehearsal_mit_F_pop"] = row["measured"].get("mit", {}).get("F_pop")
        if row.get("ff_contrast"):
            o["ff_contrast"] = row["ff_contrast"]["contrast"]
            o["ff_contrast_se"] = row["ff_contrast"]["contrast_se"]
        out[lab] = o
    for n, c in rec["metrics"].get("comparisons", {}).items():     # Aer has no latency: these must be ≈ 0
        if c.get("t_ff_estimate") and "t_ff_us" in c["t_ff_estimate"]:
            out[f"t_ff_estimate_n{n}"] = c["t_ff_estimate"]
    return out


# ----------------------------------------------------------------------------- figures / tables
def figures(out: Path, pred: dict, ext: dict, reh: dict | None, abl: dict, device: dict | None = None) -> list[str]:
    """device (scripts/analyse_hardware_record.py): {label: {n, protocol, F_pop, F_pop_se, zz_mean, zz_mean_se, x_all,
    x_all_se, model_*}, "_latency": {...}, "_label": str} — the device points and the Stim model on the device's own
    qubits are drawn on top of the pre-registered (fake_fez) curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    col = {"unitary": "#1f77b4", "dynamic": "#d62728", "deferred": "#2ca02c"}
    sizes = sorted({r["n"] for r in pred.values()})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2 if not device else 5.0))
    for proto in PROTOCOLS:
        rs = [pred[f"{proto}_n{n}"] for n in sizes]
        lab = f"{SHORT[proto]} {proto}"
        ax[0].errorbar(sizes, [r["all"]["raw"]["F_pop"] for r in rs], yerr=[r["all"]["raw"]["F_pop_se"] for r in rs],
                       color=col[proto], marker="o", label=lab + " (raw)")
        ax[0].plot(sizes, [r["all"]["mit"]["F_pop"] for r in rs], color=col[proto], ls="--", marker="x",
                   label=lab + " (readout-mitigated)")
        ax[1].plot(sizes, [r["all"]["exact_model"]["zz_mean"] for r in rs], color=col[proto], marker="o", label=lab)
        ax[2].semilogy(sizes, [max(r["all"]["exact_model"]["x_all"], 1e-6) for r in rs], color=col[proto], marker="o",
                       label=lab)
        if reh:
            pts = [(v["n"], v["rehearsal_F_pop"], v["rehearsal_F_pop_se"], v["rehearsal_zz_mean"], v["rehearsal_x_all"])
                   for v in reh.values() if v.get("protocol") == proto]
            if pts:
                pts.sort()
                ax[0].errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], color=col[proto],
                               marker="s", ls="none", mfc="white", label=lab + " fake:fez rehearsal")
                ax[1].plot([p[0] for p in pts], [p[3] for p in pts], color=col[proto], marker="s", ls="none", mfc="white")
                pos = [p for p in pts if p[4] > 0]          # ⟨X⟩ ≤ 0 (shot noise) cannot go on a log axis
                ax[2].semilogy([p[0] for p in pos], [p[4] for p in pos], color=col[proto], marker="s",
                               ls="none", mfc="white")
    if device:
        from matplotlib.lines import Line2D
        for proto in PROTOCOLS:
            ds = sorted((v for k, v in device.items() if not k.startswith("_") and v["protocol"] == proto),
                        key=lambda v: v["n"])
            ns = [v["n"] for v in ds]
            ax[0].plot(ns, [v["model_F_pop"] for v in ds], color=col[proto], ls=":", marker="+", ms=8)
            ax[0].errorbar(ns, [v["F_pop"] for v in ds], yerr=[2 * v["F_pop_se"] for v in ds], color=col[proto],
                           marker="D", ms=6, ls="none", mec="k", mew=0.6, capsize=2)
            ax[1].plot(ns, [v["model_zz_mean"] for v in ds], color=col[proto], ls=":", marker="+", ms=8)
            ax[1].errorbar(ns, [v["zz_mean"] for v in ds], yerr=[2 * v["zz_mean_se"] for v in ds], color=col[proto],
                           marker="D", ms=6, ls="none", mec="k", mew=0.6, capsize=2)
            ax[2].semilogy(ns, [max(v["model_x_all"], 1e-6) for v in ds], color=col[proto], ls=":", marker="+", ms=8)
            sig = [v for v in ds if v["x_all"] > 3 * v["x_all_se"]]
            lim = [v for v in ds if v["x_all"] <= 3 * v["x_all_se"]]
            ax[2].errorbar([v["n"] for v in sig], [v["x_all"] for v in sig], yerr=[2 * v["x_all_se"] for v in sig],
                           color=col[proto], marker="D", ms=6, ls="none", mec="k", mew=0.6, capsize=2)
            ax[2].plot([v["n"] for v in lim], [max(v["x_all"], 0) + 2 * v["x_all_se"] for v in lim], color=col[proto],
                       marker="v", ms=6, ls="none", mec="k", mew=0.6)
        style = [Line2D([], [], color="k", marker="o", label="Stim model, fake_fez windows (pre-registered, raw)"),
                 Line2D([], [], color="k", ls="--", marker="x", label="same, readout-mitigated"),
                 Line2D([], [], color="k", marker="s", mfc="white", ls="none", label="fake:fez rehearsal (Aer MPS)"),
                 Line2D([], [], color="k", ls=":", marker="+", ms=8, label="Stim model on the device qubits (run-time cal.)"),
                 Line2D([], [], color="k", marker="D", mec="k", ls="none", label=f"{device.get('_label', 'device')} raw ± 2 SE"),
                 Line2D([], [], color="k", marker="v", ls="none", label="device ⟨X⟩ ≤ 3 SE: 2-SE upper limit")]
        protos = [Line2D([], [], color=col[p], lw=4, label=f"{SHORT[p]} {p}") for p in PROTOCOLS]
        fig.legend(handles=protos + style, fontsize=7.5, loc="lower center", ncol=5, frameon=False)
    ax[0].axhline(0.5, color="k", lw=0.8, ls=":")
    ax[0].text(sizes[0], 0.52, "GME witness threshold F = 1/2", fontsize=8)
    ax[0].set(xscale="log", xlabel="n (GHZ size)", ylabel="F_pop = P_Z − (1 − ⟨X^⊗n⟩)/2",
              title="fidelity lower bound" + (": model, rehearsal, device" if device else " (Stim model)"))
    ax[1].set(xscale="log", xlabel="n", ylabel="mean ⟨Z_i Z_i+1⟩",
              title="populations" + (" (lines: exact model)" if device else " (exact model)"))
    ax[2].set(xscale="log", xlabel="n", ylabel="⟨X^⊗n⟩",
              title="coherence (lines: exact model)" if device else "coherence (exact model; squares: rehearsal > 0)")
    if not device:
        ax[0].legend(fontsize=6.5)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
    else:
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    p = out / "fidelity_vs_n.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for vi, variant in enumerate(("fez_median", "dd_ceiling")):
        e = ext[variant]
        ns = sorted(int(k) for k in e if k.isdigit())
        for proto in PROTOCOLS:
            ax[vi].plot(ns, [e[str(n)][proto]["log_x_all"] / np.log(10) for n in ns], color=col[proto], marker="o",
                        label=f"{SHORT[proto]} log10 ⟨X^⊗n⟩")
            ax2 = ax[vi].twinx() if proto == "unitary" else ax2
            ax2.plot(ns, [e[str(n)][proto]["zz_mean"] for n in ns], color=col[proto], ls="--", marker=".",
                     label=f"{SHORT[proto]} mean ⟨ZZ⟩ (right)")
        ax2.set_ylabel("mean ⟨Z_i Z_i+1⟩ (dashed)")
        ax[vi].set(xscale="log", xlabel="n", ylabel="log10 ⟨X^⊗n⟩ (solid)",
                   title=f"homogeneous chain, {'fake_fez medians' if vi == 0 else 'DD ceiling (T2 = 2 T1)'}")
        ax2.legend(fontsize=7, loc="lower right")
        ax[vi].legend(fontsize=7)
    fig.tight_layout()
    p = out / "extrapolation.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)

    n_abl = sorted(abl, key=int)
    lat = (device or {}).get("_latency") or {}
    lat_n = sorted((n for n, t in lat.items() if n.isdigit() and ("t_ff_us" in t or "from_zz" in t)), key=int)
    if lat_n:
        fig, axs = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1.25, 1]})
        ax = axs[0]
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
    ts = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    for n in n_abl:
        ax.plot(ts, [abl[n][f"dynamic_tff_{t:g}us"]["x_all"] for t in ts], marker="o", label=f"B, n = {n}")
        ax.axhline(abl[n]["deferred_baseline"]["x_all"], ls=":", lw=0.8, color=ax.lines[-1].get_color())
    ax.set(xlabel="feed-forward latency t_ff (µs)", ylabel="⟨X^⊗n⟩ (exact model)", yscale="log",
           title="B vs feed-forward latency (dotted: C)" + (", fake_fez windows" if lat_n else ""))
    if lat_n:
        comb = lat.get("combined")
        if comb:
            lo, hi = comb["ci95_us"]
            ax.axvspan(lo, hi, color="0.85", zorder=0, label=f"device t_ff 95 % CI ({lo:.2f}–{hi:.2f} µs)")
        b = axs[1]
        pos = {n: i for i, n in enumerate(lat_n)}
        xn = [n for n in lat_n if "t_ff_us" in lat[n]]
        xs = np.array([pos[n] for n in xn]) - 0.12
        est = np.array([lat[n]["t_ff_us"] for n in xn])
        ci = np.array([lat[n]["ci95_boot_us"] for n in xn])
        b.errorbar(xs, est, yerr=[est - ci[:, 0], ci[:, 1] - est], marker="D", color="#d62728", mec="k", ls="none",
                   capsize=3, label="from ⟨X^⊗n⟩: ln(⟨X⟩_C/⟨X⟩_B)/Σ 1/T2, 95 % bootstrap CI")
        b.plot(xs, [lat[n]["model_estimator_at_tff_1us"] for n in xn], "k+", ms=10, ls="none",
               label="⟨X⟩ estimator on the model at t_ff = 1 µs / 0 (+ / ×)")
        b.plot(xs, [lat[n]["model_estimator_at_tff_0"] for n in xn], "kx", ms=8, ls="none")
        zn = [n for n in lat_n if "from_zz" in lat[n]]
        if zn:
            zt = np.array([lat[n]["from_zz"]["t_ff_us"] for n in zn])
            zse = np.array([lat[n]["from_zz"]["se_us"] for n in zn])
            b.errorbar(np.array([pos[n] for n in zn]) + 0.12, zt, yerr=1.96 * zse, marker="o", color="#9467bd",
                       mec="k", ls="none", capsize=3, label="from mean ⟨ZZ⟩ (B − C vs model slope; post hoc), 95 % CI")
        b.axhline(1.0, color="k", ls="--", lw=0.8, label="latency assumed by the model (1 µs)")
        if comb:
            b.axhspan(comb["ci95_us"][0], comb["ci95_us"][1], xmax=(max(pos[n] for n in xn) + 1.1) / (len(lat_n) + 0.2),
                      color="0.85", zorder=0, label=f"⟨X⟩ estimates combined: {comb['t_ff_us']:.2f} ± {comb['se_us']:.2f} µs")
        b.axhline(0, color="k", lw=0.6)
        xs = np.arange(len(lat_n))
        b.set_xticks(xs, [f"n = {n}" for n in lat_n])
        b.set_xlim(-0.6, len(lat_n) - 0.4)
        b.set(ylabel="effective feed-forward latency (µs)", title=f"{device.get('_label', 'device')}: latency from B vs C")
        b.legend(fontsize=6.5, loc="upper left")
        b.set_ylim(min(-0.4, b.get_ylim()[0]), max(3.2, b.get_ylim()[1]))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = out / "feedforward_latency.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    files.append(p.name)
    return files


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


# ----------------------------------------------------------------------------- main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="fake:fez", help="calibration source (fake:fez|marrakesh|kingston|torino)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--stim-shots", type=int, default=None)
    ap.add_argument("--t-ff-us", type=float, default=1.0)
    ap.add_argument("--rehearsal-shots", type=int, default=None)
    ap.add_argument("--no-rehearsal", action="store_true",
                    help="do not rerun the harness rehearsals; reuse the records in <out>/hardware (and …/full_n8) if present")
    ap.add_argument("--smoke", action="store_true", help="tests only: n ≤ 16, short path search, no rehearsal")
    args = ap.parse_args(argv)
    if args.smoke:
        args.quick, args.no_rehearsal = True, True
    T0 = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_ff = args.t_ff_us * 1e-6
    shots = args.stim_shots or (500 if args.smoke else 3000 if args.quick else 20_000)
    mechanisms = ("all", "readout_only", "gate_only", "idle_only")

    be = get_backend(args.backend)
    cfg = JobConfig()                                  # the hardware script's default job
    if args.smoke:
        cfg = JobConfig(sizes=[8, 16], path_budget=2000, path_restarts=1)
    log(f"[{NAME}] backend {be.name}; building the default hardware job")
    items, info = build_items(be, cfg)
    transpile_items(items, be, opt_level=1, seed=args.seed)
    dry = dry_run_table(items)
    qpu = estimate_qpu_seconds(items, 4000)
    log(f"[{NAME}] path {info['path_len']} qubits (dropped {len(info['dropped_qubits'])} qubits / "
        f"{len(info['dropped_edges'])} couplers), sizes {info['sizes']}, {len(items)} circuits, swaps "
        f"{sum(1 for r in dry if r['swaps'] != 0)}, estimate {qpu:.0f} QPU s")
    for r in dry[::2]:
        log(f"  {r['label']:18s} CZ {r['n_2q']:4d}  CZ depth {r['cz_depth']:3d}  mid {r['n_mid']:3d}  if_else {r['if_else']:3d}  "
            f"dur {r['duration_us_harness']} µs  ×{r['cost_factor']}")
    sizes = info["sizes"] if not args.quick else [n for n in info["sizes"] if n <= (16 if args.smoke else 32)]

    log(f"[{NAME}] exact referee (Stim)")
    exact = exact_section(sizes, cfg, args.seed, (128,) if args.smoke else (128, 1024) if args.quick else (128, 1024, 4096))
    log(f"  all stabilizer checks pass: {exact['all_ok']}; referee cost {exact['scaling']}")

    log(f"[{NAME}] Stim noise-model predictions ({shots} shots per circuit, t_ff = {args.t_ff_us} µs)")
    pred = predictions(sizes, info, be, cfg, shots, args.seed, t_ff, mechanisms)
    dec = decomposition(pred)
    for lab, d in dec.items():
        log(f"  {lab:14s} 1 − F_TG = {d['total_loss_F_TG']:.3f}: readout {d.get('loss_readout_only', 0):.3f}, gate "
            f"{d.get('loss_gate_only', 0):.3f}, idle {d.get('loss_idle_only', 0):.3f}"
            + (f", feed-forward (C − B) {d['feedforward_only_F_TG']:+.3f}" if "feedforward_only_F_TG" in d else ""))

    abl_sizes = [16] if args.quick else [n for n in (16, 64, 100) if n in info["sizes"]]
    abl_sizes = [n for n in abl_sizes if n in info["sizes"]] or [min(info["sizes"])]
    log(f"[{NAME}] ablations (exact model) at n = {abl_sizes}")
    abl = ablations(abl_sizes, info, be, cfg, t_ff)
    for n, rows in abl.items():
        log(f"  n={n}: " + ", ".join(f"{k} X={v['x_all']:.3f}" for k, v in rows.items() if v and ("baseline" in k or "dd" in k)))

    ext_sizes = [8, 16, 32] if args.smoke else [8, 16, 32, 64, 128] if args.quick else [8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    log(f"[{NAME}] homogeneous-chain extrapolation to n = {max(ext_sizes)}")
    ext = extrapolate(ext_sizes, t_ff)
    for v in ("fez_median", "dd_ceiling"):
        log(f"  {v}: crossovers " + ", ".join(f"{k.replace('crossover_', '')}={ext[v][k]}" for k in ext[v] if k.startswith("crossover")))

    reh_cmp, reh_path = None, None
    hw_dir = (out / "hardware") if not args.quick else (out / "quick_rehearsal")
    if not args.quick:
        dp = run_dry(out / "hardware")
        log(f"[{NAME}] dry-run record: {dp}")
    if not args.no_rehearsal:
        rs = args.rehearsal_shots or (200 if args.quick else 300)
        reh_path = run_rehearsal(hw_dir, rs, [8] if args.quick else cfg.sizes, args.seed, args.quick)
    else:
        cand = hw_dir / f"{NAME}_fake_fez_local.json"
        reh_path = cand if cand.exists() else None
    if reh_path:
        rec = json.loads(reh_path.read_text())
        reh_cmp = compare_rehearsal(rec)
        log(f"[{NAME}] rehearsal vs Stim model on the same qubits ({reh_path.name}):")
        for lab, o in reh_cmp.items():
            if lab.startswith("t_ff_estimate"):
                log(f"  {lab}: {o['t_ff_us']:+.2f} ± {o['t_ff_se_us']:.2f} µs (no latency in Aer)")
                continue
            log(f"  {lab:14s} F_pop {o['rehearsal_F_pop']:6.3f} ± {o['rehearsal_F_pop_se']:.3f}  model {o['model_F_pop']:6.3f}  "
                f"(z {o['z_F_pop']:+.1f});  <X^n> {o['rehearsal_x_all']:6.3f} vs {o['model_x_all']:6.3f};  <ZZ> "
                f"{o['rehearsal_zz_mean']:.3f} vs {o['model_zz_mean']:.3f}")

    full8 = None
    if not args.quick:                                 # the --full extras at n = 8: parity oscillations + readout cal
        if args.no_rehearsal:
            p8 = out / "hardware" / "full_n8" / f"{NAME}_fake_fez_local.json"
            p8 = p8 if p8.exists() else None
        else:
            p8 = run_rehearsal(out / "hardware" / "full_n8", 1000, [8], args.seed, False, extra=("--full",))
        if p8:
            m8 = json.loads(p8.read_text())["metrics"]
            full8 = {"parity_oscillations": m8["parity_oscillations"],
                     "readout_calibration_used": {k: r["readout_model"] for k, r in m8["per_circuit_pair"].items()},
                     "F_pop_raw_mit": {k: [r["measured"]["raw"]["F_pop"], r["measured"]["raw"]["F_pop_se"],
                                           r["measured"]["mit"]["F_pop"], r["measured"]["mit"]["F_pop_se"]]
                                       for k, r in m8["per_circuit_pair"].items()},
                     "record": str(p8)}
            for k, po in m8["parity_oscillations"].items():
                log(f"  --full rehearsal {k}: parity-oscillation C = {po['C']:.3f} ± {po['C_se']:.3f}, F_po = "
                    f"{po['F_po']:.3f} ± {po['F_po_se']:.3f} vs F_pop {po.get('F_pop_same_n', float('nan')):.3f}")

    files = figures(out, pred, ext, reh_cmp, abl)
    rows = []
    for lab, r in pred.items():
        a, m, e = r["all"]["raw"], r["all"]["mit"], r["all"]["exact_model"]
        rows.append({"label": lab, "n": r["n"], "protocol": r["protocol"], "duration_us": round(r["duration_us"], 3),
                     **{f"raw_{k}": round(a[k], 5) for k in KEYS}, "raw_F_pop_se": round(a["F_pop_se"], 5),
                     **{f"mit_{k}": round(m[k], 5) for k in ("F_TG", "F_pop", "x_all")},
                     "exact_model_F_TG": round(e["F_TG"], 5), "exact_model_x_all": e["x_all"],
                     "F_state_model": round(r["all"]["true_state"]["F_state"], 5),
                     **{f"loss_{k}": round(v, 5) for k, v in dec[lab].items() if k.startswith("loss_")}})
    write_csv(out / "predictions.csv", rows)
    write_csv(out / "dry_run.csv", dry)
    ext_rows = [{"variant": v, "n": int(n), "protocol": p, **{k: d[p][k] for k in ("F_TG", "zz_mean", "x_all", "log_x_all", "duration_us")}}
                for v in ext for n, d in ext[v].items() if n.isdigit() for p in PROTOCOLS]
    write_csv(out / "extrapolation.csv", ext_rows)
    if reh_cmp:
        write_csv(out / "rehearsal_vs_model.csv", [{"label": k, **v} for k, v in reh_cmp.items() if "protocol" in v])

    wall = time.perf_counter() - T0
    result = {"seed": args.seed, "backend": be.name, "qcore_version": qcore.__version__,
              "timestamp": datetime.now(timezone.utc).isoformat(),
              "config": {"quick": args.quick, "stim_shots": shots, "t_ff_us": args.t_ff_us, "job": info["config"],
                         "sizes_predicted": sizes, "ablation_sizes": abl_sizes, "extrapolation_sizes": ext_sizes,
                         "rehearsal_record": str(reh_path) if reh_path else None},
              "metrics": {"wall_s": round(wall, 1), "path": {k: v for k, v in info.items() if k not in ("config", "plans")},
                          "plans": info["plans"], "dry_run": dry, "qpu_seconds_estimate": qpu,
                          "exact": exact, "predictions": pred, "decomposition": dec, "ablations": abl,
                          "extrapolation": ext, "rehearsal_vs_model": reh_cmp, "rehearsal_full_n8": full8,
                          "figures": files}}
    (out / "results.json").write_text(json.dumps(result, indent=1, default=float))
    log(f"[{NAME}] wrote {out / 'results.json'} ({wall:.0f} s)")
    return result


if __name__ == "__main__":
    main()
