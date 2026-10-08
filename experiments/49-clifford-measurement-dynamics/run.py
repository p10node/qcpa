"""Experiment 49, laptop side: Clifford measurement-induced dynamics as a device test. See README.

Sections
  A  the hardware circuits: clifford_mipt.hw.build on the --backend twin (default fake:fez) — chain choice, circuits,
     transpilation exactly as qcore.hwjob does it (dry-run table, cost factors, QPU-second estimate; also for --full).
  B  context (noiseless Stim): half-chain entropy and deterministic final-bit fraction of the device family vs (p, T)
     at n = 20 / 40; the steady-state transition of this gate set on periodic chains (S_half, I3, crossing p_c);
     Stim cost of the referee (affine compile, per-shot tableau replay, vectorised replay).
  C  predictions for every hardware circuit from the calibration model (per-class detector error models, analytic),
     under four hypotheses (readout only / gates + readout / full model / measurement layers ×2) — how far apart the
     hypotheses are in units of the 4 000-shot error bar.
  D  rehearsal: the ISA circuits sampled by the Stim local sampler (the same one the hardware script installs on
     fake backends) for several sampler seeds, analysed by the hardware script's analyse(); ideal-sampler and
     uniform-sampler controls; fit-recovery runs with injected noise scales (can the job answer its question?).
  E  figures, csv, results.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=DeprecationWarning)

from clifford_mipt import hw  # noqa: E402
from clifford_mipt.analysis import Z95, DemTerms, analyse_circuits, circuit_metrics, records_from_counts  # noqa: E402
from clifford_mipt.context import device_context, transition_sweep  # noqa: E402
from clifford_mipt.device import T_EXTRA  # noqa: E402
from clifford_mipt.noise import StimLocalSampler, StimModel, pub_from_joint, seed_for  # noqa: E402
from clifford_mipt.replay import evaluate, replay_tableau  # noqa: E402

HYPOTHESES = {"readout_only": (0.0, 0.0, 1.0), "gates_readout": (1.0, 0.0, 1.0), "full": (1.0, 1.0, 1.0),
              "meas_x2": (1.0, 2.0, 1.0)}


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", default="fake:fez", help="device twin for the chain + calibration")
    p.add_argument("--seed", type=int, default=0, help="sampler / bootstrap seed")
    p.add_argument("--circuit-seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="n = 20, T ≤ 8, 1 000 shots, small context sweep (< 2 min)")
    p.add_argument("--out", default="results")
    p.add_argument("--shots", type=int, default=None, help="rehearsal shots per circuit (default 4000; quick 1000)")
    p.add_argument("--sampler-seeds", type=int, default=None, help="rehearsal repeats (default 5; quick 1)")
    p.add_argument("--n-boot", type=int, default=None, help="fit bootstrap replicas (default 200; quick 30)")
    p.add_argument("--context-reals", type=int, default=None, help="realisations per context point (default 40 / 24; quick 10 / 6)")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
    return p.parse_args()


def hw_args(a, backend, full=False, quick=False) -> SimpleNamespace:
    return SimpleNamespace(hw_backend=backend, hw_fake=True, n=[20] if quick else None, p=None,
                           T=[4, 8] if quick else None, reals=None, full=full, circuit_seed=a.circuit_seed, chain=None,
                           path_expansions=20_000, t_extra_us=T_EXTRA * 1e6, cost_per_meas_layer=0.3,
                           n_boot=a.n_boot, seed=a.seed, job=None, out="results/hardware")


def build_and_transpile(ns, backend, seed):
    from qcore.hwjob import estimate_qpu_seconds, transpile_items
    items = hw.build(ns)
    t0 = time.perf_counter()
    transpile_items(items, backend, 3, seed)
    rows = [{"label": it.label, "n": it.meta["n"], "p": it.meta["p"], "T": it.meta["T"], "real": it.meta["real"],
             "n_2q": it.n_2q, "n_2q_logical": it.meta["n_2q_logical"], "depth_2q": it.depth_2q, "swaps": it.swaps,
             "qubits": len(it.physical_qubits), "mid_measurements": it.meta["n_mid"],
             "meas_layers": it.meta["n_meas_layers"], "cost_factor": it.meta["cost_factor"],
             "duration_us": round(it.duration_s * 1e6, 1) if it.duration_s else None,
             **{k: it.exact[k] for k in ("S_half", "det_fraction", "n_det_final", "n_det_mid", "record_entropy_bits")}}
            for it in items]
    return items, rows, {"transpile_s": round(time.perf_counter() - t0, 2), "circuits": len(items),
                         "qpu_s_4000_shots": round(estimate_qpu_seconds(items, 4000), 1),
                         "cost_factor_sum": round(sum(it.cost_factor for it in items), 2)}


def rehearse(items, backend, cal, shots, seed, n_boot, t_extra, mode="model", scales=None):
    """Sample every ISA circuit (mode 'model' = the local sampler; 'ideal' = noiseless; 'uniform' = fair coins;
    'scaled' = the model with injected scales) and analyse like the hardware script."""
    from qcore.hwjob import item_counts_from_pub
    sam = StimLocalSampler(backend, shots, seed=seed, cal=cal, verbose=False)
    rng = np.random.default_rng([seed, 77])
    circs = []
    for it in items:
        if mode == "model":
            pub = sam.run_circuit(it.isa, shots)
        else:
            if mode == "ideal":
                J = StimModel(it.isa, None).sample_joint(shots, seed_for(it.label, seed))
            elif mode == "uniform":
                J = rng.integers(0, 2, size=(shots, it._spec.M)).astype(np.uint8)
            else:
                m = StimModel(it.isa, cal, scales=dict(zip(("gate", "idle", "readout"), scales)), readout="asym",
                              t_extra=t_extra)
                J = m.sample_joint(shots, seed_for(it.label, seed + 991))
            pub = pub_from_joint(J, it.isa)
        item_counts_from_pub(it, pub)
        circs.append({"label": it.label, "spec": it._spec, "aff": it._aff, "isa": it.isa, "phys": it.meta["chain"],
                      "counts": it.joint if it.joint is not None else it.counts})
    if mode in ("ideal", "uniform"):
        rows = []
        for c in circs:
            B, w = records_from_counts(c["counts"], c["spec"].M)
            rows.append({"label": c["label"], **circuit_metrics(c["spec"], c["aff"], B, w)})
        return {"per_circuit": rows}
    return analyse_circuits(circs, cal, t_extra, n_boot=n_boot, seed=seed)


def hypothesis_predictions(items, cal, t_extra) -> list[dict]:
    rows = []
    for it in items:
        t = DemTerms(it.isa, cal, it._aff, t_extra)
        row = {"label": it.label, "n": it.meta["n"], "p": it.meta["p"], "T": it.meta["T"], "n_det_final": int(it._aff.det_final.sum()),
               "n_det_mid": t.n_mid_det}
        for h, lam in HYPOTHESES.items():
            if t.D:
                P = t.flip_prob(np.array(lam))
                row[f"acc_{h}"] = float(1 - P[t.n_mid_det:].mean()) if t.D > t.n_mid_det else None
                row[f"inc_{h}"] = float(P[: t.n_mid_det].mean()) if t.n_mid_det else None
            else:
                row[f"acc_{h}"] = row[f"inc_{h}"] = None
        rows.append(row)
    it._dem_terms = None
    return rows


def stim_costs(items, shots, seed) -> dict:
    """Wall-clock of the referee on the biggest circuit: affine compile, per-shot tableau replay, vectorised replay."""
    from clifford_mipt.model import to_stim
    from clifford_mipt.replay import _sim_layers, compile_affine
    it = max(items, key=lambda x: x._spec.M)
    s = it._spec
    t0 = time.perf_counter()
    aff = compile_affine(s)
    t_comp = time.perf_counter() - t0
    rec = to_stim(s).compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    t0 = time.perf_counter()
    k = min(200, shots)
    layers = _sim_layers(s)
    for r in rec[:k]:
        replay_tableau(s, r, layers)
    t_tab = (time.perf_counter() - t0) / k
    t0 = time.perf_counter()
    evaluate(aff, rec)
    t_vec = time.perf_counter() - t0
    return {"circuit": it.label, "M": s.M, "compile_affine_s": round(t_comp, 4), "tableau_replay_ms_per_shot": round(t_tab * 1e3, 3),
            "tableau_replay_all_shots_s_extrapolated": round(t_tab * shots, 2), "vectorised_replay_all_shots_s": round(t_vec, 4),
            "shots": shots}


def main():
    a = parse()
    if a.replot:
        out = ROOT / a.out
        figures(out, json.loads((out / "results.json").read_text()), device_record(out))
        return
    q = a.quick
    a.shots = a.shots or (1000 if q else 4000)
    a.sampler_seeds = a.sampler_seeds or (1 if q else 5)
    a.n_boot = a.n_boot or (30 if q else 200)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.perf_counter()
    from qcore import __version__ as qv
    from qcore.hwjob import get_backend
    be = get_backend(a.backend)
    t_extra = T_EXTRA
    timings = {}

    # ---------------------------------------------------------------- A  hardware circuits + dry run
    ns = hw_args(a, be, quick=q)
    items, dry_rows, dry = build_and_transpile(ns, be, a.seed)
    cal = ns.mipt_cal
    print(f"[A] {dry['circuits']} circuits on {a.backend}, chain {ns.mipt['chain']['chain'][:6]}… "
          f"estimate {dry['qpu_s_4000_shots']} QPU s at 4 000 shots (Σ cost factor {dry['cost_factor_sum']})")
    for r in dry_rows:
        print(f"    {r['label']:18s} 2q {r['n_2q']:4d} depth {r['depth_2q']:3d} swaps {r['swaps']} q {r['qubits']:3d} "
              f"mid {r['mid_measurements']:4d} layers {r['meas_layers']:2d} ×{r['cost_factor']:<4} S_half {r['S_half']:2d} "
              f"det {r['det_fraction']:.2f} n_det {r['n_det_final']:2d}/{r['n_det_mid']:2d}")
    full_est = None
    if not q:
        nsf = hw_args(a, be, full=True)
        _, frows, fdry = build_and_transpile(nsf, be, a.seed)
        full_est = {**fdry, "swaps_max": max((r["swaps"] or 0) for r in frows)}
        print(f"[A] --full plan: {fdry['circuits']} circuits ≈ {fdry['qpu_s_4000_shots']} QPU s")
    timings["A_s"] = round(time.perf_counter() - T0, 1)

    # ---------------------------------------------------------------- B  context
    t0 = time.perf_counter()
    ps_dev = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    dev_ctx = device_context([20] if q else [20, 40], ps_dev, [4, 8] if q else [4, 8, 16], reals=a.context_reals or (10 if q else 40),
                             seed=a.circuit_seed + 100)
    ps_tr = [0.0, 0.04, 0.08, 0.12, 0.16, 0.24] if q else [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30]
    reals_tr = a.context_reals or (6 if q else {16: 24, 32: 24, 64: 24, 128: 12})
    trans = transition_sweep([16, 32] if q else [16, 32, 64, 128], ps_tr, reals=reals_tr, t_factor=2, seed=a.circuit_seed)
    costs = stim_costs(items, a.shots, a.seed)
    timings["B_s"] = round(time.perf_counter() - t0, 1)
    print(f"[B] transition (periodic chain, T = 2n): I3 crossings {trans['crossings']} ({trans['wall_s']} s)")
    for r in trans["rows"]:
        print(f"    n {r['n']:3d} p {r['p']:.2f}: S_half {r['S_half_mean']:6.2f} ± {r['S_half_se']:.2f}  I3 {r['I3_mean']:6.2f} ± {r['I3_se']:.2f}")
    print(f"[B] Stim referee cost: {costs}")

    # ---------------------------------------------------------------- C  hypotheses (analytic DEM)
    t0 = time.perf_counter()
    hyp = hypothesis_predictions(items, cal, t_extra)
    timings["C_s"] = round(time.perf_counter() - t0, 1)
    print("[C] predicted deterministic-bit accuracy / mid inconsistency under: " + ", ".join(HYPOTHESES))
    for r in hyp:
        if r["acc_full"] is not None or r["inc_full"] is not None:
            print(f"    {r['label']:18s} acc " + " ".join(f"{(r['acc_' + h] or float('nan')):.4f}" for h in HYPOTHESES)
                  + "   inc " + " ".join(f"{(r['inc_' + h] if r['inc_' + h] is not None else float('nan')):.4f}" for h in HYPOTHESES))

    # ---------------------------------------------------------------- D  rehearsal + controls + fit recovery
    t0 = time.perf_counter()
    reh = []
    for k in range(a.sampler_seeds):
        m = rehearse(items, be, cal, a.shots, a.seed + k, a.n_boot if k == 0 else max(20, a.n_boot // 5), t_extra)
        reh.append(m)
        f = m.get("fit", {})
        print(f"[D] rehearsal seed {a.seed + k}: λ = {({c: round(v, 3) for c, v in f.get('lambda', {}).items()})} "
              f"ratio meas/gate {f.get('implied', {}).get('ratio_meas_over_gate')}")
    primary = reh[0]
    hw.print_summary(primary)
    ideal = rehearse(items, be, cal, a.shots, a.seed, 0, t_extra, mode="ideal")
    unif = rehearse(items, be, cal, a.shots, a.seed, 0, t_extra, mode="uniform")
    recover = {}
    n_rec = 1 if q else 5
    for name, sc in ({"meas_x2": (1.0, 2.0, 1.0)} if q else {"meas_x2": (1.0, 2.0, 1.0), "gate_x2": (2.0, 1.0, 1.0),
                                                              "meas_free": (1.0, 0.0, 1.0)}).items():
        runs = []
        for k in range(n_rec):
            m = rehearse(items, be, cal, a.shots, a.seed + 500 + k, max(20, a.n_boot // 4), t_extra, mode="scaled", scales=sc)
            runs.append({"seed": a.seed + 500 + k, "fit": m["fit"]["lambda"], "ci95": m["fit"]["lambda_ci95"],
                         "ratio_meas_over_gate": m["fit"]["implied"]["ratio_meas_over_gate"],
                         "ratio_ci95": m["fit"]["implied_ci95"].get("ratio_meas_over_gate")})
        true = dict(zip(("gate", "idle", "readout"), sc))
        summ = {}
        for c in ("gate", "idle", "readout"):
            v = np.array([r["fit"][c] for r in runs])
            cover = sum(1 for r in runs if c in r["ci95"] and r["ci95"][c][0] <= true[c] <= r["ci95"][c][1])
            summ[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                       "ci_covers_truth": f"{cover}/{len(runs)}"}
        recover[name] = {"true": true, "summary": summ, "runs": runs}
        print(f"[D] fit recovery {name}: true {sc} → " + ", ".join(
            f"λ_{c} {summ[c]['mean']:.3f}" + (f" ± {summ[c]['sd']:.3f}" if summ[c]['sd'] else "") + f" (CI covers {summ[c]['ci_covers_truth']})"
            for c in summ))
    timings["D_s"] = round(time.perf_counter() - t0, 1)

    # seed spread of the rehearsal headline numbers
    spread = {}
    for key in ("gate", "idle", "readout"):
        v = [m["fit"]["lambda"][key] for m in reh if m.get("fit")]
        spread[f"lambda_{key}"] = {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
    acc = {r["label"]: [] for r in primary["per_circuit"]}
    for m in reh:
        for r in m["per_circuit"]:
            acc[r["label"]].append(r["det_final"]["accuracy"] if r["det_final"] else None)

    # ---------------------------------------------------------------- E  outputs
    pred_rows = []
    for r, h in zip(primary["per_circuit"], hyp):
        d, mi = r["det_final"], r["mid_inconsistent"]
        pred_rows.append({"label": r["label"], "n": r["n"], "p": r["p"], "T": r["T"], "n_det_final": r["n_det_final"],
                          "n_det_mid": r["n_det_mid"],
                          "rehearsal_det_acc": d["accuracy"] if d else None, "rehearsal_det_acc_shot_se": d["shot_se"] if d else None,
                          "rehearsal_det_acc_wilson_lo": 1 - d["hi"] if d else None, "rehearsal_det_acc_wilson_hi": 1 - d["lo"] if d else None,
                          "rehearsal_mid_inc": mi["rate"] if mi else None,
                          "rehearsal_p_consistent": r["p_record_consistent"], "uniform_p_consistent": r["p_record_consistent_uniform"],
                          **{k: v for k, v in h.items() if k.startswith(("acc_", "inc_"))},
                          "rehearsal_det_acc_seeds": acc[r["label"]]})
    _csv(out / "predictions.csv", pred_rows)
    _csv(out / "dry_run.csv", dry_rows)
    _csv(out / "transition.csv", trans["rows"])
    _csv(out / "device_context.csv", dev_ctx["rows"])
    wall = round(time.perf_counter() - T0, 1)
    results = {"seed": a.seed, "backend": f"stim+{a.backend} (calibration twin)", "qcore_version": qv,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "config": {"quick": q, "shots": a.shots, "sampler_seeds": a.sampler_seeds, "n_boot": a.n_boot,
                          "circuit_seed": a.circuit_seed, "plan": ns.mipt["plan"], "t_extra_us": t_extra * 1e6,
                          "python": platform.python_version(), "hypotheses": HYPOTHESES},
               "metrics": {"chain": ns.mipt["chain"], "chain_calibration": ns.mipt["chain_calibration"],
                           "dry_run": {**dry, "rows": dry_rows}, "full_plan_estimate": full_est,
                           "context_device_family": dev_ctx, "transition": trans, "stim_cost": costs,
                           "hypotheses": hyp, "rehearsal": primary,
                           "rehearsal_seed_spread": {"det_acc_by_circuit": acc, **spread},
                           "controls": {"ideal_sampler": _ctrl(ideal), "uniform_sampler": _ctrl(unif)},
                           "fit_recovery": recover, "timings_s": {**timings, "total": wall}}}
    (out / "results.json").write_text(json.dumps(results, indent=1, default=_json))
    if not a.no_figures:
        figures(out, results, device_record(out))
    print(f"[E] wrote {out}/results.json, predictions.csv, dry_run.csv, transition.csv, device_context.csv; wall {wall} s")


def _ctrl(m) -> list[dict]:
    return [{"label": r["label"], "det_acc": r["det_final"]["accuracy"] if r["det_final"] else None,
             "mid_inc": r["mid_inconsistent"]["rate"] if r["mid_inconsistent"] else None,
             "p_consistent": r["p_record_consistent"], "p_consistent_uniform": r["p_record_consistent_uniform"],
             "chi2_per_dof": (r["uniformity"]["chi2"] / r["uniformity"]["dof"]) if r["uniformity"]["dof"] else None}
            for r in m["per_circuit"]]


def _json(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def device_record(out: Path) -> dict | None:
    """The latest collected device record in <out>/hardware (exp49-clifford-mipt_ibm_<backend>_<job>.json; pending and
    dry-run records excluded), plus its offline re-analysis (reanalysis_<job>.json) when present."""
    recs = sorted((out / "hardware").glob("exp49-clifford-mipt_ibm_*.json"), key=lambda f: f.stat().st_mtime)
    if not recs:
        return None
    rec = json.loads(recs[-1].read_text())
    if not rec.get("metrics"):
        return None
    re_ = out / "hardware" / f"reanalysis_{rec['job_id']}.json"
    return {"backend": rec["backend"], "job_id": rec["job_id"], "metrics": rec["metrics"],
            "reanalysis": json.loads(re_.read_text()) if re_.exists() else None}


def figures(out: Path, res: dict, device: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = res["metrics"]
    cols = ["#1b6ca8", "#d1495b", "#2e933c", "#edae49", "#7768ae", "#444444"]
    # ---- context: entropy vs p
    tr = M["transition"]["rows"]
    ns = sorted({r["n"] for r in tr})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, n in enumerate(ns):
        rr = [r for r in tr if r["n"] == n]
        ax[0].errorbar([r["p"] for r in rr], [r["S_half_mean"] / n for r in rr], [r["S_half_se"] / n for r in rr],
                       marker="o", ms=3, color=cols[i % 6], label=f"n = {n} (periodic, T = 2n)")
        ax[1].errorbar([r["p"] for r in rr], [r["I3_mean"] for r in rr], [r["I3_se"] for r in rr], marker="o", ms=3,
                       color=cols[i % 6], label=f"n = {n}")
    pcs = [c["p_c"] for c in M["transition"]["crossings"] if c["p_c"] is not None]
    for axx in ax[:2]:
        axx.axvline(0.16, ls=":", c="grey", lw=1)
        if pcs:
            axx.axvspan(min(pcs), max(pcs), color="grey", alpha=0.15)
        axx.set_xlabel("measurement probability p")
    ax[0].set_ylabel("S(n/2) / n  [bits per qubit]")
    ax[0].set_title("steady-state half-chain entropy")
    ax[0].legend(fontsize=7)
    ax[1].set_ylabel("I3 (quarters)")
    ax[1].set_title("tripartite information; dotted: p_c = 0.16 (2q-Clifford bricks)")
    dc = M["context_device_family"]["rows"]
    for i, n in enumerate(sorted({r["n"] for r in dc})):
        for j, T in enumerate(sorted({r["T"] for r in dc})):
            rr = [r for r in dc if r["n"] == n and r["T"] == T]
            ax[2].plot([r["p"] for r in rr], [r["S_half_mean"] for r in rr], marker="o" if i == 0 else "s", ms=3,
                       color=cols[j % 6], ls="-" if i == 0 else "--", label=f"n = {n}, T = {T}")
    ax[2].set_xlabel("measurement probability p")
    ax[2].set_ylabel("S(n/2)  [bits]")
    ax[2].set_title("device circuits (open chain, from |0…0⟩)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "context_entropy_vs_p.png", dpi=130)
    plt.close(fig)
    # ---- predictions vs rehearsal
    rows = [r for r in M["rehearsal"]["per_circuit"] if r["det_final"]]
    hyp = {h["label"]: h for h in M["hypotheses"]}
    pcol = {p: cols[k % 6] for k, p in enumerate(sorted({b["p"] for b in M["rehearsal"]["per_circuit"] if b["p"] > 0}))}
    if device is not None:
        fig, axs = plt.subplots(2, 3, figsize=(16, 8.8))
        ax = axs[0]
    else:
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for i, n in enumerate(sorted({r["n"] for r in rows})):
        for j, p in enumerate(sorted({r["p"] for r in rows if r["p"] > 0})):
            rr = sorted([r for r in rows if r["n"] == n and r["p"] == p], key=lambda r: r["T"])
            if not rr:
                continue
            c = cols[(2 * i + j + 2) % 6]
            Ts = [r["T"] for r in rr]
            ax[0].errorbar(Ts, [1 - r["det_final"]["accuracy"] for r in rr], [r["det_final"]["shot_se"] for r in rr],
                           marker="o" if n == 20 else "s", ls="none", color=c, label=f"rehearsal n={n} p={p}")
            for h, ls in (("full", "-"), ("gates_readout", "--"), ("readout_only", ":")):
                ax[0].plot(Ts, [1 - hyp[r["label"]][f"acc_{h}"] for r in rr], ls=ls, color=c, lw=1)
    ax[0].set_xlabel("depth T (layers)")
    ax[0].set_ylabel("deterministic final-bit error")
    ax[0].set_title("per circuit; lines: model full / gates+readout / readout only", fontsize=9)
    ax[0].legend(fontsize=7)
    for j, (p, a_) in enumerate(sorted(M["rehearsal"]["age_decay"].items())):
        if float(p) == 0:
            continue
        lo = [a_["rate"][k] - a_["wilson"][k][0] for k in range(len(a_["ages"]))]
        hi = [a_["wilson"][k][1] - a_["rate"][k] for k in range(len(a_["ages"]))]
        c = pcol.get(float(p), "k")
        ax[1].errorbar(a_["ages"], a_["rate"], [lo, hi], marker="o", ls="none", color=c, label=f"rehearsal p = {p}")
        ax[1].plot(a_["ages"], a_["model_rate"], "-", color=c, lw=1, label=f"model p = {p}")
    ax[1].set_xlabel("age of the bit (layers back to the oldest outcome it depends on)")
    ax[1].set_ylabel("deterministic final-bit error")
    ax[1].set_title("pooled over n and T (Wilson 95 %)", fontsize=9)
    ax[1].legend(fontsize=7)
    bl = M["rehearsal"]["by_p_layer"]
    for j, p in enumerate(sorted({b["p"] for b in bl})):
        bb = [b for b in bl if b["p"] == p]
        ax[2].errorbar([b["layer"] for b in bb], [b["rate"] for b in bb],
                       [[b["rate"] - b["lo"] for b in bb], [b["hi"] - b["rate"] for b in bb]], marker="o", ms=3, ls="none",
                       color=pcol.get(p, "k"), label=f"rehearsal p = {p}")
        ax[2].plot([b["layer"] for b in bb], [b["model_rate"] for b in bb], "-", color=pcol.get(p, "k"), lw=1, label=f"model p = {p}")
    ax[2].set_xlabel("layer index t")
    ax[2].set_ylabel("inconsistent mid-circuit outcomes")
    ax[2].set_title("forbidden recorded outcomes per layer, pooled over n and T", fontsize=9)
    ax[2].legend(fontsize=7)
    if device is not None:
        for axx in ax:
            axx.set_title("fake:fez rehearsal —\n" + axx.get_title(), fontsize=9)
        _device_panels(axs[1], device, cols)
    fig.tight_layout()
    fig.savefig(out / "predictions_rehearsal.png", dpi=130)
    plt.close(fig)


def _device_panels(ax, device: dict, cols) -> None:
    """Bottom row of predictions_rehearsal.png: the device record against its calibration model (solid: the record's
    model = calibration at collection; dashed: calibration at submission, from the offline re-analysis)."""
    M = device["metrics"]
    sub = (device.get("reanalysis") or {}).get("submit_calibration_metrics")
    subm = {r["label"]: (r.get("model") or {}) for r in sub["per_circuit"]} if sub else {}
    tag = f"{device['backend']} {device['job_id']}"
    rows = [r for r in M["per_circuit"] if r["det_final"] and r["p"] > 0]
    for i, n in enumerate(sorted({r["n"] for r in rows})):
        for j, p in enumerate(sorted({r["p"] for r in rows})):
            rr = sorted([r for r in rows if r["n"] == n and r["p"] == p], key=lambda r: r["T"])
            if not rr:
                continue
            c = cols[(2 * i + j + 2) % 6]
            Ts = [r["T"] for r in rr]
            ax[0].errorbar(Ts, [1 - r["det_final"]["accuracy"] for r in rr], [Z95 * r["det_final"]["shot_se"] for r in rr],
                           marker="o" if n == 20 else "s", ls="none", color=c, label=f"device n={n} p={p}")
            ax[0].plot(Ts, [1 - r["model"]["det_final_accuracy"] for r in rr], "-", color=c, lw=1)
            if subm:
                ax[0].plot(Ts, [1 - subm[r["label"]]["det_final_accuracy"] for r in rr], "--", color=c, lw=1)
    ax[0].set_xlabel("depth T (layers)")
    ax[0].set_ylabel("deterministic final-bit error")
    ax[0].set_title(f"{tag}: per circuit (± 1.96 shot SE); lines: calibration model\n(solid: at collection, dashed: at submission)", fontsize=9)
    ax[0].legend(fontsize=7)
    pc = {0.1: cols[0], 0.3: cols[1]}                     # as the rehearsal row
    for p, a_ in sorted(M["age_decay"].items()):
        if float(p) == 0:
            continue
        c = pc.get(float(p), "k")
        lo = [a_["rate"][k] - a_["wilson"][k][0] for k in range(len(a_["ages"]))]
        hi = [a_["wilson"][k][1] - a_["rate"][k] for k in range(len(a_["ages"]))]
        f = a_.get("fit") or {}
        ax[1].errorbar(a_["ages"], a_["rate"], [lo, hi], marker="o", ls="none", color=c,
                       label=f"device p = {p}" + (f" (fit {f['err_per_layer']:.4f} / layer)" if f else ""))
        mf = a_.get("model_fit") or {}
        ax[1].plot(a_["ages"], a_["model_rate"], "-", color=c, lw=1,
                   label=f"model p = {p}" + (f" ({mf['err_per_layer']:.4f} / layer)" if mf else ""))
    ax[1].set_xlabel("age of the bit (layers back to the oldest outcome it depends on)")
    ax[1].set_ylabel("deterministic final-bit error")
    ax[1].set_title(f"{tag}: age curve pooled over n and T\n(Wilson 95 %; lines: model at collection)", fontsize=9)
    ax[1].legend(fontsize=7)
    for p in sorted({b["p"] for b in M["by_p_layer"]}):
        bb = [b for b in M["by_p_layer"] if b["p"] == p]
        c = pc.get(p, "k")
        ax[2].errorbar([b["layer"] for b in bb], [b["rate"] for b in bb],
                       [[b["rate"] - b["lo"] for b in bb], [b["hi"] - b["rate"] for b in bb]], marker="o", ms=3, ls="none",
                       color=c, label=f"device p = {p}")
        ax[2].plot([b["layer"] for b in bb], [b["model_rate"] for b in bb], "-", color=c, lw=1, label=f"model p = {p}")
    ax[2].set_xlabel("layer index t")
    ax[2].set_ylabel("inconsistent mid-circuit outcomes")
    ax[2].set_title(f"{tag}: forbidden outcomes per layer\n(Wilson 95 %; lines: model at collection)", fontsize=9)
    ax[2].legend(fontsize=7)


if __name__ == "__main__":
    main()
