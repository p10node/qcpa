"""Experiment 47 on IBM hardware: QAOA on the device's own heavy-hex graph, fractional RZZ vs CZ-decomposed.

Circuits (heavyhex_qaoa.hw.make_plan, identical to run.py's): the ±J spin glass H = Σ J_ij Z_i Z_j on the n-qubit
BFS ball of the device's coupling graph (outlier qubits / couplers dropped and recorded), n ∈ {20, 50, 100}, depth
p ∈ {1, 2} with light-cone-optimal angles, plus a 3 × 3 (γ, β) grid around the p = 1 optimum at n = 50 and one
circuit with experiment 01's transferred 3-regular angles: 15 circuits × 4 000 shots ≈ 21 QPU s per compilation.
The SAME logical circuits are submitted twice, as two jobs:
    (no flag)      each RZZ(θ) → 2 CZ + single-qubit gates          → results/hardware/cz/
    --fractional   each RZZ(θ) → one RZZ pulse, |θ| ≤ π/2 (folded)   → results/hardware/fractional/
Every circuit is pinned to the same physical qubits in both compilations (logical qubit i → selection.phys[i]); the
selection is computed from the backend's calibration at build time, or reused from an earlier record with
--qubits-from (recommended for the second job, so both jobs use identical qubits and instances) and automatically
from the pending record when --job is given. The harness refuses SWAPs (the graph is a sub-graph of the device).

Analysis (classical, any n): exact ⟨H⟩ of every circuit by light cones (p ≤ 3), the ILP ground energy, the device's
⟨H⟩ ± SE, retention ⟨H⟩_dev/⟨H⟩_exact, ratio ⟨H⟩/E_ground, best sample, P(ground) (Wilson), the same after a 1+2-flip
local search from every shot, a uniform sampler at the same shot count, the noise-model prediction of the backend's
calibration by light-cone density matrices, the readout-corrected retention and the implied error per two-qubit gate.
If the other compilation's record exists, the fractional-vs-CZ comparison (η = ΔE_frac/ΔE_cz) is added.

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                       # dry run (CZ)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --fractional          # dry run (fractional)
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit [--fractional]   # local noisy rehearsal
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --fractional --submit --no-wait
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait --qubits-from results/hardware/fractional/exp47-heavyhex-qaoa_pending_<JOB>.json
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez [--fractional] --job <JOB>   # read-only analysis
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qcore.hwjob import run_cli                                   # noqa: E402
from heavyhex_qaoa import graphs as Gm                            # noqa: E402
from heavyhex_qaoa import hw                                      # noqa: E402

NAME = "exp47-heavyhex-qaoa"
_STATE: dict = {}


def extra(ap):
    ap.add_argument("--full", action="store_true", help="n ∈ {20, 50, 100, all} × p ∈ {1, 2} × 3 instances (±J seeds "
                    "0, 1 and weighted seed 0) + p = 3 at n = 50 + grid + 2 transfer circuits: 37 circuits ≈ 52 QPU s")
    ap.add_argument("--n", type=int, nargs="+", default=None, help="sizes (0 = every usable qubit); default 20 50 100")
    ap.add_argument("--p", type=int, nargs="+", default=None, help="depths; default 1 2")
    ap.add_argument("--instances", nargs="+", default=None, help="family:seed, family ∈ {pmJ, wJ}; default pmJ:0")
    ap.add_argument("--grid-n", type=int, default=None, help="n of the 3 × 3 angle grid (p = 1); 0 = no grid")
    ap.add_argument("--no-transfer", action="store_true", help="drop the experiment-01 transferred-angle circuit")
    ap.add_argument("--qubits-from", default=None, help="record (pending / dry run / finished) whose selections, "
                    "instances and angles are reused, so two jobs run on identical qubits")
    ap.add_argument("--max-2q-error", type=float, default=0.03, help="CZ (and calibrated RZZ) outlier threshold")
    ap.add_argument("--max-readout-error", type=float, default=0.08)
    ap.add_argument("--max-sv-qubits", type=int, default=0, help="local rehearsal: statevector up to this many "
                    "active qubits, matrix_product_state (exact, RCM-ordered) above; default 0 = MPS everywhere "
                    "(n = 20: 0.005 s per noisy shot vs 0.2 s for statevector trajectories)")
    ap.add_argument("--threads", type=int, default=4, help="local rehearsal / prediction: Aer threads")
    ap.add_argument("--no-prediction", action="store_true", help="skip the noise-model prediction")
    ap.add_argument("--p2-cal-shots", type=int, default=2000, help="noisy MPS shots of the n = 20 circuit at each "
                    "depth p ≥ 2, to calibrate that depth's per-gate λ (≈ 1–6 min at p = 2); 0 = reuse the p = 1 λ")


def config_from_args(args) -> hw.Config:
    cfg = hw.Config.full() if args.full else hw.Config.default()
    if args.n is not None:
        cfg.sizes = list(args.n)
    if args.p is not None:
        cfg.ps = list(args.p)
    if args.instances is not None:
        cfg.instances = [(s.split(":")[0], int(s.split(":")[1])) for s in args.instances]
    if args.grid_n is not None:
        cfg.grid_n = args.grid_n or None
    if args.no_transfer:
        cfg.transfer = []
    cfg.transfer = [(n, p) for n, p in cfg.transfer if n in cfg.sizes or n == cfg.grid_n]
    if cfg.grid_n is not None and cfg.grid_n not in cfg.sizes:
        cfg.grid_n = None
    cfg.p3_sizes = [n for n in cfg.p3_sizes if n in cfg.sizes]
    cfg.max_2q_error, cfg.max_readout_error = args.max_2q_error, args.max_readout_error
    return cfg


def source_record(args) -> dict | None:
    path = args.qubits_from
    if path is None and args.job:
        p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
        path = str(p) if p.exists() else None
    if path is None:
        return None
    print(f"[{NAME}] reusing selections / instances / angles from {path}")
    return json.loads(Path(path).read_text())


def build(args):
    cfg = config_from_args(args)
    src = source_record(args)
    rzz_cal = None
    if src is None and not args.hw_fake and not args.fractional:
        try:                                # a CZ-only backend reports no RZZ errors: read its fractional twin's
            from qcore.hwjob import get_backend
            rzz_cal = Gm.calibration(get_backend(args.hw_backend.name, fractional=True))
        except Exception as e:
            print(f"[{NAME}] fractional twin unavailable ({e!r}); RZZ couplers not screened — prefer --qubits-from")
    plan = hw.make_plan(args.hw_backend, cfg, source=src, rzz_cal=rzz_cal)
    items = hw.items_for(plan, fractional=args.fractional)
    hw.pin_layouts({it.label: it.meta["pinned_layout"] for it in items})
    _STATE.update(plan=plan, cfg=cfg)
    for n, sel in sorted(plan.selections.items()):
        print(f"[{NAME}] n_req {n:3d} → {sel.n} qubits, {len(sel.edges)} edges, centre q{sel.center}, "
              f"median CZ {sel.info.get('cz_error_median')}, readout {sel.info.get('readout_error_median')}")
    print(f"[{NAME}] dropped: readout {plan.good['dropped_readout']}, CZ cover {plan.good['dropped_cz_cover']}, "
          f"RZZ couplers {plan.good['bad_rzz_edges']}, disconnected {plan.good['disconnected']}; "
          f"uncalibrated RZZ filled with CZ errors: {plan.good['rzz_uncalibrated_filled_with_cz']}")
    if args.hw_fake and args.submit:
        cal = Gm.calibration(args.hw_backend)
        hw.install_rehearsal_sampler(args.hw_backend, cal, args.seed, args.max_sv_qubits, args.threads)
        print(f"[{NAME}] local rehearsal: statevector ≤ {args.max_sv_qubits} active qubits, MPS above. Noisy MPS per "
              f"1 000 shots (loaded laptop): n = 20 p = 1 ≈ 5 s, p = 2 ≈ 60–90 s; n = 50 p = 1 ≈ 50 s; n = 50 p = 2 "
              f"> 100 min — rehearse p = 2 only at n = 20 (e.g. --n 20 50 100 --p 1 --grid-n 0)")
    return items


def analyse(items, args) -> dict:
    plan = _STATE.get("plan")
    bad = hw.check_pins(items)
    nm = None
    if not args.no_prediction:
        try:
            from heavyhex_qaoa.noise import noise_model
            nm = noise_model(args.hw_backend, Gm.calibration(args.hw_backend))
        except Exception as e:
            print(f"[{NAME}] noise model unavailable: {e!r}")
    lam = {}
    if nm is not None:
        try:
            lam = hw.predict_items(items, nm, threads=args.threads, cal_shots=args.p2_cal_shots, seed=args.seed)
        except Exception as e:
            print(f"[{NAME}] prediction failed: {e!r}")
    rows = []
    for it in items:
        an = hw.analyse_counts(it, shots_seed=args.seed)
        row = {"label": it.label, "base": it.meta["base"], "compilation": it.meta["compilation"], "n": it.meta["n"],
               "p": it.meta["p"], "kind": it.meta["kind"], "family": it.meta["family"], "seed": it.meta["seed"],
               "gammas": it.meta["gammas"], "betas": it.meta["betas"], "exact_energy": it.exact["energy"],
               "ground": it.exact["ground"], "ratio_exact": it.exact["ratio"], "isa": hw.isa_summary(it),
               "physical_qubits": list(it.physical_qubits),
               "device": {k: v for k, v in an.items() if k != "zz"}, "device_zz": an["zz"]}
        pr = getattr(it, "_pred", None)
        if pr is not None and "energy" in pr:
            row["prediction"] = {k: v for k, v in pr.items() if k not in ("zz", "cone_2q", "readout_factor")}
            row["prediction"]["z_device_minus_prediction"] = ((an["energy"] - pr["energy"]) /
                                                              max(1e-12, float(np.hypot(an["energy_se"], pr["energy_se"]))))
            row["readout_corrected"] = hw.retention_corrected(an, pr, it.meta["J"])
        elif pr is not None:
            row["prediction"] = {k: v for k, v in pr.items() if k not in ("cone_2q", "readout_factor")}
        rows.append(row)
    dev_fit = {}
    for key, sub in (("all", items), ("p1", [i for i in items if i.meta["p"] == 1]),
                     ("p2", [i for i in items if i.meta["p"] == 2])):
        pairs = []
        for it, r in zip(items, rows):
            pr = getattr(it, "_pred", None)
            if it in sub and pr is not None and "cone_2q" in pr:
                pairs.append(({"method": "exact (device)", "zz": r["device_zz"], "readout_factor": pr["readout_factor"],
                               "cone_2q": pr["cone_2q"]}, it.exact))
        f = hw.fit_lambda(pairs) if pairs else None
        if f:
            dev_fit[key] = f
    if dev_fit:
        print(f"[{NAME}] device: error per two-qubit gate of the noisy cone λ = "
              + ", ".join(f"{k} {v['lambda']:.5f}" for k, v in dev_fit.items())
              + " (noise model " + ", ".join(f"p{k} {v['lambda']:.5f}" for k, v in lam.items()) + ")")
    print(f"[{NAME}] {'label':32s} {'E_exact':>9s} {'E_dev ± SE':>17s} {'retention':>9s} {'pred':>6s} {'r_dev':>6s} "
          f"{'best/Eg':>7s} {'P(gs)':>6s} {'2q':>5s} {'d2q':>4s}")
    for r in rows:
        d = r["device"]
        pr = r.get("prediction") or {}
        print(f"  {r['label']:32s} {r['exact_energy']:9.3f} {d['energy']:9.3f} ± {d['energy_se']:5.3f} "
              f"{d['retention']:9.3f} {pr.get('retention', float('nan')):6.3f} {d['ratio']:6.3f} {d['ratio_best']:7.3f} "
              f"{d['p_ground']:6.4f} {r['isa']['n_2q']:5d} {r['isa']['depth_2q']:4d}")
    metrics = {"compilation": "frac" if args.fractional else "cz", "n_circuits": len(rows), "lambda_fit": lam,
               "device_lambda_fit": dev_fit,
               "pins_violated": bad, "per_circuit": rows,
               "plan": None if plan is None else {"config": plan.cfg.to_dict(), "good_graph": plan.good,
                                                  "calibration": plan.cal_summary, "exp01_source": plan.exp01["source"],
                                                  "selections": {str(k): v.to_dict() for k, v in plan.selections.items()},
                                                  "ground": {f"{f}{s}_n{n}": {"energy": v["ground"],
                                                                              "time_s": v["ground_time_s"]}
                                                             for (f, s, n), v in plan.instances.items()},
                                                  "timings": plan.timings}}
    other = ROOT / "results" / "hardware" / ("cz" if args.fractional else "fractional")
    be_name = args.hw_backend.name
    cands = sorted(other.glob(f"{NAME}_{be_name}_*.json"), key=lambda p: p.stat().st_mtime) if other.exists() else []
    if cands:
        try:
            rec_other = json.loads(cands[-1].read_text())
            mine = {"metrics": metrics, "backend": be_name, "job_id": None}
            cmp = hw.compare_records(rec_other if args.fractional else mine, mine if args.fractional else rec_other)
            cmp["other_record"] = str(cands[-1].relative_to(ROOT))
            metrics["fractional_vs_cz"] = cmp
            if cmp.get("aggregate"):
                a = cmp["aggregate"]
                print(f"[{NAME}] fractional vs CZ ({cmp['other_record']}): η = ΔE_frac/ΔE_cz = "
                      f"{a['eta_weighted_mean']:.3f} ± {a['eta_weighted_se']:.3f} (weighted, {a['n']} circuits); "
                      f"median {a['eta_median']:.3f}")
        except Exception as e:
            metrics["fractional_vs_cz"] = {"unavailable": repr(e)[:200]}
    return metrics


if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(ROOT / "results" / "hardware" / ("fractional" if "--fractional" in sys.argv else "cz"))]
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="Experiment 47: heavy-hex QAOA, fractional RZZ vs CZ, on IBM hardware (qcore.hwjob)")
