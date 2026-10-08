"""Experiment 43 — whole-chip noise census and drift: the laptop side.

1. builds the daily circuit set on fake:fez exactly as the hardware script does (same code: noise_census.hw.build),
   with Stim's exact target bitstrings, and records its size and the QPU-second estimate;
2. runs the hardware script's dry run on fake:fez (transpile, SWAP check, estimate → <out>/hardware/…_dry_run.json);
3. runs the local rehearsal through the harness (`--submit` on fake backends = the TwinSampler of noise_census.twin)
   on fake:fez, fake:marrakesh, fake:kingston and fake:torino as four "pseudo-days" (200 shots instead of 1 000);
4. the twin's own ⟨Z_b⟩ for the witness (exact expectation per Pauli trajectory) on the census patch and on the three
   patches experiment 38 ran on, against experiment 38's measured values (read-only);
5. aggregates every record in <out>/hardware (fake pseudo-days and any real daily records already collected there)
   with scripts/aggregate.py's code → figures, CSVs, drift summary; writes <out>/results.json.

    uv run python run.py              # full: 4 pseudo-days × 200 shots + twin witness on 4 patches (≈ 15–20 min, loaded laptop)
    uv run python run.py --quick      # 1 pseudo-day (fake:fez) × 100 shots, 2 witness trajectories → results/quick
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "scripts" / "hardware_run_ibm.py"
FAKES = ["fake:fez", "fake:marrakesh", "fake:kingston", "fake:torino"]


def sh(args: list[str], log) -> float:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True)
    log.write(f"$ hardware_run_ibm.py {' '.join(args)}\n{p.stdout}\n{p.stderr}\n")
    log.flush()
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"hardware script failed: {' '.join(args)}")
    for line in p.stdout.splitlines():
        if "census of" in line or "≈" in line and "QPU s" in line and "sampler" in line or "written" in line:
            print("   ", line[:260])
    return time.perf_counter() - t0


def circuit_set_summary(seed: int) -> dict:
    """Build the default daily set on fake:fez in-process (same code path as the hardware script)."""
    from qiskit_ibm_runtime import fake_provider
    from noise_census.circuits import CensusConfig, build_census, make_plan
    be = fake_provider.FakeFez()
    cfg = CensusConfig()
    t0 = time.perf_counter()
    plan = make_plan(be, cfg)
    t1 = time.perf_counter()
    rows = build_census(plan, cfg, with_targets=True)
    t2 = time.perf_counter()
    rows_nt = build_census(plan, cfg, with_targets=False)
    t3 = time.perf_counter()
    fam: dict[str, int] = {}
    for r in rows:
        fam[r["meta"]["family"]] = fam.get(r["meta"]["family"], 0) + 1
    w = plan.get("witness") or {}
    n = len(rows)
    return {"backend": be.name, "n_circuits": n, "per_family": fam, "n_qubits": len(plan["qubits"]),
            "n_edges": len(plan["edges"]), "excluded_edges": plan["excluded_edges"],
            "colour_sizes": [len(c) for c in plan["colours"]], "witness_patch": w.get("phys"),
            "witness_bulk_physical": (w.get("phys") or [None] * 22)[w.get("bulk", 0)] if w else None,
            "witness_exact": w.get("exact"), "patch_candidates": w.get("n_candidates"),
            "qpu_s_per_day_1000_shots": 1.4 * n * 1000 / 4000, "qpu_s_per_day_500_shots": 1.4 * n * 500 / 4000,
            "qpu_s_per_28_days_1000_shots": 28 * 1.4 * n * 1000 / 4000,
            "t_plan_s": t1 - t0, "t_build_with_stim_targets_s": t2 - t1,
            "t_stim_targets_s": (t2 - t1) - (t3 - t2), "mirror_targets_ones_fraction": {
                r["label"]: r["exact"]["target"].count("1") / len(r["exact"]["target"])
                for r in rows if r["meta"]["family"] in ("mirror", "mirror_all")}}


def dry_run_summary(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {"estimated_qpu_s": d["estimated_qpu_s"], "shots": d["shots"], "opt_level": d["opt_level"],
            "calibration": d["calibration"],
            "items": [{"label": it["label"], "n_2q": it["n_2q"], "depth_2q": it["depth_2q"], "swaps": it["swaps"],
                       "qubits_touched": len(set(it["physical_qubits"])), "qubits_measured": len(it["meta"]["measured"]),
                       "duration_us": None if it["duration_s"] is None else it["duration_s"] * 1e6,
                       "ops": it["ops"]} for it in d["items"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="one pseudo-day (fake:fez), 100 shots, 2 witness trajectories")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: results (full) or results/quick (--quick)")
    ap.add_argument("--backend", default="twin", help="kept for the contract; the census runs on the fake twins")
    ap.add_argument("--shots", type=int, default=None, help="rehearsal shots per circuit (default 200, quick 100)")
    ap.add_argument("--fakes", nargs="+", default=None, help=f"pseudo-day backends (default {FAKES})")
    ap.add_argument("--twin-traj", type=int, default=None, help="witness trajectories per pseudo-day (default 8, quick 2)")
    ap.add_argument("--skip-rehearsal", action="store_true", help="only aggregate the records already in <out>/hardware")
    ap.add_argument("--witness-traj", type=int, default=None,
                    help="exact-expectation twin trajectories per witness patch (default 10, quick 0 = skip)")
    args = ap.parse_args()
    out = Path(args.out or ("results/quick" if args.quick else "results"))
    out = out if out.is_absolute() else ROOT / out
    hw = out / "hardware"
    hw.mkdir(parents=True, exist_ok=True)
    shots = args.shots or (100 if args.quick else 200)
    fakes = args.fakes or (["fake:fez"] if args.quick else FAKES)
    traj = args.twin_traj or (2 if args.quick else 8)
    t0 = time.perf_counter()
    timing = {}
    print(f"[exp43] circuit set on fake:fez (Stim targets) …")
    cs = circuit_set_summary(args.seed)
    timing["circuit_set_s"] = time.perf_counter() - t0
    print(f"    {cs['n_circuits']} circuits {cs['per_family']}; {cs['n_qubits']} qubits, {cs['n_edges']} CZ edges in colours "
          f"{cs['colour_sizes']}; Stim targets {cs['t_stim_targets_s']:.2f} s; ≈ {cs['qpu_s_per_day_1000_shots']:.1f} QPU s/day")
    with (out / "rehearsal.log").open("w") as log:
        print("[exp43] dry run on fake:fez …")
        timing["dry_run_s"] = sh(["--backend", "fake:fez", "--out", str(hw), "--seed", str(args.seed)], log)
        dry = dry_run_summary(hw / "exp43-noise-census_dry_run.json")
        timing["rehearsal_s"] = {}
        if not args.skip_rehearsal:
            for k, fb in enumerate(fakes, 1):
                print(f"[exp43] pseudo-day {k}: {fb} twin, {shots} shots …")
                timing["rehearsal_s"][fb] = sh(["--backend", fb, "--submit", "--shots", str(shots), "--tag", f"pseudo-day-{k}",
                                                "--twin-traj", str(traj), "--out", str(hw), "--seed", str(args.seed)], log)
    wtraj = args.witness_traj if args.witness_traj is not None else (0 if args.quick else 10)
    twin_wit = []
    if wtraj > 0:
        from qiskit_ibm_runtime import fake_provider
        from noise_census.twin_witness import exp38_patches, twin_witness
        t1 = time.perf_counter()
        fez = fake_provider.FakeFez()
        jobs = [{"what": "census patch on fake_fez", "backend": fez, "patch": cs["witness_patch"]}]
        for p in exp38_patches():
            be = fez if "fez" in p["backend"] else getattr(fake_provider, "FakeMarrakesh")()
            jobs.append({"what": f"experiment 38 patch of {p['backend']}{' (DD run)' if p['dd'] else ''}", "backend": be,
                         "patch": p["patch"], "device": p})
        for j in jobs:
            print(f"[exp43] twin witness, {j['what']}: {wtraj} exact-expectation trajectories …")
            r = twin_witness(j["backend"], j["patch"], n_traj=wtraj, seed=args.seed)
            cz = j["backend"].target["cz"]
            from noise_census.witness import patch_lattice
            lat = patch_lattice()
            errs = [getattr(cz.get((j["patch"][a], j["patch"][b])), "error", None) for a, b in lat.edges]
            r.update({"what": j["what"], "twin_broken_couplers_on_patch": sum(e is None or e >= 0.5 for e in errs),
                      "twin_cz_error_median_on_patch": float(sorted(e for e in errs if e is not None)[len(errs) // 2])})
            if "device" in j:
                d = j["device"]
                r.update({"device_record": d["record"], "device_z_bulk": d["device_z_bulk"], "device_se": d["device_se"],
                          "device_dd": d["dd"], "twin_minus_device": r["z_bulk"] - d["device_z_bulk"]})
            print(f"    twin ⟨Z_b⟩ = {r['z_bulk']:+.3f} ± {r['se']:.3f} ({r['mean_pauli_errors_per_trajectory']:.1f} Pauli errors/trajectory)"
                  + (f"; device {r['device_z_bulk']:+.3f} ± {r['device_se']:.3f}" if "device" in j else "")
                  + f"; {r['twin_broken_couplers_on_patch']} coupler(s) broken in the twin")
            twin_wit.append(r)
        timing["twin_witness_s"] = time.perf_counter() - t1
    print("[exp43] aggregating every record in", hw)
    from noise_census.aggregate import aggregate
    t1 = time.perf_counter()
    agg = aggregate(hw, out, figures=True)
    timing["aggregate_s"] = time.perf_counter() - t1
    days = {}
    for name in agg["records"]:
        rec = json.loads((hw / name).read_text())
        m = rec["metrics"]
        days[f"{m.get('tag')} ({rec['backend']})"] = {
            "backend": rec["backend"], "fake": rec["fake"], "shots": rec["shots"], "wall_s": rec.get("wall_s"),
            "headline": m["headline"],
            "rb": {k: m["rb"].get(k) for k in ("median_epc", "median_error_per_pulse", "pulses_per_clifford", "vs_calibration", "dispersion_pooled")},
            "mirror": {k: m["mirror"].get(k) for k in ("median_edge_error_per_layer", "median_edge_error_per_layer_calibration",
                                                       "vs_calibration", "median_spectator_error", "median_spectator_excess")},
            "mirror_blocks": [{k: c.get(k) for k in ("label", "D", "D_ci", "R_all_ok", "R_ci", "mean_edge_success", "chip_success")}
                              for c in m["mirror"].get("circuits", [])],
            "mirror_all": {k: v for k, v in m["mirror_all"].items() if k != "circuits"} | {
                "circuits": [{k: c.get(k) for k in ("label", "layers", "mean_qubit_success", "adjusted_success", "adjusted_success_ci",
                                                     "calibration_process_fidelity")} for c in m["mirror_all"].get("circuits", [])]},
            "readout": {"median_e01": m["readout"]["median_e01"], "median_e10": m["readout"]["median_e10"],
                        "vs_calibration": m["readout"]["vs_calibration"],
                        "joint_flips": {k: v for k, v in m["readout"]["joint_flips"].items() if k not in ("neighbour_list",)},
                        "state_dependent": m["readout"]["state_dependent"], "dispersion_pooled": m["readout"]["dispersion_pooled"],
                        "bad_qubits_2x_median": m["readout"]["bad_qubits_2x_median"]},
            "idle": {k: {kk: vv for kk, vv in v.items() if kk in ("vs_calibration", "median_T1_us", "median_T2star_apparent_us",
                                                                  "unresolved_fraction", "non_monotone")}
                     for k, v in m["idle"].items()},
            "witness": m["witness"], "rehearsal_seconds": {k: v.get("seconds") for k, v in (m.get("rehearsal") or {}).get("per_circuit", {}).items()}}
    from noise_census.staleness import earlier_runs, summary
    from noise_census.twin_witness import pool_twin_minus_device
    st_rows = earlier_runs()
    timing["total_s"] = time.perf_counter() - t0
    import qcore
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "seed": args.seed, "backend": "fake twins (TwinSampler)",
               "qcore_version": qcore.__version__, "platform": platform.platform(), "python": platform.python_version(),
               "wall_clock_s": round(timing["total_s"], 1),
               "config": {"quick": args.quick, "rehearsal_shots": shots, "pseudo_days": fakes, "twin_trajectories": traj,
                          "hardware_default_shots": 1000, "census": "noise_census.circuits.CensusConfig() defaults"},
               "metrics": {"circuit_set": cs, "dry_run": dry, "pseudo_days": days,
                           "twin_staleness": {"summary": summary(st_rows), "records": st_rows},
                           "twin_witness": twin_wit,
                           "twin_witness_pooled": pool_twin_minus_device(twin_wit),
                           "aggregate": {k: agg[k] for k in ("series", "drift", "twin_vs_device", "exp38_witness_runs", "figures")},
                           "timing_s": timing}}
    from noise_census.stats import nan_to_none
    (out / "results.json").write_text(json.dumps(nan_to_none(payload), indent=1, default=str))
    print(f"[exp43] wrote {out / 'results.json'} in {timing['total_s']:.0f} s")
    def f(x, spec):
        return "n/a" if x is None else format(x, spec)
    for k, v in days.items():
        h = v["headline"]
        print(f"    {k}: RB EPC {f(h['rb_median_epc'], '.2e')} (×{f(h['rb_epc_over_calibration_median'], '.2f')} cal), "
              f"mirror layer {f(h['mirror_median_edge_error_per_layer'], '.2e')} (×{f(h['mirror_edge_over_calibration_median'], '.2f')} cal), "
              f"readout e01/e10 {f(h['readout_median_e01'], '.3f')}/{f(h['readout_median_e10'], '.3f')}, "
              f"T1 ×{f(h['t1_over_calibration_median'], '.2f')}, T2* ×{f(h['t2star_over_calibration_t2_median'], '.2f')}, "
              f"witness {f(h['witness_z_bulk'], '+.3f')} (exact 0.248)")

if __name__ == "__main__":
    main()
