"""Experiment 46, laptop side: build exactly the circuits the hardware job submits, compute every classical referee
and prediction for them, rehearse them on the fake:fez Pauli twin, and write results/.

    uv run python run.py --quick        # n ∈ {20, 40}, A d ∈ {4, 8}, B d = 4, C (8, 0)/(8, 8), 100 shots  (< 2 min)
    uv run python run.py                # the default hardware job (n ∈ {20, 40, 80}) + twins + classical cost
    uv run python run.py --full         # the --full hardware job (adds the chip-scale region)
    uv run python run.py --hardware results/hardware/exp46-verifiable-rcs_ibm_fez_<JOB>.json
                                        # offline: derived device tables -> results/hardware_analysis.json, figures
                                        # with the device points (no network, no simulation beyond a ≈ 10 s re-check)

Sections of results/results.json["metrics"]:
  job          circuits, transpiled 2q counts / depths / swaps / physical qubits, QPU-second estimate
  chip         device partition (patches, colours, dropped couplers / readout outliers)
  referees     exact targets (A), ideal XEB per patch (B), exact sparse distributions (C), the forward-only Clifford
               control (why C is mirrored), experiment 36's numbers for the X36 anchor
  predictions  digital error model per circuit (calibration), experiment 36's f scaled to each region, Clifford-twin
               stabilizer simulation of every A circuit (any n) under the calibration's Pauli twin
  rehearsal    the job's circuits on the fake:fez Pauli twin through verifiable_rcs.rehearsal (circuits over the time
               budget are skipped and listed) + the full analysis + headline/extrapolation exactly as the device job
  classical    statevector / exact-MPS / tensor-network cost of the same circuits (experiment 36's rates)
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import qcore  # noqa: E402
from qcore import get_backend  # noqa: E402
from qcore.hwjob import Item, estimate_qpu_seconds, get_backend as hw_backend, item_counts_from_pub, transpile_items  # noqa: E402
from verifiable_rcs import jobs as J  # noqa: E402
from verifiable_rcs import layered as L  # noqa: E402
from verifiable_rcs.analysis import analyse_job, exp36_reference, headline  # noqa: E402
from verifiable_rcs.classical import cost_table  # noqa: E402
from verifiable_rcs.device import build_chip, chip_to_json  # noqa: E402
from verifiable_rcs.predict import direct_forward_predictions  # noqa: E402
from verifiable_rcs.rehearsal import LocalPauliSampler  # noqa: E402
from verifiable_rcs.report import print_report  # noqa: E402


def quick_config() -> J.JobConfig:
    return J.JobConfig(sizes=[20, 40], a_depths=[4, 8], b_depths=[4], c_variants=[(8, 0), (8, 8)], anchor_depths=[])


def twin_items(chip, cfg: J.JobConfig) -> list[Item]:
    """Clifford twins of every A circuit (same region, CZ layers, Pauli layer and merged-1q structure), native basis."""
    out = []
    for s in cfg.sizes:
        reg, _ = J.region_of(chip, s)
        tag = J.size_tag(s)
        E = chip.edges_in(reg)
        a_list = [(d, sd) for d in cfg.a_depths for sd in cfg.seeds] + [tuple(x) for x in cfg.a_extra]
        for d, sd in a_list:
            cz = L.cz_layers_for(reg, E, chip.colour, d)
            bw = L.haar_brickwork(reg, cz, d, sd, chip.n_device)
            P = L.random_pauli_layer(reg, sd, d, chip.n_device)
            ops, target = L.clifford_twin_ops(bw, P, sd)
            qc = L.to_qiskit_full(ops, reg, chip.n_device, f"T_{tag}_d{d:02d}_s{sd}", {"exp46_mirror": True})
            it = Item(f"T_{tag}_d{d:02d}_s{sd}", qc, exact={"target": target},
                      meta={"family": "A", "size": tag, "n": len(reg), "depth": d, "seed": sd, "cycles": 2 * d,
                            "cz_per_cycle": bw.n_cz() / d, "cz_per_cycle_full": J.colour_cycle_cz(chip, reg),
                            "qubits": list(reg), "twin_of": f"A_{tag}_d{d:02d}_s{sd}"})
            it.isa = qc
            it.physical_qubits = list(range(chip.n_device))
            out.append(it)
    return out


def run_sampler(items, sampler, label: str) -> float:
    t0 = time.perf_counter()
    print(f"[exp46] {label}: {len(items)} circuits, {sampler.shots} shots each")
    for it in items:
        res = sampler.run([it.isa]).result()[0]
        item_counts_from_pub(it, res)
    return time.perf_counter() - t0


def per_circuit_rows(job: dict, items, which: str) -> list[dict]:
    rows = []
    for it in items:
        r = {"label": it.label, "family": it.meta["family"], "size": it.meta["size"], "n": it.meta["n"],
             "depth": it.meta["depth"], "k": it.meta.get("k", ""), "n_2q_isa": it.n_2q, "depth_2q": it.depth_2q,
             "swaps": it.swaps, "shots": it.shots, "source": which}
        fam = it.meta["family"]
        if fam == "A" and it.label in job["A"]:
            a = job["A"][it.label]
            r.update(value=a["gamma"], value_se=a["gamma_se"], value_name="gamma", p_success=a["p_success"],
                     F_pred_cal=a.get("F_pred_cal"))
        elif fam == "B" and it.label in job["B"]:
            b = job["B"][it.label]
            r.update(value=b["product_ratio"], value_se=b["product_ratio_se"], value_name="patch_product_ratio",
                     F_pred_cal=b.get("F_pred_cal"))
        elif fam == "C" and it.label in job["C"]:
            c = job["C"][it.label]
            r.update(value=c["metrics"]["F_xeb"], value_se=c["se"].get("F_xeb"), value_name="F_xeb",
                     lambda_det=c["metrics"]["lambda_det"], marg_err=c["metrics"]["marg_err"], F_pred_cal=c.get("F_pred_cal"))
        elif fam == "X36" and it.label in job["X36"]:
            x = job["X36"][it.label]
            r.update(value=x["ratio"], value_se=x["ratio_se"], value_name="xeb_ratio")
        rows.append(r)
    return rows


def write_headline_csv(path: Path, heads) -> None:
    hrows = []
    for src, H in heads:
        for r in (H or {}).get("rows", []):
            hrows.append({"source": src, **r})
    if hrows:
        keys = list(dict.fromkeys(k for r in hrows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(hrows)


def _finite(o):
    """JSON without NaN / ±inf (None instead)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.generic):
        return _finite(o.item())
    return o


def load_hardware_summary(out: Path) -> dict | None:
    p = out / "hardware_analysis.json"
    return json.loads(p.read_text()) if p.exists() else None


def hardware(record: Path, out: Path):
    """The device record, offline: re-check the record's metrics from its counts, derive the tables of README §5.9,
    write results/hardware_analysis.json and redraw the default figures with the device points."""
    from verifiable_rcs.device import chip_from_json
    from verifiable_rcs.hardware import summarise
    from verifiable_rcs.plots import make_figures
    hw = _finite(summarise(record, out / "results.json", verify=True))
    hw["written_at"] = datetime.now(timezone.utc).isoformat()
    (out / "hardware_analysis.json").write_text(json.dumps(hw, indent=1))
    chk = hw["reanalysis_check"]
    print(f"[exp46 hw] {hw['job']['backend']} job {hw['job']['job_id']}: {hw['job']['n_circuits']} circuits, "
          f"{hw['job']['quantum_seconds']:.0f} QPU s; record metrics re-derived from the stored counts: "
          f"{chk['n_numbers_compared']} numbers, max |diff| {chk['max_abs_diff']}, references match {chk['references_match']}")
    for sz, v in hw["A_fits"].items():
        fit = v.get("fit")
        pr = " ".join(f"d{p['d1']}->{p['d2']}: {p['eps'] if p['eps'] is not None else float('nan'):.2e} "
                      f"[{(p['eps_ci95'][0] or float('nan')):.2e}, {(p['eps_ci95'][1] or float('nan')):.2e}]"
                      for p in hw["A_pairs"][sz]["pairs"])
        print(f"    {sz} n={v['n']:3d}  A f = " + (f"{fit['f']:.4f} ± {fit['f_se']:.4f}, ε = {v['eps']:.2e} ± {v['eps_se']:.1e}"
                                                  if fit else "no fit") + f"   pairs {pr}")
    e = hw["extrapolation"]["record"]["A"]["constant"]
    print(f"    chip-scale depth-8 F from A: {e['F']:.3f} [{e['F_ci95'][0]:.3f}, {e['F_ci95'][1]:.3f}]")
    res = json.loads((out / "results.json").read_text())
    make_figures(res, chip_from_json(res["config"]["chip_info"]), out, suffix="", hw=hw)
    print(f"[exp46 hw] wrote {out / 'hardware_analysis.json'} and the figures")


def reheadline(path: Path):
    """Re-derive the headline blocks from the per-size fits stored in a results file (after an analysis change)."""
    from verifiable_rcs.device import chip_from_json
    res = json.loads(path.read_text())
    M = res["metrics"]
    chip = chip_from_json(res["config"]["chip_info"])
    c_chip = J.colour_cycle_cz(chip, chip.region(len(chip.patches)))
    direct = M["predictions"].get("calibration_forward_circuit_per_region")
    tw = M["predictions"]["clifford_twin"]
    tw["headline"] = headline({"per_size": tw["per_size"], "exp36": M["predictions"]["exp36"]}, c_chip, chip.n_chip, 8, direct)
    print_report({"A": {}, "B": {}, "C": {}, "X36": {}}, tw["headline"], tag="twin")
    if M.get("rehearsal"):
        an = M["rehearsal"]["analysis"]
        M["rehearsal"]["headline"] = headline({"per_size": an["per_size"], "exp36": an["exp36"]}, c_chip, chip.n_chip, 8, direct)
        print_report({"A": {}, "B": {}, "C": {}, "X36": {}}, M["rehearsal"]["headline"], tag="rehearsal")
    res["reheadlined_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    write_headline_csv(path.parent / path.name.replace("results", "headline").replace(".json", ".csv"),
                       [("rehearsal", (M.get("rehearsal") or {}).get("headline")), ("clifford_twin", tw["headline"])])
    from verifiable_rcs.plots import make_figures
    suffix = "_quick" if "quick" in path.name else ("_full" if "full" in path.name else "")
    make_figures(res, chip, path.parent, suffix=suffix, hw=load_hardware_summary(path.parent) if suffix == "" else None)
    print(f"[exp46] re-derived headlines in {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--backend", default="fake:fez", help="a fake backend (the laptop side never touches a device)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--shots", type=int, default=None, help="rehearsal shots (default 100 quick / 400)")
    ap.add_argument("--twin-shots", type=int, default=4000)
    ap.add_argument("--budget", type=float, default=None, help="rehearsal seconds per circuit (default 20 quick / 120)")
    ap.add_argument("--no-rehearsal", action="store_true")
    ap.add_argument("--b-probe-depths", type=int, nargs="*", default=None,
                    help="extra n20 patch circuits (not in the job) rehearsed to see how far the XEB-ratio bias extends "
                         "(default 12 16; none with --quick)")
    ap.add_argument("--no-tn", action="store_true", help="skip the tensor-network path searches")
    ap.add_argument("--reheadline", default=None, metavar="RESULTS_JSON",
                    help="recompute headlines / CSV / figures of an existing results file from its stored per-size fits "
                         "(no simulation)")
    ap.add_argument("--hardware", default=None, metavar="RECORD_JSON",
                    help="a device record of scripts/hardware_run_ibm.py: derived tables -> <out>/hardware_analysis.json "
                         "and the default figures with the device points (offline)")
    args = ap.parse_args()
    if args.reheadline:
        return reheadline(Path(args.reheadline))
    if args.hardware:
        return hardware(Path(args.hardware), ROOT / args.out)
    if not args.backend.startswith("fake:"):
        raise SystemExit("run.py is the laptop side: use a fake backend; the device run is scripts/hardware_run_ibm.py")
    T0 = time.perf_counter()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    shots = args.shots or (100 if args.quick else 400)
    budget = args.budget or (20.0 if args.quick else 120.0)
    cfg = quick_config() if args.quick else (J.full_config() if args.full else J.default_config())
    be = hw_backend(args.backend)
    chip = build_chip(be)
    s = chip.summary()
    print(f"[exp46] {be.name}: chip {chip.n_chip}/{chip.n_device} qubits, {s['n_good_edges']} couplers "
          f"(colours {s['colour_counts']}), patches {s['patch_sizes']}, centre {chip.centre}")

    # ---------------------------------------------------------------- circuits + exact referees
    t0 = time.perf_counter()
    sv = get_backend("aer", seed=args.seed)
    specs = J.build_specs(chip, cfg, sv=sv)
    items = J.to_items(specs, chip.n_device)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    transpile_items(items, be, opt_level=1, seed=args.seed, allow_swaps=False)
    t_tr = time.perf_counter() - t0
    qpu = estimate_qpu_seconds(items, 4000)
    job_rows = [{"label": it.label, "n": it.meta["n"], "n_2q": it.n_2q, "n_2q_logical": it.meta["n_2q_logical"],
                 "depth_2q": it.depth_2q, "swaps": it.swaps, "n_qubits_used": it.meta["n"],
                 "layout_kept": (all(it.isa.layout.final_index_layout()[q] == q for q in it.meta["qubits"])
                                 if "qubits" in it.meta and it.isa.layout is not None else None),
                 "sx": it.ops.get("sx", 0), "x": it.ops.get("x", 0), "duration_us": (it.duration_s or 0) * 1e6}
                for it in items]
    print(f"[exp46] {len(items)} circuits built in {t_build:.1f} s, transpiled in {t_tr:.1f} s (opt level 1); "
          f"all SWAP-free: {all(r['swaps'] == 0 for r in job_rows)}; 2q ISA = logical: "
          f"{all(r['n_2q'] == r['n_2q_logical'] for r in job_rows)}; estimate {qpu:.1f} QPU s at 4 000 shots")
    ref36 = exp36_reference()
    referees = {}
    for sp in specs:
        e = {k: v for k, v in sp.exact.items() if k not in ("dist", "z", "zz", "edges_pos")}
        if sp.family == "C":
            e["z_values"] = sorted({round(abs(v), 6) for v in sp.exact["z"]})
        if sp.family == "X36":
            e["exp36_same_circuit"] = (ref36.get("per_circuit") or {}).get(sp.meta["exp36_label"])
        referees[sp.label] = e

    # ---------------------------------------------------------------- predictions: calibration model + twins
    pred_job = analyse_job(items, chip.cal, n_boot=0, seed=args.seed, ref36=ref36)     # no counts: predictions only
    twins = twin_items(chip, cfg)
    tw_sampler = LocalPauliSampler(be, args.twin_shots, seed=args.seed + 1, verbose=False, stabilizer_engine="stim")
    t_tw = run_sampler(twins, tw_sampler, "Clifford twins of the A circuits (Stim, Pauli twin of the calibration)")
    twin_job = analyse_job(twins, chip.cal, n_boot=0, seed=args.seed, ref36=ref36)
    for lab, r in twin_job["A"].items():
        print(f"    {lab:20s} n={r['n']:3d} d={r['depth']:2d}  P_succ {r['p_success']:.4f}  γ {r['gamma']:.4f} ± {r['gamma_se']:.4f}")

    # ---------------------------------------------------------------- rehearsal of the job itself
    reh, reh_head, t_reh, skipped = None, None, 0.0, []
    if not args.no_rehearsal:
        smp = LocalPauliSampler(be, shots, seed=args.seed + 2, budget_s=budget)
        t_reh = run_sampler(items, smp, f"rehearsal of the job on the {be.name} Pauli twin (≤ {budget:.0f} s per circuit)")
        skipped = [it.label for it in items if not it.counts]
        reh = analyse_job(items, chip.cal, min_patch=cfg.min_patch_for_product, n_boot=200, seed=args.seed, ref36=ref36)
    c_chip = J.colour_cycle_cz(chip, chip.region(len(chip.patches)))
    regs_all = [(J.size_tag(sz), J.region_of(chip, sz)[0]) for sz in cfg.sizes if sz != "chip"] + [("chip", chip.region(len(chip.patches)))]
    direct = direct_forward_predictions(chip, be, regs_all, depths=(4, 8), seed=args.seed)
    twin_head = headline(twin_job, c_chip, chip.n_chip, depth=8, direct=direct)
    if reh is not None:
        reh_head = headline(reh, c_chip, chip.n_chip, depth=8, direct=direct)
    print("[exp46] Clifford-twin extrapolation and calibration model:")
    print_report({"A": {}, "B": {}, "C": {}, "X36": {}}, twin_head, tag="twin")

    if reh is not None:
        print_report(reh, reh_head, skipped=skipped, tag="rehearsal")

    # ---------------------------------------------------------------- B bias probe: deeper n20 patch circuits
    probe = None
    pdepths = args.b_probe_depths if args.b_probe_depths is not None else ([] if args.quick else [12, 16])
    pdepths = [d for d in pdepths if d not in cfg.b_depths]
    if pdepths and not args.no_rehearsal:
        pcfg = J.JobConfig(sizes=[20], a_depths=[], b_depths=pdepths, c_variants=[], anchor_depths=[], seeds=cfg.seeds)
        pspecs = J.build_specs(chip, pcfg, sv=sv, verbose=False)
        pitems = J.to_items(pspecs, chip.n_device)
        transpile_items(pitems, be, opt_level=1, seed=args.seed, allow_swaps=False)
        psmp = LocalPauliSampler(be, max(shots, 600), seed=args.seed + 3, budget_s=max(budget, 300.0))
        run_sampler(pitems, psmp, f"B bias probe: n20 patch circuits at d = {pdepths} (not part of the job)")
        pj = analyse_job(pitems, chip.cal, n_boot=100, seed=args.seed, ref36=ref36)
        rows = []
        for it in pitems:
            r = pj["B"].get(it.label)
            pr = pj["calibration_prediction"][it.label]
            row = {"label": it.label, "depth": it.meta["depth"], "F_cal": pr["F"], "F_cal_proc": pr["F_proc"]}
            if r:
                p0 = r["patches"][0]
                row.update(ratio=p0["ratio"], ratio_se=p0["ratio_se"], xeb_ideal=p0["xeb_ideal"], shots=r["shots"],
                           ratio_over_F_proc=p0["ratio"] / pr["F_proc"])
            rows.append(row)
        for it in items:                                     # the job's own n20 patch circuits, same comparison
            if it.meta["family"] == "B" and it.meta["size"] == "n20" and reh and it.label in reh["B"]:
                p0 = reh["B"][it.label]["patches"][0]
                pr = reh["calibration_prediction"][it.label]
                rows.append({"label": it.label, "depth": it.meta["depth"], "F_cal": pr["F"], "F_cal_proc": pr["F_proc"],
                             "ratio": p0["ratio"], "ratio_se": p0["ratio_se"], "xeb_ideal": p0["xeb_ideal"],
                             "shots": reh["B"][it.label]["shots"], "ratio_over_F_proc": p0["ratio"] / pr["F_proc"]})
        probe = sorted(rows, key=lambda r: r["depth"])
        print("[exp46] patch-XEB ratio vs the twin's no-error probability, n20 patch (rehearsal):")
        for r in probe:
            if "ratio" in r:
                print(f"    d = {r['depth']:2d}  ideal XEB {r['xeb_ideal']:6.2f}  ratio {r['ratio']:.3f} ± {r['ratio_se']:.3f}  "
                      f"F_cal,proc {r['F_cal_proc']:.3f}  ratio / F {r['ratio_over_F_proc']:.2f}")
            else:
                print(f"    d = {r['depth']:2d}  skipped (over budget)")

    # ---------------------------------------------------------------- classical cost
    t0 = time.perf_counter()
    regs = [(J.size_tag(sz), J.region_of(chip, sz)[0]) for sz in cfg.sizes]
    if "chip" not in cfg.sizes:
        regs.append(("chip", chip.region(len(chip.patches))))
    cost = cost_table(chip, regs, depths=(4, 8) if args.quick else (4, 8, 12), seed=args.seed,
                      tn=not args.no_tn, tn_time=1.0 if args.quick else 3.0)
    t_cost = time.perf_counter() - t0
    print("[exp46] classical cost of the full forward circuit U (statevector / exact-MPS bound / one TN amplitude):")
    for r in cost["rows"]:
        print(f"    {r['size']:5s} n={r['n']:3d} d={r['depth']:2d}  SV 2^{r['n']} ({r['sv_memory_bytes']:.1e} B, {r['sv_time_s']:.1e} s)  "
              f"MPS χ ≤ 2^{r['mps_exact_log2chi_bound']}  TN W = {r.get('tn_W', float('nan')):.0f}, "
              f"10^{r.get('tn_log10_cost', float('nan')):.1f} madds ≈ {r.get('tn_amp_time_s_est', float('nan')):.2g} s/amplitude")

    # ---------------------------------------------------------------- write
    wall = time.perf_counter() - T0
    pred_rows = {sz: {k: v for k, v in r.items() if k != "C"} for sz, r in pred_job["per_size"].items()}
    metrics = {
        "job": {"n_circuits": len(items), "estimated_qpu_s_4000_shots": qpu, "transpile_opt_level": 1,
                "all_swap_free": all(r["swaps"] == 0 for r in job_rows), "circuits": job_rows,
                "labels": [it.label for it in items]},
        "chip": chip.summary(),
        "referees": referees,
        "predictions": {"calibration_per_circuit": pred_job["calibration_prediction"], "calibration_per_size": pred_rows,
                        "calibration_forward_circuit_per_region": direct,
                        "exp36": pred_job["exp36"], "clifford_twin": {"per_circuit": twin_job["A"],
                                                                         "per_size": twin_job["per_size"],
                                                                         "headline": twin_head, "shots": args.twin_shots}},
        "rehearsal": None if reh is None else {"shots": shots, "budget_s_per_circuit": budget, "skipped": skipped,
                                               "sampler_log": {it.label: l for it, l in zip(items, smp.log)},
                                               "analysis": {k: v for k, v in reh.items() if k != "calibration_prediction"},
                                               "headline": reh_head},
        "b_bias_probe": probe,
        "classical": cost,
        "timing_s": {"build": t_build, "transpile": t_tr, "twins": t_tw, "rehearsal": t_reh, "classical": t_cost, "total": wall},
    }
    res = {"seed": args.seed, "backend": be.name, "qcore_version": getattr(qcore, "__version__", "0.1.0"),
           "timestamp": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "python": platform.python_version(),
           "config": {"mode": "quick" if args.quick else ("full" if args.full else "default"), "job": cfg.to_json(),
                      "rehearsal_shots": shots, "twin_shots": args.twin_shots, "budget_s": budget,
                      "chip_info": chip_to_json(chip)},
           "metrics": metrics}
    name = "results_quick.json" if args.quick else ("results_full.json" if args.full else "results.json")
    (out / name).write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    rows = per_circuit_rows(reh, items, "rehearsal") if reh else []
    rows += per_circuit_rows(twin_job, twins, "clifford_twin")
    stem = name.replace("results", "circuits").replace(".json", ".csv")
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("label", "family", "size", "n", "depth"), k))
        with open(out / stem, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    write_headline_csv(out / name.replace("results", "headline").replace(".json", ".csv"),
                       [("rehearsal", reh_head), ("clifford_twin", twin_head)])
    try:
        from verifiable_rcs.plots import make_figures
        sfx = "_quick" if args.quick else ("_full" if args.full else "")
        make_figures(res, chip, out, suffix=sfx, hw=load_hardware_summary(out) if sfx == "" else None)
    except Exception as e:  # figures never block the record
        print(f"[exp46] figures failed: {e!r}")
    print(f"[exp46] wrote {out / name} ({wall:.0f} s wall)")


if __name__ == "__main__":
    main()
