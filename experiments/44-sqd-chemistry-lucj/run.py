"""Experiment 44 — laptop side of SQD with LUCJ circuits on N2 / 6-31G at 20 and 32 qubits.

For every system (geometry x active space) this builds EXACTLY the circuit scripts/hardware_run_ibm.py submits (same
CCSD amplitudes, same embeddable alpha-beta pairs, same physical layout on the fake backend, same ISA transpilation as
qcore.hwjob), computes the classical referees (HF, CCSD, CCSD(T), CISD, exact FCI of the active space, pyscf selected
CI, the LUCJ state's own energy), and runs the same SQD post-processing on six sample sets of equal size:

  lucj_ideal    exact samples of the noiseless LUCJ circuit (ffsim, particle-number sector; 32 q is 1.9e7 amplitudes)
  device_model  lucj_ideal through a global-depolarising + readout model with F from the backend calibration of the ISA
  fake_fez_aer  Aer noise trajectories of the ISA circuit with the fake backend's full noise model (statevector at
                20 q, matrix-product-state chi <= 64 at 32 q), many samples drawn per trajectory + readout error
  cisd          classical sampler: determinants drawn from |c_I|^2 of the CISD wavefunction
  uniform       uniformly random 2N-bit strings (a fully depolarised device; the no-information control)
  fci_oracle    determinants drawn from the exact ground state (the best any sampler can do)

    uv run python run.py --quick          # 20-qubit equilibrium point only, small shot/bootstrap budget (< 2 min)
    uv run python run.py                  # all four systems (see README §4 for the wall-clock)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="fake:fez", help="fake IBM backend for layout, ISA and noise (qcore.hwjob)")
    ap.add_argument("--out", default=None, help="default results/ (full run) or results/quick/ (--quick, so a smoke run "
                                                 "never overwrites the full record)")
    ap.add_argument("--systems", nargs="+", default=None, help="subset of 16o_eq 16o_str 10o_eq 10o_str")
    ap.add_argument("--shots", type=int, default=None, help="samples per arm (default 75 000; quick 20 000)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples at the headline K (default 4)")
    ap.add_argument("--traj", type=int, default=None, help="Aer statevector noise trajectories at 20 q (default 24, quick 2)")
    ap.add_argument("--traj32", type=int, default=None, help="Aer MPS noise trajectories at 32 q (default 4)")
    ap.add_argument("--aer32-systems", nargs="*", default=["16o_eq"],
                    help="32-qubit systems that get the Aer MPS arm (~4 min per trajectory on the shared laptop)")
    ap.add_argument("--chi", type=int, default=64, help="MPS bond-dimension cap for the 32-qubit trajectories "
                                                         "(64 reproduces the noiseless chi = 256 samples; 32 does not)")
    ap.add_argument("--no-r2", action="store_true", help="skip the 2-repetition LUCJ (the --full hardware circuit)")
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from <out>/results.json")
    return ap.parse_args()


def main():
    args = parse()
    if args.out is None:
        args.out = str(ROOT / "results" / ("quick" if args.quick else ""))
    if args.replot:
        plot(json.loads((Path(args.out) / "results.json").read_text())["metrics"]["systems"], Path(args.out))
        return
    t_start = time.perf_counter()
    import qcore
    from qcore.hwjob import Item, get_backend, transpile_items
    from sqd_chemistry import analysis as A, circuits as C, lucj, noise, sqd
    from sqd_chemistry.chem import (CHEM_ACC_MHA, build_system, sample_from_ci_vector, selected_ci_curve)

    quick = args.quick
    systems = args.systems or (["10o_eq"] if quick else C.FULL_SYSTEMS)
    shots = args.shots or (20000 if quick else 75000)
    n_boot = args.n_boot if args.n_boot is not None else (2 if quick else 4)
    n_traj = args.traj if args.traj is not None else (2 if quick else 24)
    n_traj32 = args.traj32 if args.traj32 is not None else 4
    sweep_shots = [300, 3000] if quick else [100, 1000, 10000, 30000]
    n_sweep = 2 if quick else 3
    do_r2 = not (args.no_r2 or quick)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    be = get_backend(args.backend)
    print(f"[exp44] backend {be.name}; systems {systems}; shots {shots}; bootstrap {n_boot}; trajectories {n_traj} (20 q), "
          f"{n_traj32} (32 q, MPS chi {args.chi})", flush=True)
    nm = None
    res_sys = {}
    for si, key in enumerate(systems):
        t_sys = time.perf_counter()
        R, space = C.SYSTEMS[key]
        sysm = build_system(R, space)
        fci_info = {"source": "pyscf direct_spin1 (63 504 determinants)"} if space == "10o" else {}
        if space == "16o":
            e, vec, fci_info = A.fci_16o(sysm, out)
            sysm.e_fci, sysm.fci_vec = e, vec
        rng = np.random.default_rng([args.seed, si, 44])
        row = {"key": key, "R": R, "space": space, "norb": sysm.norb, "nelec": list(sysm.nelec),
               "n_qubits_data": sysm.n_qubits, "referees": sysm.referees(), "fci_info": fci_info,
               "timings": dict(sysm.timings)}
        st = A.SQD_SETTINGS[space]
        # ---- circuits exactly as the hardware script builds them, transpiled by the harness's own code
        circ = {}
        for reps in ([1, 2] if do_r2 else [1]):
            dc = C.build_device_circuit(key, be, n_reps=reps, system=sysm)
            it = Item(dc.label, dc.circuit, meta=dc.meta())
            transpile_items([it], be, opt_level=3, seed=args.seed, allow_swaps=False)
            cal = noise.calibration_fidelity(it.isa, be)
            ro = noise.readout_vector(cal, "orb", sysm.n_qubits)
            vec = lucj.lucj_state(dc.op, sysm.norb, sysm.nelec)
            p = np.abs(vec) ** 2
            E_l = lucj.energy(vec, sysm.h1, sysm.h2, sysm.ecore, sysm.norb, sysm.nelec)
            pm_cmp = routed_comparison(be, sysm, dc, args.seed)
            circ[reps] = {"dc": dc, "item": it, "cal": cal, "ro": ro, "vec": vec}
            row[f"circuit_r{reps}"] = {
                "label": dc.label, "pairs_ab": [list(q) for q in dc.pairs_ab], "embedding": dc.embedding.public(),
                "n_qubits_used": len(it.physical_qubits), "physical_qubits": it.physical_qubits,
                "n_2q_logical": it.meta.get("n_2q_logical"), "n_2q_isa": it.n_2q, "depth_2q": it.depth_2q,
                "swaps": it.swaps, "ops": it.ops, "duration_us": None if it.duration_s is None else it.duration_s * 1e6,
                "F_gates_calibration": cal["F_gates"], "readout_error_median": float(np.median(ro)),
                "readout_fidelity_product": float(np.prod(1 - ro)),
                "ffsim_routed_comparison": pm_cmp,
                "lucj": {"energy": E_l, "error_mha": (E_l - sysm.e_fci) * 1000 if sysm.e_fci else None,
                         "p_hf": float(p[0]), "n_det_p_gt_1e-6": int((p > 1e-6).sum()),
                         "n_det_p_gt_1e-4": int((p > 1e-4).sum())}}
            print(f"  {key} r{reps}: {dc.label} ISA 2q {it.n_2q} depth {it.depth_2q} qubits {len(it.physical_qubits)} "
                  f"F_cal {cal['F_gates']:.3f}; LUCJ E-E_FCI {row[f'circuit_r{reps}']['lucj']['error_mha']:.1f} mHa, "
                  f"p_HF {p[0]:.4f}; ffsim routed 2q {pm_cmp.get('n_2q_isa')}", flush=True)
        c1 = circ[1]
        F, ro = c1["cal"]["F_gates"], c1["ro"]
        # ---- sample sets of equal size
        arms: dict[str, dict] = {}
        bits_l = sample_from_ci_vector(c1["vec"], sysm.norb, sysm.nelec, shots, rng)
        arms["lucj_ideal"] = {"bits": bits_l, "how": "exact |LUCJ|^2 samples (ffsim)"}
        arms["device_model"] = {"bits": sqd.depolarise(sample_from_ci_vector(c1["vec"], sysm.norb, sysm.nelec, shots, rng),
                                                       F, ro, rng),
                                "how": f"global depolarising F = {F:.4f} (calibration of the ISA circuit) + readout flips"}
        nt = n_traj if space == "10o" else (n_traj32 if key in (args.aer32_systems or []) else 0)
        if nt > 0:
            if nm is None:
                from qiskit_aer.noise import NoiseModel
                nm = NoiseModel.from_backend(be)
            spt = math.ceil(shots / nt)
            sd = int(rng.integers(2**31))
            if space == "10o":
                tr = noise.aer_trajectory_samples(c1["item"].isa, be, nt, spt, seed=sd, noise_model=nm)
                how = f"Aer statevector noise trajectories ({nt} x {spt} samples, fake backend noise model + readout)"
            else:
                tr = noise.aer_mps_trajectory_samples(c1["item"].isa, be, nt, spt, seed=sd, chi=args.chi, noise_model=nm)
                how = (f"Aer MPS noise trajectories (chi <= {args.chi}, max bond seen {tr['max_bond_seen']}; {nt} x {spt} "
                       f"samples, fake backend noise model + readout)")
            arms["fake_fez_aer"] = {"bits": tr["bits"][:shots], "anc": None if tr["anc"] is None else tr["anc"][:shots],
                                    "how": how, "seconds": tr["seconds"],
                                    "traj_sector": noise.per_trajectory_sector(tr["bits"][:shots], tr["traj"][:shots],
                                                                               sysm.norb, sysm.nelec)}
        arms["cisd"] = {"bits": sample_from_ci_vector(sysm.cisd_vec, sysm.norb, sysm.nelec, shots, rng),
                        "how": "|c_I|^2 of the CISD wavefunction (pyscf)"}
        arms["uniform"] = {"bits": sqd.uniform_bits(sysm.norb, shots, rng), "how": "uniform random 2N-bit strings"}
        if sysm.fci_vec is not None:
            arms["fci_oracle"] = {"bits": sample_from_ci_vector(sysm.fci_vec, sysm.norb, sysm.nelec, shots, rng),
                                  "how": "|c_I|^2 of the exact ground state"}
        if do_r2:
            c2 = circ[2]
            arms["lucj_ideal_r2"] = {"bits": sample_from_ci_vector(c2["vec"], sysm.norb, sysm.nelec, shots, rng),
                                     "how": "exact samples of the 2-repetition LUCJ", "grid": False}
            arms["device_model_r2"] = {"bits": sqd.depolarise(sample_from_ci_vector(c2["vec"], sysm.norb, sysm.nelec, shots, rng),
                                                              c2["cal"]["F_gates"], c2["ro"], rng),
                                       "how": f"2-rep LUCJ, F = {c2['cal']['F_gates']:.4f}", "grid": False}
        # ---- SQD on every arm (same config, same shots)
        row["arms"] = {}
        for ai, (name, a) in enumerate(arms.items()):
            t0 = time.perf_counter()
            ev = A.evaluate_samples(sysm, a["bits"], seed=args.seed * 1000 + ai * 101 + si * 7, n_boot=n_boot,
                                    K_grid=st["K_grid"] if a.get("grid", True) else [st["K_headline"]],
                                    anc=a.get("anc"))
            ev["how"] = a["how"]
            ev["seconds"] = time.perf_counter() - t0
            if "seconds" in a:
                ev["sampling_seconds"] = a["seconds"]
            if "traj_sector" in a:
                ev["trajectory_sector"] = a["traj_sector"]
            row["arms"][name] = ev
            b = ev.get("bootstrap", {})
            print(f"    {name:16s} right-sector {ev['sector']['right_sector_fraction']:.4f}  "
                  + "  ".join(f"K{K}: {v.get('error_mha', float('nan')) if v.get('energy') else float('nan'):7.2f} (dim {v['dim']})"
                              for K, v in ev["per_K"].items())
                  + (f"  boot@K{b.get('K')}: {b.get('error_mha_mean', float('nan')):.2f} [{b.get('error_mha_lo', float('nan')):.2f}, "
                     f"{b.get('error_mha_hi', float('nan')):.2f}] mHa" if b else "") + f"  ({ev['seconds']:.0f} s)", flush=True)
        # ---- shot-budget sweep at the headline K (does any sampler beat uniform noise at small budgets?)
        row["shot_sweep"] = {}
        for ai, name in enumerate(a for a in ("device_model", "fake_fez_aer", "cisd", "uniform", "fci_oracle") if a in arms):
            row["shot_sweep"][name] = A.shot_sweep(sysm, arms[name]["bits"], sweep_shots, n_sweep,
                                                   seed=args.seed * 1000 + 500 + ai + si * 7)
        print("    shot sweep @K" + str(st["K_headline"]) + ": " + "; ".join(
            f"{nm} " + " ".join(f"{n}:{v['error_mha_mean']:.1f}" if v.get("error_mha_mean") is not None else f"{n}:fail"
                                for n, v in sw.items() if n != "K") for nm, sw in row["shot_sweep"].items()), flush=True)
        # ---- deterministic classical subspaces of the same size, and pyscf selected CI
        row["aufbau"] = A.aufbau_reference(sysm, st["K_grid"])
        row["selected_ci"] = selected_ci_curve(sysm, (1e-2, 3e-3, 1e-3) if space == "16o" else (3e-2, 1e-2, 3e-3))
        row["seconds"] = time.perf_counter() - t_sys
        print(f"  {key}: HF {err(sysm, sysm.e_hf):.2f}  CCSD {err(sysm, sysm.e_ccsd):.2f}  CCSD(T) {err(sysm, sysm.e_ccsd_t):.2f}"
              f"  CISD {err(sysm, sysm.e_cisd):.2f} mHa vs FCI {sysm.e_fci:.6f}; SCI "
              + ", ".join(f"{r['error_mha']:.2f} @ {r['dim']}" for r in row["selected_ci"]) + f"  ({row['seconds']:.0f} s)", flush=True)
        res_sys[key] = row

    metrics = {"systems": res_sys, "headline": headline(res_sys), "chem_acc_mha": CHEM_ACC_MHA,
               "sqd_settings": A.SQD_SETTINGS}
    config = {"quick": quick, "systems": systems, "shots_per_arm": shots, "n_boot": n_boot,
              "aer_trajectories_20q": n_traj, "aer_trajectories_32q": n_traj32, "mps_chi_32q": args.chi,
              "aer32_systems": args.aer32_systems,
              "shot_sweep": {"shots": sweep_shots, "replicates": n_sweep},
              "lucj_r2": do_r2, "backend_for_layout_and_noise": be.name, "basis": "6-31g", "frozen_core": 2,
              "geometry": "N2, R = 1.0977 A (experimental r_e) and 1.5 A", "omp_threads": os.environ.get("OMP_NUM_THREADS")}
    res = {"seed": args.seed, "backend": be.name, "qcore_version": getattr(qcore, "__version__", "0.1.0"),
           "timestamp": datetime.now(timezone.utc).isoformat(), "config": config, "metrics": metrics,
           "wall_s": time.perf_counter() - t_start, "machine": platform.platform()}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=jsonable))
    write_csv(out / "energies.csv", res_sys)
    try:
        plot(res_sys, out)
    except Exception as e:  # never lose results to a plotting problem
        print(f"[exp44] plot failed: {e!r}")
    print(f"[exp44] done in {res['wall_s']:.0f} s -> {out / 'results.json'}")


def err(sysm, E):
    return float("nan") if E is None or sysm.e_fci is None else (E - sysm.e_fci) * 1000


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def routed_comparison(be, sysm, dc, seed) -> dict:
    """ISA cost of the same LUCJ operator through ffsim's own `generate_lucj_pass_manager` (placeholder layout with
    ancilla nodes + Qiskit routing, i.e. SWAPs through the bridge qubits), for comparison with the SWAP-free parity
    construction this experiment submits. Not submitted."""
    import ffsim
    from sqd_chemistry import lucj
    try:
        pa, _ = lucj.interaction_pairs(sysm.norb)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm, allowed = ffsim.qiskit.generate_lucj_pass_manager(be, sysm.norb, "heavy-hex", (pa, list(dc.pairs_ab)),
                                                                  optimization_level=3, seed_transpiler=seed)
        if [tuple(p) for p in allowed] != [tuple(p) for p in dc.pairs_ab]:
            return {"skipped": f"ffsim accommodates pairs {allowed}, not {dc.pairs_ab}"}
        isa = pm.run(lucj.logical_circuit(dc.op, sysm.norb, sysm.nelec, measure=True))
        ops = isa.count_ops()
        twoq = [g for g in be.target.operation_names if getattr(be.target.operation_from_name(g), "num_qubits", 0) == 2]
        return {"n_2q_isa": int(sum(ops.get(g, 0) for g in twoq)),
                "depth_2q": int(isa.depth(lambda i: i.operation.num_qubits == 2)),
                "note": "ffsim.qiskit.generate_lucj_pass_manager, opt level 3, routed (SWAPs via bridge ancillas)"}
    except Exception as e:
        return {"failed": repr(e)[:200]}


def headline(res_sys) -> dict:
    out = {}
    for key, r in res_sys.items():
        h = {"E_FCI": r["referees"]["E_FCI"]}
        for nm in ("E_HF", "E_CCSD", "E_CCSD(T)", "E_CISD"):
            E = r["referees"][nm]
            h[nm + "_err_mha"] = None if E is None or h["E_FCI"] is None else (E - h["E_FCI"]) * 1000
        h["LUCJ_r1_err_mha"] = r["circuit_r1"]["lucj"]["error_mha"]
        for arm, ev in r["arms"].items():
            b = ev.get("bootstrap") or {}
            h[f"sqd_{arm}"] = {"K": b.get("K"), "err_mha_mean": b.get("error_mha_mean"), "lo": b.get("error_mha_lo"),
                               "hi": b.get("error_mha_hi"), "dim_mean": b.get("dim_mean"),
                               "right_sector": ev["sector"]["right_sector_fraction"]}
        K = max(int(k) for k in r["aufbau"])
        h["aufbau_err_mha_at_Kmax"] = r["aufbau"][str(K)]["error_mha"]
        h["selected_ci"] = [(x["dim"], x.get("error_mha")) for x in r["selected_ci"]]
        out[key] = h
    return out


def write_csv(path, res_sys):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "method", "K", "subspace_dim", "energy_Ha", "error_vs_FCI_mHa", "ci_lo_mHa", "ci_hi_mHa",
                    "right_sector_fraction"])
        for key, r in res_sys.items():
            ef = r["referees"]["E_FCI"]
            for nm in ("E_HF", "E_CCSD", "E_CCSD(T)", "E_CISD", "E_FCI"):
                E = r["referees"][nm]
                w.writerow([key, nm[2:], "", "", E, None if E is None else (E - ef) * 1000, "", "", ""])
            l1 = r["circuit_r1"]["lucj"]
            w.writerow([key, "LUCJ r1 <H>", "", "", l1["energy"], l1["error_mha"], "", "", ""])
            for arm, ev in r["arms"].items():
                for K, v in ev["per_K"].items():
                    w.writerow([key, f"SQD {arm}", K, v.get("dim"), v.get("energy"), v.get("error_mha"), "", "",
                                ev["sector"]["right_sector_fraction"]])
                b = ev.get("bootstrap")
                if b and b.get("energy_mean") is not None:
                    w.writerow([key, f"SQD {arm} (bootstrap mean)", b["K"], b["dim_mean"], b["energy_mean"],
                                b.get("error_mha_mean"), b.get("error_mha_lo"), b.get("error_mha_hi"),
                                ev["sector"]["right_sector_fraction"]])
            for K, v in r["aufbau"].items():
                w.writerow([key, "aufbau subspace (classical)", K, v["dim"], v["energy"], v["error_mha"], "", "", ""])
            for x in r["selected_ci"]:
                w.writerow([key, f"pyscf selected CI (cutoff {x['cutoff']:g})", "", x["dim"], x["energy"],
                            x.get("error_mha"), "", "", ""])


def hardware_points(out: Path) -> dict:
    """Device + control points from scripts/hardware_analysis.py (`<out>/hardware/analysis_<JOB>.json`), if present:
    {system: {"job", "backend", "rows", "right_sector"}}. A missing or unreadable file means no overlay."""
    files = sorted((out / "hardware").glob("analysis_*.json"))
    if not files:
        return {}
    try:
        R = json.loads(files[-1].read_text())
    except Exception:
        return {}
    return {k: {"job": R["job"], "backend": R["backend"], "rows": s["rows"],
                "right_sector": s["support"]["device"]} for k, s in R["systems"].items()}


HW_STYLE = {"device": ("m", "D", "-", 2.0), "uniform": ("m", "v", "--", 1.0), "hf_mix_ccsd": ("m", "o", ":", 1.0)}


def plot_hardware(ax, hw: dict):
    """SQD error vs subspace dimension of the device shots (all shots, mean and min-max over SQD seeds, K grid plus the
    K matched to the cisd / fci_oracle dimension) and of two controls drawn fresh per replicate: uniform strings and the
    3-number classical surrogate (HF with probability f_HF, else HF + CCSD-shaped independent flips)."""
    for arm, (c, m, ls, lw) in HW_STYLE.items():
        pts = []
        for x in hw["rows"].values():
            if x["arm"] != arm or x["max_iter"] != 5 or not (x["cond"] in ("full", "ktrace") or x["cond"].startswith("eqdim")):
                continue
            e = x["error_mha"]
            if e.get("n", 0) < 2:
                continue
            pts.append((x["dim"]["mean"], e["mean"], e["min"], e["max"]))
        if not pts:
            continue
        pts.sort()
        d, y, lo, hi = map(np.array, zip(*pts))
        lab = {"device": f"{hw['backend']} device", "uniform": f"uniform strings ({hw['backend']} analysis)",
               "hf_mix_ccsd": "HF + CCSD-shaped flips (classical)"}[arm]
        ax.errorbar(d, y, yerr=[y - lo, hi - y], color=c, marker=m, ls=ls, lw=lw, capsize=3, ms=6,
                    mfc="none" if arm != "device" else c, label=lab, zorder=5)


def plot(res_sys, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hw = hardware_points(out)
    keys = list(res_sys)
    nc = 2 if len(keys) > 1 else 1
    nr = math.ceil(len(keys) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(6.2 * nc, 4.6 * nr), squeeze=False)
    style = {"lucj_ideal": ("C0", "o"), "device_model": ("C1", "s"), "fake_fez_aer": ("C5", "P"), "cisd": ("C2", "^"),
             "uniform": ("C3", "v"), "fci_oracle": ("k", "*"), "lucj_ideal_r2": ("C0", "x"), "device_model_r2": ("C1", "x")}
    for ax, key in zip(axes.ravel(), keys):
        r = res_sys[key]
        for arm, ev in r["arms"].items():
            c, m = style.get(arm, ("C7", "."))
            pts = sorted((v["dim"], v["error_mha"]) for v in ev["per_K"].values() if v.get("error_mha") is not None)
            if pts:
                ax.plot(*zip(*pts), marker=m, color=c, label=arm, lw=1)
            b = ev.get("bootstrap") or {}
            if b.get("error_mha_mean") is not None:
                ax.errorbar([b["dim_mean"]], [b["error_mha_mean"]],
                            yerr=[[b["error_mha_mean"] - b["error_mha_lo"]], [b["error_mha_hi"] - b["error_mha_mean"]]],
                            color=c, marker=m, ms=9, mfc="none", capsize=3)
        au = sorted((v["dim"], v["error_mha"]) for v in r["aufbau"].values())
        ax.plot(*zip(*au), color="C8", ls="--", marker=".", label="aufbau subspace")
        sc = sorted((x["dim"], x["error_mha"]) for x in r["selected_ci"] if x.get("error_mha") is not None)
        ax.plot(*zip(*sc), color="C4", ls="-.", marker="d", label="pyscf selected CI")
        ref = r["referees"]
        for nm, ls in (("E_CCSD(T)", ":"), ("E_CCSD", "--")):
            if ref[nm] is not None:
                ax.axhline((ref[nm] - ref["E_FCI"]) * 1000, color="gray", ls=ls, lw=1, label=nm[2:])
        ax.axhline(1.6, color="g", lw=0.8, label="1 kcal/mol")
        if key in hw:
            plot_hardware(ax, hw[key])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("subspace dimension")
        ax.set_ylabel("E - E_FCI (mHa)")
        ax.set_title(f"N2 {key} ({r['n_qubits_data']} q): SQD error vs subspace dimension")
    h, lab = [], []
    for ax in axes.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "sqd_error_vs_dim.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(keys), 3.6))
    arms = [a for a in ("lucj_ideal", "device_model", "fake_fez_aer", "cisd", "uniform", "fci_oracle")]
    w = 0.8 / (len(arms) + (1 if hw else 0))
    for j, arm in enumerate(arms):
        ys = [res_sys[k]["arms"].get(arm, {}).get("sector", {}).get("right_sector_fraction", np.nan) for k in keys]
        ax.bar(np.arange(len(keys)) + j * w, ys, w, label=arm, color=style[arm][0])
    if hw:
        ys = [hw[k]["right_sector"]["right_sector_fraction"] if k in hw else np.nan for k in keys]
        se = [hw[k]["right_sector"]["right_sector_se"] if k in hw else 0 for k in keys]
        b = next(iter(hw.values()))
        ax.bar(np.arange(len(keys)) + len(arms) * w, ys, w, yerr=se, color="m", hatch="//", edgecolor="k", lw=0.5,
               label=f"{b['backend']} (job {b['job'][:8]})")
    arms = arms + (["hw"] if hw else [])
    ax.set_xticks(np.arange(len(keys)) + (len(arms) - 1) * w / 2)
    ax.set_xticklabels(keys)
    ax.set_ylabel("fraction of samples with (5, 5) electrons")
    ax.set_yscale("log")
    ax.set_ylim(top=3)
    ax.legend(fontsize=7, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(out / "right_sector_fraction.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
