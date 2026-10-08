"""Experiment 40 on IBM Quantum hardware: GHZ states on n = 8 … 100+ qubits of a Heron path, prepared by
(A) the unitary CX ladder, (B) a constant-depth dynamic circuit (mid-circuit measurement + `if_test` feed-forward)
and (C) the same dynamic circuit with the Pauli frame applied in software; scored against Stim's exact stabilizer
prediction and a calibration-derived Stim noise model (qcore.hwjob batch harness; see scripts/HARDWARE.md).

What runs (default = one job, 30 circuits × 4 000 shots)
    The longest SWAP-free path of the backend graph after dropping calibration outliers (src/dynamic_entanglement/
    path.py: branch-and-bound DFS + local search; lenient rule = couplers with 2q error ≥ max(0.05, 10× median) incl.
    the "broken" 1.0 ones, qubits with readout ≥ max(0.10, 10× median) or T1/T2 < 0.1× median). For each size
    n ∈ {8, 16, 32, 64, 100} (clipped to the path) the best contiguous window of n qubits (Σ CZ + readout error);
    on that window A, B, C × {Z readout, X readout}: 5 × 3 × 2 = 30 circuits. Circuits are written on explicit
    physical qubits and transpiled at --opt-level 1 (default here), which keeps that layout (TrivialLayout is
    perfect); the harness still refuses any SWAP.
    --full adds: parity oscillations at n = 8 for A and B (9 phases each; C cannot defer its frame through a non-Pauli
    basis), n = 128 if the path allows (it does not on fake_fez once broken couplers are dropped), and two readout-
    calibration circuits (|0…0⟩, |1…1⟩ on the whole path) used for readout mitigation.
Metrics (analyse; ± = shot bootstrap SE, CIs = 95 % percentile)
    per (n, protocol): every ⟨Z_i Z_i+1⟩, P(0…0)+P(1…1), ⟨X^⊗n⟩, the Tóth–Gühne generator bound F_TG, the two-setting
    bound F_pop = P_Z − (1 − ⟨X^⊗n⟩)/2 (F_pop > 1/2 ⇔ the GHZ witness certifies genuine n-partite entanglement), raw and
    readout-mitigated (tensor-product model: calibration circuits if present, else the backend's readout errors);
    Stim exact value (1 for every generator) and the Stim noise-model prediction on the qubits actually used (with the
    feed-forward latency --t-ff-us and with 0); B − C, B − A, C − A differences ± SE (B − C = cost of real
    feed-forward); the feed-forward contrast (⟨ZZ⟩ across a corrected block's boundary when its condition was 1 vs 0);
    mid-circuit bit means; parity-oscillation coherence C and F_po = (P_Z + C)/2 (with --full); durations.
Local rehearsal (fake backends, --submit)
    The harness's automatic Aer method cannot hold 32+ noisy qubits, so this script routes the fake-backend sampler
    through Aer `matrix_product_state` (GHZ has bond dimension 2) and schedules the ISA circuit with explicit delays so
    that Aer's relaxation noise acts on idle qubits (job.LocalMPSSampler; --rehearsal-no-idle to skip). Feed-forward
    latency is not modelled there (B ≈ C by construction).

    uv run python scripts/hardware_run_ibm.py --backend fake:fez                                # dry run
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --submit --shots 1000          # local rehearsal
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez            # real dry run
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait
    QISKIT_IBM_TOKEN=... uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB_ID> [--path …]
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qcore.hwjob import run_cli                                                         # noqa: E402

from dynamic_entanglement.analysis import (ReadoutModel, counts_to_arrays, cz_depth, feedforward_latency_estimate,  # noqa: E402
                                           ff_contrast, mid_bit_stats, parity_oscillation, phase_row_stats, readout_from_cal_counts,
                                           split, strip_private, summarise_circuit_pair)
from dynamic_entanglement.circuits import PROTOCOLS, SHORT, make_plan, without_frame   # noqa: E402
from dynamic_entanglement.job import (DEFAULT_SIZES, LENIENT, JobConfig, build_items, counts_of,  # noqa: E402
                                      install_local_sampler, positions_physical)
from dynamic_entanglement.noise import Calibration, plan_duration                       # noqa: E402
from dynamic_entanglement.path import qubit_calibration                                 # noqa: E402
from dynamic_entanglement.predict import stim_predict                                  # noqa: E402

NAME = "exp40-dynamic-ghz"


def extra(ap):
    ap.set_defaults(opt_level=1)                 # keeps the explicit path; level 3 (VF2Layout) would move it
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="GHZ sizes (clipped to the path)")
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--full", action="store_true",
                    help="add parity oscillations at n = 8 (A, B), n = 128 if the path allows, readout calibration")
    ap.add_argument("--parity-n", type=int, nargs="*", default=None, help="parity-oscillation sizes (n ≤ 10)")
    ap.add_argument("--readout-cal", action="store_true", help="add |0…0⟩ / |1…1⟩ calibration circuits on the path")
    ap.add_argument("--reuse", choices=["reset", "frame"], default="reset",
                    help="fusion-qubit reuse: reset + re-attach (default) or no reset, outcome folded into the frame")
    ap.add_argument("--ladder", choices=["centre", "end"], default="centre", help="unitary baseline ladder")
    ap.add_argument("--t-ff-us", type=float, default=1.0, help="feed-forward latency assumed by the Stim model")
    ap.add_argument("--path", type=int, nargs="+", default=None, help="pin the physical path instead of searching")
    ap.add_argument("--max-path", type=int, default=None, help="cap the path length")
    ap.add_argument("--no-outliers", action="store_true", help="search the full coupling graph (broken couplers too)")
    ap.add_argument("--path-budget", type=int, default=20_000, help="branch-and-bound expansions per search run")
    ap.add_argument("--dyn-cost", type=float, default=1.25,
                    help="QPU-time multiplier for circuits with mid-circuit measurement (budgeting assumption)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--stim-shots", type=int, default=20_000, help="shots of the Stim noise-model prediction")
    ap.add_argument("--rehearsal-no-idle", action="store_true",
                    help="fake --submit: do not schedule delays (no idle relaxation in the local Aer model)")


def job_config(args) -> JobConfig:
    full = bool(args.full)
    return JobConfig(sizes=list(args.sizes), protocols=tuple(args.protocols), reuse=args.reuse, ladder=args.ladder,
                     parity_sizes=list(args.parity_n) if args.parity_n is not None else ([8] if full else []),
                     readout_cal=bool(args.readout_cal or full), extra_sizes=[128] if full else [],
                     outlier=dict(LENIENT), no_outliers=bool(args.no_outliers), pinned_path=args.path,
                     max_path=args.max_path, path_budget=args.path_budget, dyn_cost=args.dyn_cost)


def build(args):
    if args.hw_fake and args.submit:
        install_local_sampler(seed=args.seed, schedule=not args.rehearsal_no_idle)
        print(f"[{NAME}] local rehearsal: Aer matrix_product_state + fake-backend noise"
              + ("" if args.rehearsal_no_idle else " + idle relaxation on scheduled delays") + "; no feed-forward latency")
    cfg = job_config(args)
    t0 = time.perf_counter()
    items, info = build_items(args.hw_backend, cfg)
    args.job_cfg, args.build_info = cfg, info
    print(f"[{NAME}] path {info['path_len']} qubits (found {info['path_len_found']}; dropped {len(info['dropped_qubits'])} "
          f"qubits, {len(info['dropped_edges'])} couplers; search {info['search_s']} s); sizes {info['sizes']}; "
          f"{len(items)} circuits; build {time.perf_counter() - t0:.1f} s")
    if args.path is None:
        print(f"[{NAME}] to re-analyse later with the same qubits: --path {' '.join(map(str, info['path']))}")
    return items


# ----------------------------------------------------------------------------- analyse
def _diff(a: dict, b: dict, key: str) -> dict:
    se = math.hypot(a[f"{key}_se"], b[f"{key}_se"])
    d = a[key] - b[key]
    return {"diff": d, "se": se, "z": d / se if se > 0 else None}


def analyse(items, args) -> dict:
    be = args.hw_backend
    cfg = getattr(args, "job_cfg", None) or job_config(args)
    t_ff = args.t_ff_us * 1e-6
    ro_target = qubit_calibration(be)["readout"]
    by = {}
    for it in items:
        m = it.meta
        if m["kind"] == "ghz":
            by.setdefault(("ghz", m["n"], m["protocol"]), {})[m["basis"]] = it
        elif m["kind"] == "parity":
            by.setdefault(("parity", m["n"], m["protocol"]), {})[m["j"]] = it
        else:
            by.setdefault(("readout",), {})[m["prep"]] = it
    ro_cal = None
    if ("readout",) in by and len(by[("readout",)]) == 2:
        c0, c1 = by[("readout",)][0], by[("readout",)][1]
        path_phys = positions_physical(c0)
        rm = readout_from_cal_counts(c0.counts, c1.counts, list(range(len(path_phys))))
        ro_cal = {q: (a, b) for q, a, b in zip(path_phys, rm.a, rm.b)}

    def ro_model(phys):
        if ro_cal and all(q in ro_cal for q in phys):
            return ReadoutModel(np.array([ro_cal[q][0] for q in phys]), np.array([ro_cal[q][1] for q in phys]),
                                "calibration circuits")
        return ReadoutModel.symmetric(ro_target[phys], "backend target (symmetric)")

    rows, pz_boot = {}, {}
    sizes = sorted({k[1] for k in by if k[0] == "ghz"})
    for n in sizes:
        for proto in PROTOCOLS:
            g = by.get(("ghz", n, proto))
            if not g or set(g) != {"Z", "X"}:
                continue
            itz, itx = g["Z"], g["X"]
            plan = make_plan(n, proto, reuse=itz.meta["reuse"], ladder=itz.meta["ladder"])
            phys = positions_physical(itz)
            ro = ro_model(phys)
            fid = summarise_circuit_pair(plan, counts_of(itz), counts_of(itx), ro, args.n_boot, args.seed)
            pz_boot[(n, proto)] = fid["raw"]["_boot_pz"]
            cal = Calibration.from_backend(be, phys)
            pred = stim_predict(plan, cal, args.stim_shots, args.seed + n, t_ff, mitigate=True, n_boot=100)
            row = {"n": n, "protocol": proto, "label_z": itz.label, "label_x": itx.label, "shots": [itz.shots, itx.shots],
                   "physical_qubits": phys, "n_2q": itz.n_2q, "cz_depth": cz_depth(itz.isa) if itz.isa is not None else None,
                   "n_mid": plan.n_mid, "n_if_test": plan.n_ff,
                   "duration_us_harness": None if itz.duration_s is None else itz.duration_s * 1e6,
                   "duration_us_model": plan_duration(plan, cal, t_ff) * 1e6,
                   "readout_model": ro.source, "measured": strip_private(fid),
                   "exact": {"zz_each": 1.0, "x_all": 1.0, "F": 1.0},
                   "stim_model": {"t_ff_us": args.t_ff_us, **{k: {kk: pred[k][kk] for kk in
                                  ("F_TG", "F_pop", "zz_mean", "p_z", "x_all", "F_pop_se")} for k in ("raw", "mit")}},
                   "calibration_on_qubits": cal.summary(),
                   # per position (path order), so that a later offline re-analysis needs no backend access
                   "calibration_per_qubit": {"e_ro": cal.e_ro.tolist(), "e_sx": cal.e_sx.tolist(),
                                             "t1_us": (cal.t1 * 1e6).tolist(), "t2_us": (cal.t2 * 1e6).tolist(),
                                             "e_cz": cal.e_cz.tolist()}}
            if proto == "dynamic":
                p0 = stim_predict(plan, cal, args.stim_shots, args.seed + n, 0.0, mitigate=False, n_boot=100)
                row["stim_model_tff0"] = {kk: p0["raw"][kk] for kk in ("F_TG", "F_pop", "zz_mean", "p_z", "x_all")}
            if proto == "deferred":                   # control: ignore the mid-circuit outcomes (no frame)
                nf = summarise_circuit_pair(without_frame(plan), counts_of(itz), counts_of(itx), None, 100, args.seed)
                row["control_no_frame"] = {k: nf["raw"][k] for k in ("F_pop", "F_pop_se", "zz_mean", "p_z", "x_all")}
            if proto != "unitary":
                dyn = make_plan(n, "dynamic", reuse=itz.meta["reuse"])
                row["ff_contrast"] = ff_contrast(counts_of(itz), dyn, deferred=proto == "deferred")
                row["mid_bits"] = mid_bit_stats(counts_of(itz), plan.n_mid)
            raw = row["measured"]["raw"]
            row["z_vs_model_F_pop"] = (raw["F_pop"] - pred["raw"]["F_pop"]) / math.hypot(raw["F_pop_se"], pred["raw"]["F_pop_se"])
            rows[f"{proto}_n{n}"] = row
    comps = {}
    for n in sizes:
        r = {p: rows.get(f"{p}_n{n}") for p in PROTOCOLS}
        c = {}
        for a, b, nm in (("dynamic", "deferred", "B-C"), ("dynamic", "unitary", "B-A"), ("deferred", "unitary", "C-A")):
            if r[a] and r[b]:
                c[nm] = {v: {k: _diff(r[a]["measured"][v], r[b]["measured"][v], k) for k in ("F_pop", "x_all", "p_z")}
                         for v in r[a]["measured"] if v in r[b]["measured"]}
        if r["dynamic"] and r["deferred"] and r["dynamic"]["physical_qubits"] == r["deferred"]["physical_qubits"]:
            try:                                       # t_ff from ⟨X^⊗n⟩_C / ⟨X^⊗n⟩_B and the qubits' T2
                cal = Calibration.from_backend(be, r["dynamic"]["physical_qubits"])
                b, d = r["dynamic"]["measured"]["raw"], r["deferred"]["measured"]["raw"]
                c["t_ff_estimate"] = feedforward_latency_estimate(b["x_all"], b["x_all_se"], d["x_all"], d["x_all_se"], cal.t2)
            except Exception as e:                     # never lose a device run to a derived number
                c["t_ff_estimate"] = {"unavailable": repr(e)[:120]}
        comps[str(n)] = c
    parity = {}
    for key, d in by.items():
        if key[0] != "parity":
            continue
        _, n, proto = key
        js = sorted(d)
        plan = make_plan(n, proto, reuse=d[js[0]].meta["reuse"], ladder=d[js[0]].meta["ladder"])
        rows_ph = []
        for j in js:
            U, c = counts_to_arrays(counts_of(d[j]))
            _, fin = split(U, plan.n_mid)
            rows_ph.append((phase_row_stats(fin, plan), c))
        pz_row = rows.get(f"{proto}_n{n}")
        pz = pz_row["measured"]["raw"]["p_z"] if pz_row else None
        po = parity_oscillation(rows_ph, [d[j].meta["phi"] for j in js], n, pz if pz is not None else 0.0,
                                pz_boot.get((n, proto)), args.n_boot, args.seed)
        if pz is None:
            po["F_po"] = po["F_po_se"] = po["F_po_ci95"] = None
        if pz_row:
            po["F_pop_same_n"] = pz_row["measured"]["raw"]["F_pop"]
        parity[f"{proto}_n{n}"] = po

    # ---- printout
    print(f"\n[{NAME}] GHZ fidelity bounds (raw | readout-mitigated); model = Stim + calibration on the same qubits")
    print(f"  {'circuit':14s} {'CZ':>4s} {'dCZ':>4s} {'mid':>4s} {'dur µs':>7s} {'<ZZ>':>6s} {'P_Z':>6s} {'<X^n>':>7s} "
          f"{'F_TG':>7s} {'F_pop ± SE':>14s} {'model':>7s} {'F_pop mit':>10s} {'model':>7s}")
    for k, r in rows.items():
        m, mm = r["measured"]["raw"], r["measured"].get("mit", {})
        dur = r["duration_us_harness"] or r["duration_us_model"]
        print(f"  {SHORT[r['protocol']] + ' ' + k:14s} {r['n_2q']:4d} {str(r['cz_depth']):>4s} {r['n_mid']:4d} {dur:7.2f} "
              f"{m['zz_mean']:6.3f} {m['p_z']:6.3f} {m['x_all']:7.3f} {m['F_TG']:7.3f} {m['F_pop']:7.3f} ± {m['F_pop_se']:.3f} "
              f"{r['stim_model']['raw']['F_pop']:7.3f} {mm.get('F_pop', float('nan')):10.3f} {r['stim_model']['mit']['F_pop']:7.3f}")
    for n, c in comps.items():
        for nm, v in c.items():
            if nm == "t_ff_estimate":
                continue
            d = v["raw"]["F_pop"]
            print(f"  n = {n:>3s}  {nm}: ΔF_pop = {d['diff']:+.3f} ± {d['se']:.3f}   Δ<X^n> = {v['raw']['x_all']['diff']:+.3f} "
                  f"± {v['raw']['x_all']['se']:.3f}")
    for n, c in comps.items():
        t = c.get("t_ff_estimate")
        if t and "t_ff_us" in t:
            print(f"  n = {n:>3s}  feed-forward latency from ln(<X^n>_C / <X^n>_B) / Σ 1/T2: {t['t_ff_us']:+.2f} ± {t['t_ff_se_us']:.2f} µs"
                  f"  (model assumes {args.t_ff_us} µs; the local rehearsal has none)")
    for k, r in rows.items():
        if r.get("ff_contrast"):
            f = r["ff_contrast"]
            print(f"  {k:14s} feed-forward contrast <ZZ>_c0 − <ZZ>_c1 = {f['contrast']:+.4f} ± {f['contrast_se']:.4f}; "
                  f"mid bits mean {r['mid_bits']['mean']:.3f}")
    for k, po in parity.items():
        print(f"  parity oscillation {k}: C = {po['C']:.3f} ± {po['C_se']:.3f}, F_po = "
              + (f"{po['F_po']:.3f} ± {po['F_po_se']:.3f}" if po["F_po"] is not None else "n/a (no Z circuit at this n)")
              + (f" (F_pop at same n {po['F_pop_same_n']:.3f})" if "F_pop_same_n" in po else ""))
    gme = {k: r["measured"]["raw"]["gme_certified_2se"] for k, r in rows.items()}
    gme_mit = {k: r["measured"].get("mit", {}).get("gme_certified_2se") for k, r in rows.items()}
    print(f"  GME certified (F_pop − 2 SE > 1/2), raw: {[k for k, v in gme.items() if v]}; mitigated: "
          f"{[k for k, v in gme_mit.items() if v]}")
    info = getattr(args, "build_info", None) or {}
    return {"config": {**{k: v for k, v in info.items() if k not in ("search_log",)}, "t_ff_us": args.t_ff_us,
                       "n_boot": args.n_boot, "stim_shots": args.stim_shots},
            "per_circuit_pair": rows, "comparisons": comps, "parity_oscillations": parity,
            "readout_calibration": None if ro_cal is None else {str(q): v for q, v in ro_cal.items()},
            "gme_certified_raw": gme, "gme_certified_mitigated": gme_mit}


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000, description=__doc__.split("\n")[0])
