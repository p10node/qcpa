"""Run experiment 38's kicked-Ising circuits on an IBM Quantum device (README §5.8, docs/05 §3).

The 21-qubit heavy-hex patch is a sub-graph of every IBM heavy-hex processor, so a perfect (SWAP-free) layout exists;
the script refuses to submit if the transpiler inserted a SWAP. One SamplerV2 job carries every circuit:
θ_h ∈ --thetas × steps ∈ --steps, plus a globally folded copy (scale 3, barriers between the folds so the compiler
cannot cancel C†C) of the --zne-step circuit for two-point ZNE. Observables are computed from the counts exactly as
in run.py (⟨Z_b⟩, ⟨Z_b Z_c⟩, M) and compared with the exact statevector values in results/results.json and with the
simulated device of §5.5. Credentials come from the environment (QISKIT_IBM_TOKEN, optional QISKIT_IBM_INSTANCE);
nothing secret is written to disk.

    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py            # dry run: transpile + estimate
    uv run --with 'qiskit-ibm-runtime>=0.40' python scripts/hardware_run_ibm.py --submit   # submit one job and wait
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qcore import Circuit
from qcore.providers.aer import to_qiskit
from qcore.backend import counts_reverse_keys
from ising_dynamics.lattices import heavy_hex
from ising_dynamics.circuits import kicked_ising_step, repeat
from ising_dynamics.noisy import inverse_gate

ROOT = Path(__file__).resolve().parents[1]


def observables_from_counts(counts: dict[str, int], lat) -> dict:
    """counts keyed by qubit-ordered bitstrings (s[q] = qubit q)."""
    shots = sum(counts.values())
    n = lat.n
    z = np.zeros(n)
    zz = 0.0
    i, j = lat.bulk_edge
    for s, c in counts.items():
        bits = (np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int64) - 48)
        z += c * (1 - 2 * bits)
        zz += c * (1 - 2 * (bits[i] ^ bits[j]))
    z /= shots
    zz /= shots
    zb = float(z[lat.bulk])
    return {"z_bulk": zb, "zz_bulk": float(zz), "m": float(z.mean()), "shots": shots,
            "se_z_bulk": math.sqrt(max(0.0, 1 - zb ** 2) / shots), "se_zz_bulk": math.sqrt(max(0.0, 1 - zz ** 2) / shots),
            "all_z": [float(v) for v in z]}


def pub_counts(pub) -> dict:
    """Counts of the single classical register of a PUB result, whatever qcore or measure_all named it."""
    data = pub.data
    for name in ("c", "meas"):
        if hasattr(data, name):
            return getattr(data, name).get_counts()
    vals = list(data.values()) if hasattr(data, "values") else list(vars(data).values())
    for v in vals:
        if hasattr(v, "get_counts"):
            return v.get_counts()
    raise KeyError(f"no bit register in {data!r}")


def folded_qiskit(c: Circuit, scale: int):
    """C (C† C)^k with barriers between the segments (to_qiskit of each segment, measured at the end)."""
    body = c.without_measurements()
    inv = Circuit(c.n_qubits, [inverse_gate(g) for g in reversed(body.gates)])
    qc = to_qiskit(body, with_measure=False)
    for _ in range((scale - 1) // 2):
        qc.barrier()
        qc.compose(to_qiskit(inv, with_measure=False), inplace=True)
        qc.barrier()
        qc.compose(to_qiskit(body, with_measure=False), inplace=True)
    qc.measure_all()
    return qc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default=None, help="device name; default: least busy operational device")
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.4, 0.8])
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--zne-step", type=int, default=20)
    ap.add_argument("--zne-scale", type=int, default=3)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--dd", action="store_true", help="enable dynamical decoupling (XY4) in the Sampler")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--job", default=None, help="analyse an already finished job id instead of submitting (read-only)")
    ap.add_argument("--no-wait", action="store_true", help="with --submit: return right after submission (analyse later with --job)")
    ap.add_argument("--out", default=str(ROOT / "results" / "hardware"))
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise SystemExit("set QISKIT_IBM_TOKEN (and optionally QISKIT_IBM_INSTANCE)")
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=os.environ.get("QISKIT_IBM_INSTANCE", "auto"))
    backend = svc.backend(args.backend) if args.backend else svc.least_busy(operational=True, simulator=False)
    usage0 = svc.usage()
    print(f"backend {backend.name} ({backend.num_qubits} q), pending {backend.status().pending_jobs}; "
          f"usage remaining {usage0.get('usage_remaining_seconds')} s of {usage0.get('usage_limit_seconds')}")

    lat = heavy_hex(1, 2)
    exact = json.loads((ROOT / "results" / "results.json").read_text())["metrics"]
    ki, ut = exact["kicked_ising"], exact["utility"]

    # ---- circuits (logical)
    items = []
    for th in args.thetas:
        step = kicked_ising_step(lat, th)
        for s in args.steps:
            items.append({"theta": th, "steps": s, "scale": 1, "qc": to_qiskit(repeat(step, s).copy().measure_all())})
        if args.zne_step in args.steps:
            items.append({"theta": th, "steps": args.zne_step, "scale": args.zne_scale,
                          "qc": folded_qiskit(repeat(step, args.zne_step), args.zne_scale)})

    # ---- transpile: deepest unfolded circuit first to fix a perfect layout, then everything onto that layout
    pm0 = generate_preset_pass_manager(optimization_level=args.opt_level, backend=backend, seed_transpiler=0)
    ref = max((it for it in items if it["scale"] == 1), key=lambda it: it["steps"])
    isa_ref = pm0.run(ref["qc"])
    phys = list(isa_ref.layout.final_index_layout())
    pm = generate_preset_pass_manager(optimization_level=args.opt_level, backend=backend, initial_layout=phys, seed_transpiler=0)
    twoq = {g for g in backend.target.operation_names if backend.target.operation_from_name(g).num_qubits == 2}
    for it in items:
        isa = pm.run(it["qc"])
        ops = isa.count_ops()
        it["isa"] = isa
        it["ops"] = {k: int(v) for k, v in ops.items()}
        it["n_2q"] = int(sum(v for k, v in ops.items() if k in twoq))
        it["swaps"] = int(ops.get("swap", 0))
        it["depth_2q"] = int(isa.depth(lambda inst: inst.operation.num_qubits == 2))
        try:
            it["duration_s"] = float(isa.estimate_duration(backend.target))
        except Exception:
            it["duration_s"] = None
        lay = list(isa.layout.final_index_layout())
        it["physical_qubits"] = lay
        print(f"θ={it['theta']:.1f} steps={it['steps']:2d} scale={it['scale']}: 2q gates {it['n_2q']:4d} (2q depth {it['depth_2q']}), "
              f"swaps {it['swaps']}, ops {dict(sorted(it['ops'].items()))}, duration {it['duration_s']}")
        if lay != phys:
            print("   layout differs from the reference layout:", lay)
    if any(it["swaps"] for it in items):
        raise SystemExit("SWAPs were inserted; the patch is not embedded perfectly — not submitting")
    est = sum((it["duration_s"] or 0) * args.shots for it in items)
    print(f"physical qubits {phys}; estimated circuit time {est:.1f} s for {args.shots} shots × {len(items)} circuits (+ reset/readout/overheads)")

    # ---- calibration snapshot for the used qubits
    cal = {}
    try:
        props = backend.properties()
        ro = [props.readout_error(q) for q in phys]
        t1 = [props.t1(q) for q in phys]; t2 = [props.t2(q) for q in phys]
        errs2q = []
        for g in props.gates:
            if len(g.qubits) == 2 and all(q in phys for q in g.qubits):
                e = next((p.value for p in g.parameters if p.name == "gate_error"), None)
                if e is not None:
                    errs2q.append((g.gate, list(g.qubits), e))
        cal = {"readout_error_median": float(np.median(ro)), "readout_error_max": float(max(ro)),
               "t1_median_us": float(np.median(t1) * 1e6), "t2_median_us": float(np.median(t2) * 1e6),
               "two_qubit_error_median": float(np.median([e for _, _, e in errs2q])) if errs2q else None,
               "two_qubit_error_max": float(max(e for _, _, e in errs2q)) if errs2q else None,
               "two_qubit_gates_on_patch": len(errs2q), "last_update": str(props.last_update_date)}
        print("calibration:", json.dumps(cal))
    except Exception as e:
        print("calibration unavailable:", repr(e)[:120])

    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "backend": backend.name, "shots": args.shots,
              "opt_level": args.opt_level, "dynamical_decoupling": args.dd, "physical_qubits": phys, "calibration": cal,
              "lattice": lat.name, "bulk": lat.bulk, "bulk_edge": list(lat.bulk_edge), "usage_before": usage0,
              "circuits": [{k: v for k, v in it.items() if k not in ("qc", "isa")} for it in items]}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if not args.submit and not args.job:
        (out / "dry_run.json").write_text(json.dumps(record, indent=1, default=str))
        print("dry run only; pass --submit to run on the device")
        return

    t0 = time.perf_counter()
    if args.job:                                   # read-only: fetch a job the user already ran
        job = svc.job(args.job)
        print("job", job.job_id(), "status", job.status(), "created", getattr(job, "creation_date", None))
        res = job.result()
    else:                                          # ---- one job
        sampler = SamplerV2(mode=backend)
        sampler.options.default_shots = args.shots
        if args.dd:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XY4"
        job = sampler.run([it["isa"] for it in items])
        print("job", job.job_id(), "submitted" + ("" if args.no_wait else "; waiting …"))
        if args.no_wait:
            record["job_id"] = job.job_id()
            (out / f"ibm_pending_{job.job_id()}.json").write_text(json.dumps(record, indent=1, default=str))
            print(f"pending record written; analyse later with --job {job.job_id()}" + (" --dd" if args.dd else ""))
            return
        res = job.result()
    wall = time.perf_counter() - t0
    try:
        metrics = job.metrics()
        qpu_s = (metrics.get("usage") or {}).get("quantum_seconds")
        if qpu_s is None:
            qpu_s = metrics.get("qiskit_version") and None
    except Exception:
        metrics, qpu_s = {}, None
    usage1 = svc.usage()
    print(f"done in {wall:.0f} s wall; quantum seconds {qpu_s}; usage remaining {usage1.get('usage_remaining_seconds')} s")

    rows = []
    for it, pub in zip(items, res):
        counts = counts_reverse_keys(pub_counts(pub))
        o = observables_from_counts(counts, lat)
        th, s = it["theta"], it["steps"]
        ex = {k: ki["per_theta"][f"{th:.4f}"]["exact"][k][s - 1] for k in ("z_bulk", "m", "zz_bulk")}
        row = {"theta": th, "steps": s, "scale": it["scale"], "n_2q": it["n_2q"], "depth_2q": it["depth_2q"],
               "device": o, "exact": ex, "err_z_bulk": abs(o["z_bulk"] - ex["z_bulk"]), "err_m": abs(o["m"] - ex["m"]),
               "err_zz_bulk": abs(o["zz_bulk"] - ex["zz_bulk"]), "counts": counts}
        sim = ut["per_theta"].get(f"{th:.4f}", {}).get("noisy", {})
        row["simulated_device"] = {p: {"z_bulk": v[str(s)]["z_bulk"], "err_z_bulk": v[str(s)]["err_z_bulk"]} for p, v in sim.items() if str(s) in v}
        rows.append(row)
        print(f"θ={th:.1f} steps={s:2d} scale={it['scale']}: device ⟨Z_b⟩ = {o['z_bulk']:+.4f} ± {o['se_z_bulk']:.4f}  exact {ex['z_bulk']:+.4f}  "
              f"|Δ| = {row['err_z_bulk']:.4f}   M {o['m']:+.4f} (exact {ex['m']:+.4f})   ZZ {o['zz_bulk']:+.4f} (exact {ex['zz_bulk']:+.4f})")
    # two-point ZNE
    zne = {}
    for th in args.thetas:
        base = next((r for r in rows if r["theta"] == th and r["steps"] == args.zne_step and r["scale"] == 1), None)
        fold = next((r for r in rows if r["theta"] == th and r["steps"] == args.zne_step and r["scale"] == args.zne_scale), None)
        if base and fold:
            s1, s3 = 1, args.zne_scale
            w1, w3 = s3 / (s3 - s1), -s1 / (s3 - s1)
            est = w1 * base["device"]["z_bulk"] + w3 * fold["device"]["z_bulk"]
            se = math.sqrt((w1 * base["device"]["se_z_bulk"]) ** 2 + (w3 * fold["device"]["se_z_bulk"]) ** 2)
            zne[f"{th:.4f}"] = {"z_bulk": est, "se_z_bulk": se, "err_z_bulk": abs(est - base["exact"]["z_bulk"]),
                                "raw": base["device"]["z_bulk"], "folded": fold["device"]["z_bulk"]}
            print(f"θ={th:.1f} ZNE({s1},{s3}) at step {args.zne_step}: {est:+.4f} ± {se:.4f}, |Δ| = {zne[f'{th:.4f}']['err_z_bulk']:.4f} (raw {base['device']['z_bulk']:+.4f}, folded {fold['device']['z_bulk']:+.4f})")
    record.update({"job_id": job.job_id(), "wall_s": wall, "quantum_seconds": qpu_s, "job_metrics": metrics,
                   "usage_after": usage1, "rows": rows, "zne": zne})
    path = out / f"ibm_{backend.name}_{job.job_id()}.json"
    path.write_text(json.dumps(record, indent=1, default=str))
    print("written", path)


if __name__ == "__main__":
    main()
