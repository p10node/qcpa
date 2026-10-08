"""Hardware plan (build / analyse for qcore.hwjob.run_cli), shared with run.py.

Default plan = one SamplerV2 job: n ∈ {20, 40} × p ∈ {0, 0.1, 0.3} × T ∈ {4, 8, 16}, one realisation each = 18
dynamic circuits × 4 000 shots. `--full`: p ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}, two realisations per point (72).
Each circuit is written directly on the physical chain (a backend.num_qubits-wide QuantumCircuit; the harness pins
the trivial layout and refuses SWAPs). meta["cost_factor"] = 1 + 0.3 × (number of mid-circuit measurement layers):
an ASSUMPTION — no measured QPU-time number for mid-circuit measurement layers exists in this repository; 0.3 per
layer is deliberately conservative (a layer adds ≈ 3 µs to a ≈ 350 µs shot, which alone would be ≈ 1 %).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .analysis import analyse_circuits
from .context import state_metrics
from .device import T_EXTRA, calibration_from_backend, chain_summary, choose_chain, coupling_graph, sub_chain
from .model import make_spec, to_qiskit
from .noise import local_sampler_factory
from .replay import compile_affine

NAME = "exp49-clifford-mipt"
DEFAULT = {"n": [20, 40], "p": [0.0, 0.1, 0.3], "T": [4, 8, 16], "reals": 1}
FULL = {"n": [20, 40], "p": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5], "T": [4, 8, 16], "reals": 2}


def add_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n", type=int, nargs="+", default=None, help="chain lengths (default 20 40)")
    p.add_argument("--p", type=float, nargs="+", default=None, help="measurement probabilities (default 0 0.1 0.3)")
    p.add_argument("--T", type=int, nargs="+", default=None, help="depths in layers (default 4 8 16)")
    p.add_argument("--reals", type=int, default=None, help="realisations per point (default 1; --full 2)")
    p.add_argument("--full", action="store_true", help="p ∈ {0, .05, .1, .2, .3, .5}, 2 realisations (72 circuits)")
    p.add_argument("--circuit-seed", type=int, default=0, help="seed of the circuit family (independent of --seed)")
    p.add_argument("--chain", type=int, nargs="+", default=None, help="pin the physical chain (n_max qubits)")
    p.add_argument("--path-expansions", type=int, default=20_000)
    p.add_argument("--t-extra-us", type=float, default=T_EXTRA * 1e6, help="idle added to t_meas per mid-circuit layer")
    p.add_argument("--cost-per-meas-layer", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=200)


def plan(args) -> dict:
    base = FULL if getattr(args, "full", False) else DEFAULT
    return {"n": sorted(args.n or base["n"]), "p": list(args.p if args.p is not None else base["p"]),
            "T": sorted(args.T or base["T"]), "reals": args.reals or base["reals"]}


def _pending_chain(args) -> list[int] | None:
    if not getattr(args, "job", None):
        return None
    f = Path(args.out) / f"{NAME}_pending_{args.job}.json"
    if not f.exists():
        return None
    rec = json.loads(f.read_text())
    best = max(rec["items"], key=lambda it: it["meta"].get("n", 0))
    return best["meta"].get("chain_full") or best["meta"].get("chain")


def build(args):
    from qcore.hwjob import Item
    be = args.hw_backend
    pl = plan(args)
    nmax = max(pl["n"])
    t0 = time.perf_counter()
    cal = calibration_from_backend(be)
    pinned = args.chain or _pending_chain(args)
    if pinned:
        G = coupling_graph(be)
        chain = list(pinned)[:nmax]
        if len(chain) < nmax or not all(G.has_edge(chain[i], chain[i + 1]) for i in range(nmax - 1)):
            raise SystemExit("--chain / pending chain is not a path of n_max qubits on this backend")
        info = {"chain": chain, "pinned": True}
    else:
        info = choose_chain(be, cal, nmax, args.path_expansions, args.t_extra_us * 1e-6)
    chain = info["chain"]
    args.mipt = {"plan": pl, "chain": info, "calibration_source": cal.source,
                 "chain_calibration": {str(n): chain_summary(cal, sub_chain(chain, n), args.t_extra_us * 1e-6) for n in pl["n"]},
                 "layout_s": round(time.perf_counter() - t0, 3), "t_extra_us": args.t_extra_us}
    args.mipt_cal = cal
    print(f"[{NAME}] chain of {nmax} qubits ({'pinned' if info.get('pinned') else 'outlier level ' + str(info['outlier_level'])}, "
          f"{args.mipt['layout_s']} s): {chain}")
    items = []
    for n in pl["n"]:
        phys = sub_chain(chain, n)
        for p in pl["p"]:
            for T in pl["T"]:
                for r in range(pl["reals"]):
                    spec = make_spec(n, p, T, seed=args.circuit_seed, real=r)
                    aff = compile_affine(spec)
                    ctx = state_metrics(spec)
                    qc = to_qiskit(spec, phys, be.num_qubits)
                    L = spec.n_meas_layers
                    it = Item(label=spec.label, circuit=qc,
                              meta={"final_register": "fin", "layout_group": f"chain{n}",
                                    "cost_factor": round(1 + args.cost_per_meas_layer * L, 3),
                                    "n": n, "p": p, "T": T, "real": r, "circuit_seed": args.circuit_seed,
                                    "chain": phys, "chain_full": chain if n == nmax else None,
                                    "registers": [[name, qs] for name, qs in spec.registers()],
                                    "n_mid": spec.n_mid, "n_meas_layers": L, "n_cz": spec.n_cz},
                              exact={"n_det_final": int(aff.det_final.sum()), "det_fraction": ctx["det_fraction"],
                                     "S_half": ctx["S_half"], "n_det_mid": int(len(aff.mid_det_idx)),
                                     "n_random_mid": int(aff.random[: aff.n_mid].sum()),
                                     "record_entropy_bits": int(aff.random.sum()),
                                     "n_detectors": int(len(aff.mid_det_idx) + aff.det_final.sum()),
                                     "ideal_det_final_accuracy": 1.0, "ideal_mid_inconsistent_rate": 0.0})
                    it._spec, it._aff = spec, aff
                    items.append(it)
    return items


def analyse(items, args) -> dict:
    cal = getattr(args, "mipt_cal", None) or calibration_from_backend(args.hw_backend)
    circs = []
    for it in items:
        spec, aff = it._spec, it._aff
        counts = it.joint if it.joint is not None else it.counts
        circs.append({"label": it.label, "spec": spec, "aff": aff, "isa": it.isa, "counts": counts, "phys": it.meta["chain"]})
        if it.physical_qubits and sorted(it.physical_qubits) != sorted(it.meta["chain"]):
            print(f"  WARNING {it.label}: transpiled onto {it.physical_qubits}, built for {it.meta['chain']}")
    t0 = time.perf_counter()
    m = analyse_circuits(circs, cal, args.t_extra_us * 1e-6, n_boot=args.n_boot, seed=args.seed)
    m["config"] = args.mipt
    m["analysis_s"] = round(time.perf_counter() - t0, 2)
    print_summary(m)
    return m


def _f(x, d=3):
    return "  –  " if x is None else f"{x:.{d}f}"


def print_summary(m: dict) -> None:
    print(f"\n[{NAME}] deterministic final bits and mid-circuit inconsistencies (device or rehearsal vs calibration model)")
    print(f"  {'circuit':18s} {'det':>4s} {'acc':>7s} {'±shot':>6s} {'model':>7s} {'z':>6s} {'mid inc':>8s} {'model':>7s} "
          f"{'P(cons)':>8s} {'χ²/dof unif (vs readout model)':>12s}")
    for r in m["per_circuit"]:
        d, mi, mo = r["det_final"], r["mid_inconsistent"], r.get("model") or {}
        u = r["uniformity"]
        print(f"  {r['label']:18s} {r['n_det_final']:4d} {_f(d['accuracy'] if d else None, 4):>7s} "
              f"{_f(d['shot_se'] if d else None, 4):>6s} {_f(mo.get('det_final_accuracy'), 4):>7s} "
              f"{_f(mo.get('z_det_final'), 1):>6s} {_f(mi['rate'] if mi else None, 4):>8s} "
              f"{_f(mo.get('mid_inconsistent_rate'), 4):>7s} {r['p_record_consistent']:8.4f} "
              f"{(u['chi2'] / u['dof']) if u['dof'] else float('nan'):6.2f}"
              + (f" ({u['chi2_vs_model'] / u['dof']:.2f})" if u.get('chi2_vs_model') is not None else ""))
    for p, a in m.get("age_decay", {}).items():
        f = a["fit"]
        print(f"  p = {p}: deterministic-bit error vs age {[round(x, 4) for x in a['rate']]} at ages {a['ages']}"
              + (f" → {f['err_per_layer']:.4f} per layer (A = {f['A']:.3f})" if f else ""))
    fit = m.get("fit")
    if fit:
        lam, ci = fit["lambda"], fit["lambda_ci95"]
        print(f"  DEM fit over {fit['n_detectors']} detectors / {fit['n_circuits']} circuits: "
              + ", ".join(f"λ_{k} = {v:.3f}" + (f" [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if k in ci else "") for k, v in lam.items())
              + (f"  (at bound: {fit['at_bound']})" if fit["at_bound"] else ""))
        imp, ici = fit["implied"], fit["implied_ci95"]
        print(f"  implied per-qubit error: gate layer {imp['gate_layer']:.2e}, measurement layer (idle) "
              f"{_f(imp['meas_layer_idle'], 4)}, readout {imp['readout']:.4f}; meas/gate ratio "
              f"{_f(imp['ratio_meas_over_gate'], 2)} {ici.get('ratio_meas_over_gate', '')}")


def _extra(p):
    add_options(p)


def run_cli_main():
    from qcore.hwjob import run_cli
    run_cli(NAME, build, analyse, extra=_extra, local_sampler=local_sampler_factory,
            description="exp49: Clifford measurement-induced dynamics on a device chain (qcore.hwjob)")
