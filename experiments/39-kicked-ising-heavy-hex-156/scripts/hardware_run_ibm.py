"""Experiment 39 on IBM hardware: the kicked-Ising utility circuit (Kim et al., Nature 618, 500 (2023)) on every usable
qubit of a 156-qubit Heron, with a classical referee attached to every circuit (qcore.hwjob; see scripts/HARDWARE.md).

What runs
    The device graph is read from the backend at build time (coupling map + target calibration): couplers whose CZ
    error exceeds max(0.025, 6 × median) and qubits whose readout error exceeds max(0.25, 10 × median) are dropped and
    the largest connected component is kept (fake_fez: 151 qubits, 164 couplers). Logical qubit i (reverse
    Cuthill-McKee order, MPS site i) sits on physical qubit phys[i]; circuits are written directly on the physical
    qubits (backend.num_qubits wide, ONE register "c" with bit i = logical qubit i), so no routing is needed and the
    harness refuses SWAPs; qcore.hwjob pins the trivial layout of a full-width circuit, so the graph stays on the
    calibrated qubits (checked in analyse). RZZ(−π/2) is written in its exact CZ form (one CZ + virtual RZ, at every
    optimisation level); the default optimisation level is 1 because level 3 deletes the θ_h = 0 control circuit. One Floquet step = RZZ(−π/2) on every coupler in three colour classes (3 CZ layers) then
    RX(θ_h) on every qubit, experiment 38's convention. Default: θ_h ∈ {0.4, 0.8, π/2} × k ∈ {5, 10, 20} plus a globally
    folded copy C(C†C) (scale 3, barriers between folds) of the θ_h = 0.8 circuits: 12 circuits × 4 000 shots
    ≈ 18 QPU s. --full: θ_h ∈ {0.2, 0.4, 0.6, 0.8, 1.0, 1.2, π/2} × k ∈ {2, 5, 10, 15, 20} + scale-3 folds of every
    non-Clifford θ_h + one θ_h = 0 control (20 steps of CZ layers on |0…0⟩, every Z string exactly +1): 66 circuits
    ≈ 97 QPU s.
    The labels carry the graph signature, and the graph is stored in the first item's meta: `--job ID` rebuilds the
    circuits from the pending record's graph (not from the live calibration, which may have changed).
Referees (in every Item's `exact`, computed at build time or read from run.py's cache results/referees_<sig>.json)
    class exact      — θ_h = π/2 (Clifford): Stim at any n; shallow points: light-cone statevector (≤ 24 qubits);
    class bounded    — sparse Pauli dynamics (smallest completed δ) and MPS χ ≤ 128 (RCM order) both available;
                       referee = SPD, uncertainty = |SPD − MPS| and the SPD δ-spread;
    class unreferenced — otherwise. Folded circuits share the referee of the unfolded circuit.
    Plus the calibration Pauli model's prediction for exactly this circuit (noisy SPD at full n), and for the
    Clifford circuits the exact Z-stabiliser checks (hexagon plaquettes, value ±1) measured from the same counts.
Observables (Z-basis counts): ⟨Z_b⟩ (bulk degree-3 qubit), M = mean ⟨Z_q⟩, a weight-10 Z string on a path through b,
    a weight-17 Z string on the BFS cluster around b; shot SEs; two-point ZNE for the folded pairs.
Local rehearsal
    Aer cannot run a noisy 151-qubit circuit, so a fake-backend --submit needs --sublattice N (the N qubits nearest the
    bulk qubit; N ≤ 10 runs as density matrices, every point then has an exact referee):
    uv run python scripts/hardware_run_ibm.py --backend fake:fez                                  # dry run
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --sublattice 10 --submit         # local rehearsal
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --submit --no-wait                # real device
    uv run python scripts/hardware_run_ibm.py --backend ibm_fez --job <JOB_ID>                    # analyse later
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qcore.hwjob import Item, run_cli  # noqa: E402

from kicked_ising_156.analysis import analyse_records  # noqa: E402
from kicked_ising_156.baseline import exp38_baseline  # noqa: E402
from kicked_ising_156.circuits import physical_circuit  # noqa: E402
from kicked_ising_156.device import ChipGraph, chip_graph, relocated, subgraph, summary  # noqa: E402
from kicked_ising_156.noise import n_sx  # noqa: E402
from kicked_ising_156.plan import (DEFAULT, FULL, build_bundle, bundle_covers, label, load_bundle, plan_points,  # noqa: E402
                                   point_exact, save_bundle)

NAME = "exp39-kicked-ising-156"
REP_DELAY_S = 250e-6                    # default repetition delay on Heron: the per-shot time a short circuit costs
FAST = {"spd_deltas_site": [1e-2, 3e-3, 1e-3], "spd_deltas_m": [1e-2, 3e-3], "spd_deltas_str": [1e-2, 1e-3],
        "mps_chis": [32], "mps_time_limit": 900.0, "spd_time_limit": 90.0, "lc_mps_chi": 128}
_STATE: dict = {}


def extra(ap):
    # optimisation level 1: the CZ form of RZZ(−π/2) compiles to one CZ at every level, and level 3 would delete the
    # diagonal-only θ_h = 0 control circuit (RemoveDiagonalGatesBeforeMeasure); qcore.hwjob pins the trivial layout of
    # a full-width circuit at every level, so the graph stays on the calibrated qubits either way (checked in analyse)
    ap.set_defaults(opt_level=1)
    ap.add_argument("--full", action="store_true", help="the --full plan (66 circuits ≈ 100 QPU s)")
    ap.add_argument("--thetas", type=float, nargs="+", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=None)
    ap.add_argument("--fold-thetas", type=float, nargs="*", default=None)
    ap.add_argument("--fold-scale", type=int, default=3)
    ap.add_argument("--sublattice", type=int, default=None,
                    help="restrict to the N qubits nearest the bulk qubit (local rehearsal; N ≤ 10 recommended)")
    ap.add_argument("--referee", choices=["auto", "fast", "none"], default="auto",
                    help="auto: run.py's cache if it covers the graph, else compute the fast set and cache it")
    ap.add_argument("--graph-json", default=None, help="reuse a recorded graph (a record's items[0].meta.graph)")
    ap.add_argument("--exclude-qubits", type=int, nargs="*", default=[], help="physical qubits to leave out")


def _plan(args) -> dict:
    base = FULL if args.full else DEFAULT
    return {"thetas": args.thetas or base["thetas"], "steps": args.steps or base["steps"],
            "fold_thetas": base["fold_thetas"] if args.fold_thetas is None else args.fold_thetas,
            "fold_scale": args.fold_scale, "control_zero": base["control_zero"] and args.thetas is None}


def _graph(args) -> ChipGraph:
    if args.job:
        pend = Path(args.out) / f"{NAME}_pending_{args.job}.json"
        if pend.exists():
            meta = json.loads(pend.read_text())["items"][0]["meta"]
            print(f"[{NAME}] --job: graph {meta['graph']['signature']} taken from {pend.name}")
            return ChipGraph.from_dict(meta["graph"])
        print(f"[{NAME}] WARNING: no pending record for job {args.job}; rebuilding the graph from the live calibration "
              "(the label check fails if it changed — then pass --graph-json)")
    if args.graph_json:
        d = json.loads(Path(args.graph_json).read_text())
        d = d["items"][0]["meta"]["graph"] if "items" in d else d
        return ChipGraph.from_dict(d)
    return chip_graph(args.hw_backend, exclude=args.exclude_qubits)


def _cost_factor(cg: ChipGraph, theta: float, k: int, scale: int) -> float:
    cal = cg.calib
    dur = k * scale * (3 * (cal.get("cz_duration") or 84e-9) + n_sx(theta) * (cal.get("sx_duration") or 24e-9)) \
        + (cal.get("measure_duration") or 1.6e-6)
    return round(1.0 + dur / REP_DELAY_S, 4)


def _bundle(cg: ChipGraph, points, args) -> dict:
    if args.referee == "none":
        return {"referees": {"per_theta": {}}, "mps": {}, "predictions": {}}
    sig = cg.signature()
    if cg.n <= 24:                                      # sub-lattice rehearsal: every light cone fits → all exact
        return build_bundle(cg, points, {"lc_max_qubits": 24, "spd_deltas_site": [1e-2, 1e-3], "spd_deltas_m": [1e-2, 3e-3],
                                         "spd_deltas_str": [1e-2, 1e-3], "ladder_k": 0, "lc_mps_chi": 0},
                            with_mps=False)
    for p in (ROOT / "results" / f"referees_{sig}.json", Path(args.out) / f"referees_{sig}.json"):
        b = load_bundle(p)
        if bundle_covers(b, points):
            print(f"[{NAME}] referees from {p} (graph {sig})")
            return b
    print(f"[{NAME}] computing the fast referee set for graph {sig} (Stim, light cone, SPD, MPS χ = 32; minutes) …")
    b = build_bundle(cg, points, FAST, with_mps=True)
    print(f"[{NAME}] cached in {save_bundle(b, Path(args.out) / f'referees_{sig}.json')}")
    return b


def build(args) -> list[Item]:
    backend = args.hw_backend
    cg = _graph(args)
    if args.sublattice:
        cg = subgraph(cg, args.sublattice)
    if args.hw_fake and args.submit and cg.n > 24:
        raise SystemExit(f"a local noisy rehearsal of {cg.n} qubits is not possible with Aer; add --sublattice 10")
    pl = _plan(args)
    points = plan_points(pl["thetas"], pl["steps"], pl["fold_thetas"], pl["fold_scale"], pl["control_zero"])
    bundle = _bundle(cg, points, args)
    sig = cg.signature()
    s = summary(cg)
    print(f"[{NAME}] graph {sig}: {cg.n} qubits, {len(cg.edges)} couplers (colour classes {s['colour_sizes']}), "
          f"bulk = physical {s['bulk_phys']}, dropped {s['dropped_couplers']} couplers / {s['dropped_qubits']} qubits; "
          f"{len(points)} circuits")
    items = []
    for i, p in enumerate(points):
        qc = physical_circuit(cg, p["theta"], p["k"], p["scale"], n_device=backend.num_qubits)
        meta = {"theta": p["theta"], "k": p["k"], "scale": p["scale"], "layout_group": f"chip_{sig}",
                "graph_signature": sig, "n_logical": cg.n, "n_rzz": p["k"] * p["scale"] * len(cg.edges),
                "cost_factor": _cost_factor(cg, p["theta"], p["k"], p["scale"])}
        if i == 0:
            meta["graph"] = cg.to_dict()
            meta["plan"] = pl
        items.append(Item(label(sig, p), qc, meta=meta, exact=point_exact(bundle, p)))
    _STATE.update({"cg": cg, "bundle": bundle, "points": points})
    return items


def analyse(items, args) -> dict:
    cg: ChipGraph = _STATE["cg"]
    lay = items[0].physical_qubits
    if lay and sorted(lay) == sorted(cg.phys):        # qcore.hwjob: trivial layout pinned, active qubits reported
        actual = list(cg.phys)
        same = all(sorted(it.physical_qubits) == sorted(cg.phys) for it in items)
    elif lay and len(lay) >= max(cg.phys) + 1:         # older harness: virtual -> physical map of the full register
        actual = [int(lay[p]) for p in cg.phys]
        same = all(list(it.physical_qubits[p] for p in cg.phys) == actual for it in items)
    else:
        actual, same = list(cg.phys), None
    moved = sum(a != p for a, p in zip(actual, cg.phys))
    recs = [{"label": it.label, "theta": it.meta["theta"], "k": it.meta["k"], "scale": it.meta["scale"],
             "counts": it.counts, "exact": dict(it.exact or {}), "n_2q": it.n_2q} for it in items]
    if moved and cg.n <= 40:
        # the transpiler placed the (small) graph elsewhere: predict for the qubits that actually ran
        cga = relocated(cg, args.hw_backend, actual)
        b = build_bundle(cga, _STATE["points"], {"ladder_k": 0, "lc_max_qubits": 24, "spd_deltas_site": [1e-2, 1e-3],
                                                 "spd_deltas_m": [1e-2, 3e-3], "spd_deltas_str": [1e-2, 1e-3],
                                                 "lc_mps_chi": 0},
                         with_mps=False, log=False)
        for r, p in zip(recs, _STATE["points"]):
            r["exact"]["prediction_intended_qubits"] = r["exact"].get("prediction_calibration_model")
            r["exact"]["prediction_calibration_model"] = point_exact(b, p).get("prediction_calibration_model")
        print(f"[{NAME}] the transpiler moved {moved} of {cg.n} logical qubits; predictions recomputed for {actual}")
    base = exp38_baseline(ROOT)
    out = analyse_records(recs, cg, base, verbose=True)
    out["graph"] = summary(cg)
    out["layout"] = {"intended_physical": list(cg.phys), "actual_physical": actual, "n_moved": moved,
                     "same_in_every_circuit": same}
    out["noise_model"] = _STATE["bundle"].get("noise_model")
    print(f"[{NAME}] layout: {moved} of {cg.n} logical qubits moved by the transpiler; same placement in every circuit: {same}")
    return out


if __name__ == "__main__":
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="Kicked Ising on every usable qubit of a 156-qubit Heron, with classical referees (qcore.hwjob)")
