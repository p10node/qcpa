"""Error-mitigation showdown on IBM hardware (experiment 48): the same kicked-Ising circuits and observables, one job per
mitigation arm, every number scored against a classical referee of stated class.

Circuits (`mitigation_showdown.circuits`, experiment 38's kicked-Ising step with the RZZ(−π/2) gates ordered by the three
heavy-hex edge colours): lattices = experiment 38's 21-qubit patch (SWAP-free embedding around the device centre) and
BFS balls of 50 and 100 qubits on `backend.coupling_map` (outlier couplers / qubits dropped and recorded), θ_h ∈ {0.8,
π/2}, k ∈ {5, 10} Floquet steps (--full: 5, 10, 20). Each circuit is handed in at device width on explicit physical
qubits (the harness pins the trivial layout). Observables (qcore order, device width): every single Z of the lattice
(⟨Z_b⟩ and the magnetisation M), one weight-10 Z string on a path through the bulk qubit, and — where the Clifford state
has one — a Z-type stabilizer (exactly ±1 at θ_h = π/2). All are Z-type, so one measurement basis per circuit.

Arms (`--arm`, one job each; the flag sets the harness options, the label suffix and the output folder):
    raw   --resilience 0                         ≈ 17 QPU s   (12 circuits)
    trex  --resilience 1                         ≈ 17 QPU s
    zne   --resilience 2 --zne-factors 1 3 5     ≈ 50 QPU s
    pea   --resilience 2 --zne-factors 1 1.5 2 --pea   ≈ 50 QPU s + the layer-noise-learning phase (NOT estimable
          here; see HARDWARE.md). OPT-IN. This script raises the runtime's max_layers_to_learn limit (default 4) to
          cover every unique CZ layer of the job (3 per lattice), otherwise PEA would silently leave layers unamplified.
    fold  Sampler: experiment 38's global folding (scales 1, 3) + 2-point ZNE + readout inversion from two calibration
          circuits per lattice (30 circuits ≈ 42 QPU s). Built and dry-run only by default.
--small = 21 and 50 qubits only (8 circuits).

Referees (`mitigation_showdown.pipeline`): exact statevector (21 q), Stim at θ_h = π/2, light-cone statevector where
the backward cone has ≤ 22 qubits (all single Z at k = 5), light-cone MPS for wider cones at k ≤ 5, else SPD/MPS
(bounded, not certifying). They are read from results/results.json when the lattice signature matches what run.py
built on fake:fez, otherwise recomputed here (SPD/MPS skipped unless --mps; the certifying classes are cheap).

    uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm raw            # dry run -> results/hardware/raw/
    uv run python scripts/hardware_run_ibm.py --backend fake:fez --arm trex --lattices 21 --steps 5 --submit --shots 1000
    uv run python scripts/hardware_run_ibm.py --arm zne --submit --no-wait            # real device (QISKIT_IBM_TOKEN)
    uv run python scripts/hardware_run_ibm.py --arm zne --job JOB_ID                  # read-only re-analysis

NOTE (verified, tests/test_encoding.py): on fake backends qiskit-ibm-runtime's local mode runs qiskit's
BackendEstimatorV2 and ignores resilience_level, ZNE, PEA and twirling (it only warns), so every Estimator arm's local
rehearsal is the raw noisy estimate; the mitigation itself only happens on IBM's servers. run.py's Pauli-model
prediction is the laptop stand-in for the mitigated arms.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qcore import hwjob  # noqa: E402
from qcore.hwjob import Item, run_cli  # noqa: E402

from mitigation_showdown.analysis import estimator_point, fold_point, readout_rates  # noqa: E402
from mitigation_showdown.arms import ARMS, pea_learning_estimate  # noqa: E402
from mitigation_showdown.circuits import (device_circuit, observable_set, readout_cal_circuit,  # noqa: E402
                                          to_device_string)
from mitigation_showdown.lattices import Lattice, device_lattices  # noqa: E402
from mitigation_showdown import pipeline as PL  # noqa: E402
from mitigation_showdown import referees as RF  # noqa: E402

NAME = "exp48-mitigation"
THETAS = [0.8, math.pi / 2]
STEPS = [5, 10]
_LAT: dict[str, Lattice] = {}
_STATE: dict = {}


def extra(ap):
    ap.add_argument("--arm", choices=list(ARMS), default="raw", help="mitigation arm (sets the harness options)")
    ap.add_argument("--lattices", type=int, nargs="+", default=None, help="lattice sizes (default 21 50 100)")
    ap.add_argument("--small", action="store_true", help="21 and 50 qubits only")
    ap.add_argument("--full", action="store_true", help="steps 5 10 20")
    ap.add_argument("--thetas", type=float, nargs="+", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=None)
    ap.add_argument("--fold-scales", type=int, nargs="+", default=[1, 3], help="fold arm: global folding scales")
    ap.add_argument("--aer-method", default=None, help="fake backends: Aer method for the local rehearsal "
                                                        "(e.g. matrix_product_state for 50/100 qubits)")
    ap.add_argument("--mps", action="store_true", help="analysis: also run SPD/MPS referees for lattices not in results.json")


# ----------------------------------------------------------------------------------------------- arm -> argv
def apply_arm(argv: list[str]) -> list[str]:
    """Translate --arm into the harness flags (and a per-arm --out); refuse explicit mitigation flags alongside it."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--arm", default="raw")
    pre.add_argument("--out", default=None)
    ns, _ = pre.parse_known_args(argv)
    if ns.arm not in ARMS:
        raise SystemExit(f"--arm must be one of {list(ARMS)}")
    for a in argv:
        if a.startswith(("--res", "--zne", "--pe")):          # also catches argparse abbreviations
            raise SystemExit(f"{a}: the mitigation options come from --arm ({ns.arm}); do not pass them explicitly")
    out = list(argv) + ARMS[ns.arm].harness_flags()
    if ns.out is None:
        out += ["--out", str(ROOT / "results" / "hardware" / ns.arm)]
    return out


def _patch_pea_learning(n_layers: int | None):
    """qcore.hwjob has no way to pass layer-noise-learning options; wrap its make_estimator (module global, looked up
    at call time by run_cli) so a PEA job learns every unique CZ layer (runtime default max_layers_to_learn = 4)."""
    orig = hwjob.make_estimator

    def make_estimator(*a, **kw):
        est = orig(*a, **kw)
        if kw.get("pea") or (len(a) > 4 and a[4]):
            est.options.resilience.layer_noise_learning.max_layers_to_learn = n_layers
        return est
    hwjob.make_estimator = make_estimator


# ----------------------------------------------------------------------------------------------- build
def _cached_results() -> dict | None:
    p = ROOT / "results" / "results.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _cached_referees(lat: Lattice, theta: float, k: int) -> dict | None:
    R = _STATE.get("results")
    if not R:
        return None
    L = R.get("metrics", {}).get("lattices", {}).get(lat.name)
    if not L or L.get("signature") != lat.signature():
        return None
    ref = L.get("referees", {}).get(f"{theta:.4f}", {}).get(str(k))
    return None if ref is None else {k_: v for k_, v in ref.items() if not k_.startswith("_")}


def _submitted_lattices(args, sizes):
    """--job: rebuild the circuits on the lattices that were SUBMITTED (stored in the pending record), not on today's
    calibration, which may drop other outliers and move the balls."""
    if not args.job:
        return None, None
    p = Path(args.out) / f"{NAME}_pending_{args.job}.json"
    if not p.exists():
        print(f"[{NAME}] WARNING: no pending record {p}; lattices are rebuilt from the current calibration and may "
              f"differ from the submitted ones (the harness only checks labels)")
        return None, None
    rec = json.loads(p.read_text())
    seen, lats = set(), []
    for it in rec["items"]:
        d = it["meta"].get("lattice_dict")
        if d and d["name"] not in seen:
            seen.add(d["name"])
            lats.append(Lattice.from_dict(d))
    lats = [L for L in lats if L.n in sizes]
    print(f"[{NAME}] --job: lattices taken from the pending record ({[L.name for L in lats]})")
    return lats, (rec["items"][0]["meta"].get("device_info") if rec["items"] else None)


def build(args) -> list[Item]:
    arm = ARMS[args.arm]
    sizes = args.lattices or ([21, 50] if args.small else [21, 50, 100])
    thetas = args.thetas or THETAS
    steps = args.steps or ([5, 10, 20] if args.full else STEPS)
    be = args.hw_backend
    if args.hw_fake and args.aer_method:
        be.set_options(method=args.aer_method)
    lats, info = _submitted_lattices(args, sizes)
    if lats is None:
        lats, info = device_lattices(be, sizes)
    _STATE.update({"results": _cached_results(), "device_info": info, "sizes": sizes, "thetas": thetas, "steps": steps})
    width = be.num_qubits
    items: list[Item] = []
    for lat in lats:
        _LAT[lat.name] = lat
        obs_by_k = PL.observables_for(lat, steps)
        lat_meta = {"lattice": lat.name, "n": lat.n, "signature": lat.signature(), "bulk": lat.bulk,
                    "path10": lat.path10, "phys": lat.phys, "n_edges": len(lat.edges), "kind": lat.kind,
                    "lattice_dict": lat.to_dict()}
        for th in thetas:
            for k in steps:
                obs = obs_by_k[k]
                base = f"{lat.name}_th{th:.2f}_k{k:02d}"
                meta = dict(lat_meta, arm=arm.name, theta=th, k=k, obs_names=obs["names"],
                            stab=None if obs["stab"] is None else {kk: v for kk, v in obs["stab"].items()},
                            cost_factor=1.0)
                exact = _cached_referees(lat, th, k)
                if arm.mode == "estimator":
                    items.append(Item(f"{base}-{arm.name}", device_circuit(lat, th, k, width), meta=meta, exact=exact,
                                      observables=[to_device_string(lat, s, width) for s in obs["strings"]]))
                else:
                    for sc in args.fold_scales:
                        m = dict(meta, scale=sc, obs_strings=obs["strings"])
                        items.append(Item(f"{base}_s{sc}-fold", device_circuit(lat, th, k, width, fold=sc, measure=True),
                                          meta=m, exact=exact))
        if arm.mode == "sampler":
            for b in (0, 1):
                items.append(Item(f"{lat.name}_ro{b}-fold", readout_cal_circuit(lat, width, b),
                                  meta=dict(lat_meta, arm="fold", readout_cal=b)))
    if arm.name == "pea":
        n_layers = 3 * len(lats)
        _STATE["pea_learning"] = pea_learning_estimate(n_layers)
        print(f"[{NAME}] PEA: {n_layers} unique CZ layers (3 colours × {len(lats)} lattices); learning phase ≈ "
              f"{_STATE['pea_learning']['total_shots']:,} shots ≈ {_STATE['pea_learning']['qpu_s_rule_of_thumb']:.0f} QPU s "
              f"by the 1.4 s/4000-shot rule (UNVALIDATED for learning circuits; the harness estimate below excludes it)")
    if args.hw_fake and args.submit and arm.mode == "estimator":
        print(f"[{NAME}] NOTE: local mode ignores resilience/ZNE/PEA/twirling options — this rehearsal is the raw "
              f"noisy estimate for every Estimator arm")
    return items


# ----------------------------------------------------------------------------------------------- analyse
def _referees_for(lat: Lattice, theta: float, k: int, args) -> dict:
    ref = _cached_referees(lat, theta, k)
    if ref is not None:
        return dict(ref, _source="results.json")
    key = (lat.name, round(theta, 6))
    if key not in _STATE.setdefault("ref_cache", {}):
        cfg = PL.Config(run_mps=bool(args.mps), spd_time_limit=60.0)
        steps = _STATE["steps"]
        obs_by_k = PL.observables_for(lat, steps)
        _STATE["ref_cache"][key] = PL.referees_lattice(lat, theta, steps, obs_by_k, cfg)
    r = _STATE["ref_cache"][key][k]
    return dict({kk: v for kk, v in r.items() if not kk.startswith("_")}, _source="recomputed")


def _prediction_for(lat: Lattice, theta: float, k: int, name: str, arm: str) -> dict | None:
    R = _STATE.get("results")
    if not R:
        return None
    L = R.get("metrics", {}).get("lattices", {}).get(lat.name)
    if not L or L.get("signature") != lat.signature():
        return None
    p = L.get("predictions", {}).get(f"{theta:.4f}", {}).get(str(k), {}).get(name)
    if not p:
        return None
    a = p["arms"].get(arm)
    return None if a is None else {"value": a["value"], "bias": a["bias"], "se": a["se"]}


def analyse(items, args) -> dict:
    arm = ARMS[args.arm]
    rows = []
    ro_rates = {}
    if arm.mode == "sampler":
        for it in items:
            if "readout_cal" in it.meta:
                ro_rates.setdefault(it.meta["lattice"], {})[it.meta["readout_cal"]] = it.counts
        ro_rates = {L: readout_rates(d.get(0), d.get(1)) for L, d in ro_rates.items()}
    groups: dict = {}
    for it in items:
        if "readout_cal" in it.meta:
            continue
        lat = _LAT[it.meta["lattice"]]
        th, k = it.meta["theta"], it.meta["k"]
        ref = _referees_for(lat, th, k, args)
        if arm.mode == "estimator":
            pt = estimator_point(lat, it.meta["obs_names"], it.evs, it.stds, it.extra)
            groups[(lat.name, th, k)] = (lat, pt, ref, it)
        else:
            groups.setdefault((lat.name, th, k), (lat, {}, ref, it))[1][it.meta["scale"]] = it
    for (lname, th, k), (lat, pt, ref, it) in groups.items():
        if arm.mode == "sampler":
            pt = fold_point(lat, it.meta["obs_names"], it.meta["obs_strings"], pt, ro_rates.get(lname))
        for name, v in pt.items():
            if name.startswith("_"):
                continue
            r = ref.get(name) or {}
            refv = r.get("value")
            bias = None if refv is None or v["value"] is None else v["value"] - refv
            row = {"lattice": lname, "n": lat.n, "theta": th, "k": k, "obs": name, "arm": arm.name,
                   "value": v["value"], "se": v["se"], "referee": refv, "referee_class": r.get("class"),
                   "certified": r.get("class") in RF.CERTIFYING, "bias": bias,
                   "z": None if bias is None or not v["se"] else bias / v["se"],
                   "referee_bracket_spread": r.get("bracket_spread"),
                   "prediction_laptop_model": _prediction_for(lat, th, k, name, arm.name)}
            for kk in ("noise_factor_values", "extrapolated_at_0", "se_upper_correlated"):
                if kk in v:
                    row[kk] = v[kk]
            rows.append(row)
    print(f"[{NAME}] arm {arm.name}: {len(rows)} (lattice, θ, k, observable) points")
    print("   lattice     θ     k  obs    value ± SE          referee (class)          bias      z    model-pred")
    for r in rows:
        pm = r["prediction_laptop_model"]
        print(f"   {r['lattice']:10s} {r['theta']:.2f} {r['k']:3d}  {r['obs']:5s} {r['value']:+.4f} ± {r['se']:.4f}   "
              f"{(r['referee'] if r['referee'] is not None else float('nan')):+.4f} ({r['referee_class']:>13s})   "
              f"{(r['bias'] if r['bias'] is not None else float('nan')):+.4f} {(r['z'] if r['z'] is not None else float('nan')):+6.1f}"
              f"   {'' if pm is None else format(pm['value'], '+.4f')}")
    cert = [r for r in rows if r["certified"] and r["bias"] is not None]
    summary = {}
    for n in sorted({r["n"] for r in rows}):
        for k in sorted({r["k"] for r in rows}):
            sel = [r for r in cert if r["n"] == n and r["k"] == k]
            if sel:
                summary[f"n{n}_k{k}"] = {"n_points": len(sel),
                                         "mean_abs_bias": float(np.mean([abs(r["bias"]) for r in sel])),
                                         "max_abs_bias": float(np.max([abs(r["bias"]) for r in sel])),
                                         "frac_within_0.02": float(np.mean([abs(r["bias"]) < 0.02 for r in sel])),
                                         "frac_within_2se": float(np.mean([abs(r["z"]) <= 2 for r in sel if r["z"] is not None]))}
    return {"arm": arm.name, "arm_flags": arm.harness_flags(), "rows": rows, "certified_summary": summary,
            "device_lattices": {L.name: L.to_dict() for L in _LAT.values()},
            "outlier_rule_and_dropped": _STATE.get("device_info"),
            "pea_learning_estimate": _STATE.get("pea_learning"),
            "local_mode_note": ("fake backend: resilience/ZNE/PEA/twirling were ignored by the local primitive — "
                                "values are raw noisy estimates") if args.hw_fake and arm.mode == "estimator" else None}


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--arm", default="raw")
    pre.add_argument("--lattices", type=int, nargs="+", default=None)
    pre.add_argument("--small", action="store_true")
    ns, _ = pre.parse_known_args(sys.argv[1:])
    if ns.arm == "pea":
        _patch_pea_learning(None)
    sys.argv = [sys.argv[0]] + apply_arm(sys.argv[1:])
    run_cli(NAME, build, analyse, extra=extra, default_shots=4000,
            description="Experiment 48: one mitigation arm on the kicked-Ising showdown circuits (qcore.hwjob)")
